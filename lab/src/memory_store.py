from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_LABEL_TO_FIELD = {normalize_text(label).casefold(): key for key, label in PROFILE_FIELDS.items()}
_ADDITIVE_FIELDS = frozenset({"response_style", "interests"})

_QUESTION_RE = re.compile(
    r"(?:\?\s*$"
    r"|\b(?:phải không|đúng không|hay không|có phải|là gì|tên gì|ở đâu|nghề gì|con gì|như thế nào)\b"
    r"|^(?:bạn có thể|bạn thử nhớ|hãy nhắc|nhắc lại xem|tóm tắt\s+(?:ngắn\s+)?về\s+(?:mình|tôi))\b"
    r"|^(?:nhắc lại\b(?!\s+lần cuối))|(?:,\s*nhắc lại\s+(?:giúp|cho)\b))",
    re.IGNORECASE,
)
_NOISE_OR_NEGATED_RE = re.compile(
    r"(?:\bkhông còn\b|\bkhông sống\b|\bkhông ở\b|\bkhông làm\b|\bkhông phải\b|\bkhông thích\b"
    r"|\bchỉ là câu đùa\b|\bnói đùa\b|\bđùa với\b|\bchỉ là nơi\b|\bđi họp\b|\bra họp\b"
    r"|\bcông tác\b|\bđừng nói\b|\bđừng lấy\b|\bthông tin cũ\b|\bví dụ cũ\b"
    r"|\bsẽ quay lại hỏi\b|\bthông tin ổn định gồm\b|\bcó thể hỏi lại\b|\bnhớ luôn\b"
    r"|^(?:lúc đầu|ban đầu|trước đây|trước đó|hồi trước|dù)\b)",
    re.IGNORECASE,
)
_CONDITIONAL_BLOCK_RE = re.compile(
    r"^nếu\b.*(?:\bđừng\b|\bví dụ cũ\b|\bthông tin cũ\b|\bai đó\b|\bkhông phải\b)",
    re.IGNORECASE,
)
_HEDGED_UNCERTAINTY_RE = re.compile(
    r"(?:\bcó lẽ\b|\bhình như\b|\bchắc là\b|\bđang cân nhắc\b|\bcó thể sẽ\b"
    r"|\bchưa chắc\b|\bnghe đồn\b|\bbiết đâu\b|\btạm thời\s+(?:ở|sống|làm)\b|\bđang thử\b)",
    re.IGNORECASE,
)
_STRONG_CONFIDENCE_RE = re.compile(
    r"(?:\bđính chính\b|\bchuyển sang\b|\bkhông còn\b|\bhiện tại\b|\byêu thích\b|\bnhắc lại lần cuối\b)",
    re.IGNORECASE,
)

_LOCATION_CUE_RE = re.compile(
    r"(?:\b(?:đang sống ở|sống ở|đang ở|hiện ở|vẫn ở|làm việc ở|chuyển sang|chuyển đến|chuyển tới|chuyển về)\b"
    r"|\bnơi ở(?:\s+hiện tại)?\b"
    r"|\b(?:mình|tôi)\s+ở\b)",
    re.IGNORECASE,
)
_LOCATION_FALLBACK_RE = re.compile(
    r"(?:đang\s+sống\s+ở|sống\s+ở|nơi\s+ở(?:\s+hiện\s+tại)?\s+(?:là|ở)|"
    r"chuyển\s+(?:sang|đến|tới|về)\s+(?:sống\s+ở\s+)?|hiện\s+(?:đang\s+)?ở|vẫn\s+ở)\s+"
    r"([A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9.\-]*(?:\s+[A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9.\-]*){0,3})"
)
_LOCATION_TRANSFER_RE = re.compile(
    r"(?:nơi\s+ở(?:\s+hiện\s+tại)?|chỗ\s+ở|đã\s+chuyển|chuyển|cập\s+nhật)[^.;!?]*?"
    r"từ\s+([A-ZÀ-Ỹa-zà-ỹ.\s]{2,30}?)\s+sang\s+([A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9.\-]*(?:\s+[A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9.\-]*){0,3})",
    re.IGNORECASE,
)
_NAME_RE = re.compile(
    r"(?:(?:mình|tôi|em|anh|chị)\s+tên\s+(?:là\s+)?|tên\s+(?:của\s+)?(?:mình|tôi)\s+(?:là\s+)?|^\s*tên\s+(?:là\s+)?)"
    r"([A-Za-zÀ-ỹ0-9_.\-]+(?:\s+[A-Za-zÀ-ỹ0-9_.\-]+){0,3})",
    re.IGNORECASE,
)
_PROFESSION_RE = re.compile(
    r"(?:nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+(?:của\s+mình|của\s+tôi|thì))?\s+(?:vẫn\s+là|hiện\s+là|là)\s+"
    r"|^\s*nghề\s+(?!nghiệp\b)"
    r"|(?:(?:mình|tôi)\s+(?:vẫn\s+là|hiện\s+là|đang\s+làm|vẫn\s+làm|làm\s+nghề|làm|đang\s+cân\s+nhắc(?:\s+chuyển\s+sang)?\s+làm)|(?:^|\bvà\s+)(?:đang\s+)?làm)\s+"
    r"|chuyển\s+sang(?:\s+làm)?\s+)"
    r"([A-Za-zÀ-ỹ0-9/+_\-]+(?:\s+[A-Za-zÀ-ỹ0-9/+_\-]+){0,4})",
    re.IGNORECASE,
)
_PROFESSION_STOP_FIRST = frozenset(
    {
        "việc", "gì", "sạch", "rõ", "thêm", "quen", "bài", "test", "benchmark", "data",
        "sống", "ở", "đến", "về", "tới", "nghiệp", "của", "này", "cũ", "mới", "cho",
        "được", "mất", "đẹp", "nhiều", "ít", "giàu", "lớn",
    }
)
_DRINK_RE = re.compile(
    r"(?:đồ uống yêu thích(?:\s+của\s+(?:mình|tôi))?\s+(?:là|vẫn là)|(?:mình|tôi)\s+(?:thích|vẫn)\s+uống)\s+([^,.;!?]+)",
    re.IGNORECASE,
)
_FOOD_RE = re.compile(
    r"(?:món(?:\s+ăn)?\s+(?:yêu thích|ruột)(?:\s+của\s+(?:mình|tôi))?\s+(?:là|vẫn là)|(?:mình|tôi)\s+thích\s+ăn)\s+([^,.;!?]+)"
    r"|(?:buổi\s+\w+\s+)?(?:mình|tôi)\s+ăn\s+([^,.;!?]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột",
    re.IGNORECASE,
)
_PET_RE = re.compile(
    r"(?:(?:mình|tôi)\s+(?:có\s+)?nuôi\s+(?:một\s+)?(?:bé|con|chú|em)?\s*([^,.;!?]+)"
    r"|\b(?:con|bé)\s+(corgi\s+[^,.;!?]+|chó\s+[^,.;!?]+|mèo\s+[^,.;!?]+))",
    re.IGNORECASE,
)
_STYLE_CUE_RE = re.compile(
    r"\b(?:trả lời|giải thích|câu trả lời|style|phong cách|trình bày|bullet)\b",
    re.IGNORECASE,
)
_STYLE_BODY_RE = re.compile(
    r"(?:style\s+trả lời(?:\s+cũng\s+vẫn\s+giữ nguyên)?\s*:\s*|style\s+trả lời\s+"
    r"|trả lời(?:\s+thành|\s+theo\s+dạng)?\s+"
    r"|câu trả lời(?:\s+theo\s+dạng)?\s+"
    r"|cách\s+(?:giải thích|trình bày)\s+"
    r"|giữ\s+câu trả lời\s+)"
    r"([^.;!?]+)",
    re.IGNORECASE,
)
_STYLE_DESCRIPTOR_RE = re.compile(
    r"\b(?:ngắn|gọn|bullet|ví dụ|cấu trúc|trade-off|rõ ý|chi tiết|súc tích|bước|concise|short|detail)\b",
    re.IGNORECASE,
)
_INTERESTS_RE = re.compile(
    r"(?:mình|tôi)\s+(?:đang\s+)?(?:quan tâm(?:\s+nhiều)?\s+(?:đến|tới)|học thêm về|vẫn thích|thích)\s+([^.;!?]+)",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically (~4 chars per token; 0 for blank text)."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return (len(cleaned) + 3) // 4


@dataclass
class UserProfileStore:
    """Persistent per-user markdown profile store under `root_dir`."""

    root_dir: Path
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False, compare=False)

    def path_for(self, user_id: str) -> Path:
        """Map a safe `user_id` to an isolated `User.md` path strictly inside `root_dir`."""

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        if any(ch in user_id for ch in ("/", "\\", ":", "\x00")) or ".." in user_id or user_id.strip() in {".", ".."}:
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        # Keep clean lowercase ASCII IDs readable while hashing uppercase/Unicode/special IDs
        # so Windows case-insensitivity cannot cause two distinct users to share one file.
        if re.fullmatch(r"[a-z0-9_-]+", user_id) and "--" not in user_id:
            folder_name = user_id
        else:
            slug = re.sub(r"[^a-z0-9_]+", "-", user_id.casefold()).strip("-") or "user"
            digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:12]
            folder_name = f"{slug}--{digest}"

        with self._lock:
            root_resolved = self.root_dir.resolve()
            candidate = self.root_dir / folder_name / "User.md"
            if not (root_resolved / folder_name / "User.md").resolve().is_relative_to(root_resolved):
                raise ValueError(f"Resolved path escapes root_dir for user_id: {user_id!r}")
            return candidate

    def read_text(self, user_id: str) -> str:
        """Return `User.md` contents, or empty string if the user has no profile yet."""

        with self._lock:
            path = self.path_for(user_id)
            if not path.exists():
                return ""
            return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        """Write `content` to `User.md` (creating parent directories) and return its path."""

        with self._lock:
            path = self.path_for(user_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Replace the first occurrence of `search_text` in `User.md` and report if changed."""

        if not search_text:
            return False
        with self._lock:
            current = self.read_text(user_id)
            if search_text not in current:
                return False
            self.write_text(user_id, current.replace(search_text, replacement, 1))
            return True

    def file_size(self, user_id: str) -> int:
        """Return the current `User.md` size in UTF-8 bytes (0 if absent)."""

        with self._lock:
            path = self.path_for(user_id)
            return path.stat().st_size if path.exists() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse structured profile fields from `User.md`."""

        parsed: dict[str, str] = {}
        for line in self.read_text(user_id).splitlines():
            m = re.match(r"^\s*-\s+\*\*(.+?)\*\*\s*:\s*(.+?)\s*$", line)
            if not m:
                continue
            label_cf = normalize_text(m.group(1)).casefold()
            key = _LABEL_TO_FIELD.get(label_cf) or label_cf
            value = normalize_text(m.group(2))
            if value:
                parsed[key] = value
        return parsed

    def _render_and_write_facts(self, user_id: str, merged: dict[str, str], current_text: str) -> Path:
        """Render structured facts alongside preserved unstructured notes and write `User.md`."""

        extra_lines = _unstructured_lines(current_text)
        if not merged and not extra_lines:
            return self.write_text(user_id, "")
        lines = ["# User Profile", ""] if merged else []
        ordered_keys = [k for k in PROFILE_FIELDS if k in merged] + [k for k in merged if k not in PROFILE_FIELDS]
        for key in ordered_keys:
            label = PROFILE_FIELDS.get(key, key)
            lines.append(f"- **{label}**: {merged[key]}")
        if extra_lines:
            if lines:
                lines.append("")
            lines.extend(extra_lines)
        return self.write_text(user_id, "\n".join(lines).rstrip() + "\n")

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        """Merge extracted facts into `User.md`, replacing corrected scalar values cleanly."""

        with self._lock:
            if not updates:
                return self.path_for(user_id)

            current_text = self.read_text(user_id)
            merged = merge_profile_facts(self.facts(user_id), updates)
            return self._render_and_write_facts(user_id, merged, current_text)

    def _meta_path_for(self, user_id: str) -> Path:
        return self.path_for(user_id).with_name("User.meta.json")

    def _read_decay_meta(self, user_id: str) -> dict[str, object]:
        meta_path = self._meta_path_for(user_id)
        if not meta_path.exists():
            return {"step": 0, "fields": {}}
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("step", 0)
                data.setdefault("fields", {})
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return {"step": 0, "fields": {}}

    def _write_decay_meta(self, user_id: str, meta: dict[str, object]) -> None:
        meta_path = self._meta_path_for(user_id)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def advance_decay_step(self, user_id: str) -> int:
        """Advance and persist the logical turn counter for `user_id`."""

        meta = self._read_decay_meta(user_id)
        step = int(meta.get("step", 0)) + 1
        meta["step"] = step
        self._write_decay_meta(user_id, meta)
        return step

    def record_fact_observations(self, user_id: str, fields: list[str] | tuple[str, ...] | set[str], step: int) -> None:
        """Record observation step and increment reinforcement frequency for each fact field."""

        if not fields:
            return
        meta = self._read_decay_meta(user_id)
        meta["step"] = max(int(meta.get("step", 0)), step)
        field_meta: dict[str, dict[str, int]] = meta.setdefault("fields", {})  # type: ignore[assignment]
        for key in fields:
            entry = field_meta.get(key, {"last_seen": step, "count": 0})
            entry["last_seen"] = step
            entry["count"] = int(entry.get("count", 0)) + 1
            field_meta[key] = entry
        self._write_decay_meta(user_id, meta)

    def fact_strength(self, user_id: str, field: str, current_step: int, half_life: float) -> float:
        """Compute time-and-frequency memory strength in (0.0, 1.0] for one stored fact."""

        if half_life <= 0:
            return 0.0
        meta = self._read_decay_meta(user_id)
        field_meta: dict[str, dict[str, int]] = meta.get("fields", {})  # type: ignore[assignment]
        entry = field_meta.get(field)
        if not entry:
            return 1.0
        age = max(0, current_step - int(entry.get("last_seen", current_step)))
        count = max(1, int(entry.get("count", 1)))
        effective_half_life = half_life * (1.0 + 0.5 * (count - 1))
        return float(0.5 ** (age / effective_half_life))

    def apply_decay(
        self,
        user_id: str,
        current_step: int,
        half_life: float,
        min_strength: float = 0.35,
    ) -> list[str]:
        """Prune facts whose time-and-frequency strength falls below `min_strength`."""

        current_facts = self.facts(user_id)
        if not current_facts:
            return []

        meta = self._read_decay_meta(user_id)
        field_meta: dict[str, dict[str, int]] = meta.get("fields", {})  # type: ignore[assignment]
        pruned: list[str] = []
        retained: dict[str, str] = {}

        for key, value in current_facts.items():
            strength = self.fact_strength(user_id, key, current_step, half_life)
            if strength < min_strength:
                pruned.append(key)
                field_meta.pop(key, None)
            else:
                retained[key] = value

        if pruned:
            current_text = self.read_text(user_id)
            self._render_and_write_facts(user_id, retained, current_text)
            self._write_decay_meta(user_id, meta)
        return pruned


def merge_profile_facts(existing: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Merge `updates` into `existing` facts, keeping additive fields and replacing corrected ones."""

    merged = dict(existing)
    for key, new_val in updates.items():
        cleaned = normalize_text(new_val)
        if not cleaned:
            continue
        if key in _ADDITIVE_FIELDS and key in merged:
            merged[key] = _merge_additive_value(merged[key], cleaned, comma_items=(key == "interests"))
        else:
            merged[key] = cleaned
    return merged


def answer_recall_from_facts(question: str, facts: dict[str, str], no_info_reply: str) -> str:
    """Answer a deterministic recall or general turn from an extracted fact mapping."""

    q_norm = normalize_text(question)
    q_cf = q_norm.casefold()
    is_question = bool(_QUESTION_RE.search(q_norm)) or any(
        kw in q_cf
        for kw in (
            "nhắc lại",
            "tóm tắt",
            "cho biết",
            "biết gì về mình",
            "mình là ai",
            "tên mình",
            "nơi ở",
            "nghề nghiệp",
            "đồ uống",
            "món ăn",
            "nuôi con",
            "thú cưng",
            "style trả lời",
            "mối quan tâm",
        )
    )
    if not is_question:
        if re.search(r"\b(?:xin chào|chào bạn|hello|hi)\b", q_cf) and len(q_cf) < 40:
            return "Xin chào! Mình sẵn sàng hỗ trợ bạn."
        return "Mình đã ghi nhận thông tin."

    field_patterns: tuple[tuple[str, str], ...] = (
        ("name", r"\b(?:tên|là ai|biết .* không)\b"),
        ("location", r"\b(?:ở đâu|nơi ở|nơi\s+(?:mình|tôi|bạn)\s+(?:đang\s+)?(?:ở|sống)|sống ở|đang sống|đang ở|còn ở|chỗ ở|huế|đà nẵng|hà nội|nha trang)\b"),
        ("profession", r"\b(?:nghề|làm gì|công việc|product manager|mlops|backend)\b"),
        ("response_style", r"\b(?:style|kiểu trả lời|phong cách|cách trả lời|trả lời như thế nào)\b"),
        ("interests", r"\b(?:quan tâm|sở thích|chủ đề|lĩnh vực)\b"),
        ("favorite_drink", r"\b(?:đồ uống|uống gì|nước uống)\b"),
        ("favorite_food", r"\b(?:món ăn|ăn gì|món ruột)\b"),
        ("pet", r"\b(?:nuôi con|thú cưng|pet|corgi|chó|mèo)\b"),
    )

    requested = [field for field, pat in field_patterns if re.search(pat, q_cf)]
    if any(kw in q_cf for kw in ("tóm tắt", "biết gì về mình", "mô tả ngắn", "là ai")) and not requested:
        requested = ["name", "profession", "location", "interests", "response_style"]

    if not requested:
        # Fallback: if question asks generally without hitting specific keywords, share known summary.
        if facts and any(kw in q_cf for kw in ("nhắc lại", "những gì đã nhớ")):
            requested = [k for k in PROFILE_FIELDS if k in facts]
        else:
            return no_info_reply

    parts = [f"{PROFILE_FIELDS.get(field, field)}: {facts[field]}" for field in requested if field in facts]
    if not parts:
        return no_info_reply
    return "; ".join(parts) + "."


_TRANSIENT_LIVE_ERRORS = ("503", "429", "unavailable", "resource_exhausted", "high demand", "rate limit", "overloaded")


def invoke_live_with_retry(
    graph: Any,
    payload: dict[str, Any],
    *,
    config: dict[str, Any],
    context: Any = None,
    max_retries: int = 4,
    base_delay: float = 2.0,
) -> Any:
    """Invoke a live LangChain graph with exponential backoff on transient 429/503 API errors."""

    kwargs: dict[str, Any] = {"config": config}
    if context is not None:
        kwargs["context"] = context

    for attempt in range(max_retries + 1):
        try:
            return graph.invoke(payload, **kwargs)
        except Exception as exc:
            err_lower = str(exc).casefold()
            is_transient = any(marker in err_lower for marker in _TRANSIENT_LIVE_ERRORS)
            if not is_transient or attempt >= max_retries:
                raise
            time.sleep(base_delay * (2**attempt))


def _unstructured_lines(markdown: str) -> list[str]:
    """Preserve manually written non-schema lines when updating a profile."""

    kept: list[str] = []
    for raw in markdown.splitlines():
        stripped = raw.strip()
        if not stripped or stripped == "# User Profile":
            continue
        if re.match(r"^\s*-\s+\*\*.+?\*\*\s*:", raw):
            continue
        kept.append(raw)
    return kept


def _merge_additive_value(existing: str, incoming: str, comma_items: bool = False) -> str:
    """Combine style or interest descriptors without losing earlier stable cues."""

    sep_re = r"[;|,]" if comma_items else r"[;|]"
    existing_parts = [p.strip() for p in re.split(sep_re, existing) if p.strip()]
    incoming_parts = [p.strip() for p in re.split(sep_re, incoming) if p.strip()]
    existing_joined_cf = normalize_text(existing).casefold()
    seen_cf = {normalize_text(p).casefold() for p in existing_parts}
    for part in incoming_parts:
        part_cf = normalize_text(part).casefold()
        if part_cf in seen_cf or part_cf in existing_joined_cf:
            continue
        seen_cf.add(part_cf)
        existing_parts.append(part)
        existing_joined_cf = f"{existing_joined_cf} ; {part_cf}"
    joiner = ", " if comma_items else "; "
    return joiner.join(existing_parts[:6])


def _clean_captured_phrase(text: str, stop_re: str) -> str:
    """Trim trailing clauses and whitespace from a regex capture."""

    trimmed = re.split(stop_re, text, maxsplit=1, flags=re.IGNORECASE)[0]
    return normalize_text(trimmed).strip(" ,.;:!?\"'")


def _split_major_clauses(sentence: str) -> list[str]:
    """Split a sentence on punctuation and contrast markers into clauses."""

    parts = re.split(r"\s*(?:[;:]|\b(?=chứ\b|nhưng\b|dù\b|tuy nhiên\b))\s*", sentence)
    return [normalize_text(p) for p in parts if p.strip()]


def _extract_location_from_clause(clause: str) -> str | None:
    """Extract current location from an affirmative, non-noise clause."""

    if _NOISE_OR_NEGATED_RE.search(clause):
        return None
    transfer = _LOCATION_TRANSFER_RE.search(clause)
    if transfer:
        dest = transfer.group(2)
        known = find_known_locations(dest)
        return known[0][0] if known else _clean_captured_phrase(dest, r"\b(?:để|vì|và|nhưng|còn)\b")

    if not _LOCATION_CUE_RE.search(clause):
        return None

    known = find_known_locations(clause)
    if known:
        return known[-1][0]

    fallback = _LOCATION_FALLBACK_RE.search(clause)
    if fallback:
        candidate = _clean_captured_phrase(fallback.group(1), r"\b(?:để|vì|vài|khi|và|nên)\b")
        if candidate and candidate.casefold() not in {"đó", "đây", "đâu", "nhà"}:
            return candidate
    return None


def _extract_profession_from_clause(clause: str) -> str | None:
    """Extract current profession from an affirmative, non-joke clause."""

    if _NOISE_OR_NEGATED_RE.search(clause):
        return None
    match = _PROFESSION_RE.search(clause)
    if not match:
        return None
    raw = match.group(1)
    first_word = raw.split()[0].casefold()
    if first_word in _PROFESSION_STOP_FIRST:
        return None
    cleaned = _clean_captured_phrase(
        raw,
        r"\b(?:cho|tại|ở|nữa|nhé|không đổi|để|vì|nhưng|chứ|và|vào)\b",
    )
    if not cleaned or cleaned.casefold() in {"gì", "ai", "đó", "công việc", "hiện tại"}:
        return None
    return cleaned


def _extract_style_from_clause(clause: str) -> str | None:
    """Extract response style preference while ignoring negative or meta clauses."""

    if not _STYLE_CUE_RE.search(clause):
        return None

    candidates = [normalize_text(s) for s in clause.split(",") if s.strip()]
    if not _NOISE_OR_NEGATED_RE.search(clause):
        candidates.append(clause)

    for sub in candidates:
        if _NOISE_OR_NEGATED_RE.search(sub) or not _STYLE_CUE_RE.search(sub):
            continue
        m = _STYLE_BODY_RE.search(sub)
        if not m:
            continue
        cleaned = _clean_captured_phrase(m.group(1), r"\b(?:khi có thể|khi nói|như mình|để)\b")
        if cleaned and _STYLE_DESCRIPTOR_RE.search(cleaned):
            return cleaned
    return None


def _extract_interests_from_clause(clause: str, exclude_items: set[str]) -> str | None:
    """Extract technical interests/topics from affirmative preference statements."""

    if _NOISE_OR_NEGATED_RE.search(clause):
        return None
    m = _INTERESTS_RE.search(clause)
    if not m:
        return None
    body = _clean_captured_phrase(m.group(1), r"\b(?:nhưng|nên|để|vì|hơn là|cách trình bày|rằng)\b")
    raw_items = [normalize_text(item) for item in re.split(r",|\bvà\b", body) if item.strip()]
    kept: list[str] = []
    for item in raw_items:
        item_cf = item.casefold()
        if item_cf in exclude_items or len(item) < 2 or len(item) > 50:
            continue
        if _STYLE_CUE_RE.search(item):
            continue
        if re.search(r"\b(?:này|đó|kia|cách|việc|câu|lời|markdown|định lượng|của mình|đồ uống|món ăn)\b", item_cf):
            continue
        if any(w in item_cf for w in ("cà phê", "trà ", "mì ", "phở", "bún", "cơm")):
            continue
        kept.append(item)
    return ", ".join(kept) if kept else None


def _clause_confidence(sentence: str, clause: str) -> float:
    """Assign heuristic confidence in [0.0, 1.0], penalizing hedged or tentative phrasing."""

    if _HEDGED_UNCERTAINTY_RE.search(clause) or _HEDGED_UNCERTAINTY_RE.search(sentence):
        return 0.45
    if _STRONG_CONFIDENCE_RE.search(clause) or _STRONG_CONFIDENCE_RE.search(sentence):
        return 0.95
    return 0.90


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract candidate profile facts paired with heuristic confidence scores in [0.0, 1.0]."""

    text = normalize_text(message)
    if not text:
        return {}

    updates: dict[str, tuple[str, float]] = {}

    def _record(field: str, value: str, conf: float, additive: bool = False) -> None:
        if field in updates:
            prev_val, prev_conf = updates[field]
            if additive:
                merged_val = _merge_additive_value(prev_val, value, comma_items=(field == "interests"))
                updates[field] = (merged_val, max(prev_conf, conf))
                return
            if conf < prev_conf:
                return
        updates[field] = (value, conf)

    for sentence in split_sentences(text):
        if _QUESTION_RE.search(sentence) or _CONDITIONAL_BLOCK_RE.search(sentence):
            continue

        for major in _split_major_clauses(sentence):
            if _CONDITIONAL_BLOCK_RE.search(major):
                continue

            # Comma-level check for discrete scalar facts (name, location, profession, drink, food, pet).
            for sub in [normalize_text(s) for s in major.split(",") if s.strip()]:
                if _NOISE_OR_NEGATED_RE.search(sub):
                    continue
                if re.match(r"^nếu\b", sub, re.IGNORECASE):
                    continue

                conf = _clause_confidence(sentence, sub)

                name_m = _NAME_RE.search(sub)
                if name_m:
                    name_val = _clean_captured_phrase(
                        name_m.group(1),
                        r"\b(?:và|hiện|đang|ở|làm|nghề|còn|nhưng|nên|vì)\b",
                    )
                    if name_val and name_val.casefold() not in {"gì", "nào", "ai", "là"}:
                        _record("name", name_val, conf)

                loc_val = _extract_location_from_clause(sub)
                if loc_val:
                    _record("location", loc_val, conf)

                prof_val = _extract_profession_from_clause(sub)
                if prof_val:
                    _record("profession", prof_val, conf)

                drink_m = _DRINK_RE.search(sub)
                if drink_m:
                    drink_val = _clean_captured_phrase(drink_m.group(1), r"\b(?:như cũ|mỗi ngày|nhưng|và)\b")
                    if drink_val:
                        _record("favorite_drink", drink_val, conf)

                food_m = _FOOD_RE.search(sub)
                if food_m:
                    raw_food = food_m.group(1) or food_m.group(2)
                    food_val = _clean_captured_phrase(raw_food, r"\b(?:và|vì|nhưng)\b")
                    if food_val:
                        _record("favorite_food", food_val, conf)

                pet_m = _PET_RE.search(sub)
                if pet_m:
                    raw_pet = pet_m.group(1) or pet_m.group(2)
                    pet_val = _clean_captured_phrase(raw_pet, r"\b(?:vì|nên|dạo này|hôm nay|chắc)\b")
                    if pet_val:
                        _record("pet", pet_val, conf)

            major_conf = _clause_confidence(sentence, major)
            style_val = _extract_style_from_clause(major)
            if style_val:
                _record("response_style", style_val, major_conf, additive=True)

            exclude = {
                val.casefold()
                for k, (val, _) in updates.items()
                if k in {"favorite_drink", "favorite_food", "pet"}
            }
            interests_val = _extract_interests_from_clause(major, exclude)
            if interests_val:
                _record("interests", interests_val, major_conf, additive=True)

    return updates


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts, ignoring questions, noise, and hedges."""

    return {
        field: value
        for field, (value, confidence) in extract_profile_updates_with_confidence(message).items()
        if confidence >= 0.7
    }


def _condense_message_content(content: str, max_chars: int = 120) -> str:
    """Collapse repetitive clauses inside a single message into a concise snippet."""

    parts = split_sentences(content)
    seen: set[str] = set()
    unique: list[str] = []
    for part in parts:
        cf = part.casefold()
        if cf not in seen:
            seen.add(cf)
            unique.append(part)
    joined = " ".join(unique) if unique else normalize_text(content)
    if len(joined) <= max_chars:
        return joined
    return joined[: max_chars - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving extracted facts."""

    if not messages:
        return ""

    facts: dict[str, str] = {}
    notes: list[str] = []
    seen_notes: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user"))
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue
        if role == "user":
            facts.update(extract_profile_updates(content))
        snippet = _condense_message_content(content)
        bullet = f"- {role}: {snippet}"
        bullet_cf = bullet.casefold()
        if bullet_cf not in seen_notes:
            seen_notes.add(bullet_cf)
            notes.append(bullet)

    lines: list[str] = []
    if facts:
        fact_items = [f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items()]
        lines.append("Facts: " + " | ".join(fact_items))
    if max_items > 0:
        lines.extend(notes[-max_items:])
    return "\n".join(lines)


def _parse_summary_parts(summary: str) -> tuple[dict[str, str], list[str]]:
    """Extract preserved fact mapping and topic bullets from an existing summary."""

    facts: dict[str, str] = {}
    bullets: list[str] = []
    for raw in summary.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("Facts:"):
            payload = line[len("Facts:") :].strip()
            for item in payload.split("|"):
                if ":" not in item:
                    continue
                label, val = item.split(":", 1)
                key = _LABEL_TO_FIELD.get(normalize_text(label).casefold(), normalize_text(label))
                val_clean = normalize_text(val)
                if key and val_clean:
                    facts[key] = val_clean
        else:
            bullets.append(line)
    return facts, bullets


@dataclass
class CompactMemoryManager:
    """Compact memory manager keeping recent messages in full and summarizing older turns."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def _context_tokens(self, entry: dict[str, object]) -> int:
        total = estimate_tokens(str(entry["summary"]))
        for msg in entry["messages"]:  # type: ignore[union-attr]
            total += estimate_tokens(str(msg["content"]))
        return total

    def _merge_summary(self, prev_summary: str, older: list[dict[str, str]], max_items: int = 6) -> str:
        facts, prev_bullets = _parse_summary_parts(prev_summary)
        fresh_summary = summarize_messages(older, max_items=max_items)
        new_facts, new_bullets = _parse_summary_parts(fresh_summary)

        for key, val in new_facts.items():
            if key in _ADDITIVE_FIELDS and key in facts:
                facts[key] = _merge_additive_value(facts[key], val, comma_items=(key == "interests"))
            else:
                facts[key] = val

        merged_bullets: list[str] = []
        seen: set[str] = set()
        for bullet in [*prev_bullets, *new_bullets]:
            cf = bullet.casefold()
            if cf not in seen:
                seen.add(cf)
                merged_bullets.append(bullet)

        lines: list[str] = []
        if facts:
            lines.append("Facts: " + " | ".join(f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items()))
        if max_items > 0:
            lines.extend(merged_bullets[-max_items:])
        return "\n".join(lines)

    def append(self, thread_id: str, role: str, content: str) -> None:
        """Append a message and compact older history when context exceeds `threshold_tokens`."""

        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        keep = max(0, self.keep_messages)
        if len(messages) > keep and self._context_tokens(entry) > self.threshold_tokens:
            cutoff = len(messages) - keep
            older = messages[:cutoff]
            if older:
                entry["messages"] = messages[cutoff:]
                entry["summary"] = self._merge_summary(str(entry["summary"]), older)
                entry["compactions"] = int(entry["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        """Return per-thread context (`messages`, `summary`, `compactions`)."""

        entry = self.state.get(thread_id)
        if not entry:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in entry["messages"]],  # type: ignore[union-attr]
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        """Return total number of compactions recorded for `thread_id`."""

        entry = self.state.get(thread_id)
        return int(entry["compactions"]) if entry else 0  # type: ignore[arg-type]
