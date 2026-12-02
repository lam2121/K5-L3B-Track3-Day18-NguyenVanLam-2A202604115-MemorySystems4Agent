from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    _parse_summary_parts,
    answer_recall_from_facts,
    estimate_tokens,
    extract_profile_updates,
    extract_profile_updates_with_confidence,
    merge_profile_facts,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session recent messages + persistent `User.md` + compact summary."""

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        decay_half_life: float | None = None,
        decay_min_strength: float = 0.35,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.decay_half_life = decay_half_life
        self.decay_min_strength = decay_min_strength
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scopes: dict[str, list[str]] = {}
        self.last_pruned_fields: list[str] = []

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def _scoped_thread_id(self, user_id: str, thread_id: str) -> str:
        """Isolate compact-memory threads across distinct users even if `thread_id` collides."""

        scoped = f"{len(user_id)}:{user_id}:{thread_id}"
        scopes = self._thread_scopes.setdefault(thread_id, [])
        if scoped not in scopes:
            scopes.append(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between live mode (if enabled) and deterministic offline mode."""

        if not self.force_offline and self.langchain_agent is not None:
            result = self.langchain_agent.invoke(
                {"messages": [{"role": "user", "content": message}]},
                config={"configurable": {"thread_id": self._scoped_thread_id(user_id, thread_id)}},
            )
            response_text = str(result["messages"][-1].content)
            return {"response": response_text, "mode": "live"}
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        """Return cumulative agent token count (user + assistant turns) for `thread_id`."""

        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        """Return cumulative prompt context tokens processed for `thread_id`."""

        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        """Return current byte size of `user_id`'s `User.md`."""

        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        """Return total number of compactions recorded for `thread_id`."""

        scopes = self._thread_scopes.get(thread_id, [])
        return sum(self.compact_memory.compaction_count(scoped) for scoped in scopes)

    def _extract_confident_updates(self, message: str) -> dict[str, str]:
        """Filter extracted candidate facts by `self.config.confidence_threshold`."""

        scored = extract_profile_updates_with_confidence(message)
        return {
            field: value
            for field, (value, confidence) in scored.items()
            if confidence >= self.config.confidence_threshold
        }

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Process one turn using extraction -> `User.md` -> optional decay -> compact -> recall."""

        updates = self._extract_confident_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        if self.decay_half_life is not None:
            step = self.profile_store.advance_decay_step(user_id)
            if updates:
                self.profile_store.record_fact_observations(user_id, list(updates.keys()), step)
            self.last_pruned_fields = self.profile_store.apply_decay(
                user_id,
                current_step=step,
                half_life=self.decay_half_life,
                min_strength=self.decay_min_strength,
            )

        scoped = self._scoped_thread_id(user_id, thread_id)
        self.compact_memory.append(scoped, "user", message)

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response_text = self._offline_response(user_id, thread_id, message)

        self.compact_memory.append(scoped, "assistant", response_text)
        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "agent_tokens": turn_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate context carried into one turn: `User.md` + compact summary + recent messages."""

        scoped = self._scoped_thread_id(user_id, thread_id)
        ctx = self.compact_memory.context(scoped)
        profile_text = self.profile_store.read_text(user_id)

        total = estimate_tokens(profile_text) + estimate_tokens(str(ctx["summary"]))
        for msg in ctx["messages"]:  # type: ignore[union-attr]
            total += estimate_tokens(str(msg["content"]))
        return total

    def _combined_facts(self, user_id: str, thread_id: str) -> dict[str, str]:
        """Merge facts from compact summary, recent messages, and persistent `User.md`."""

        scoped = self._scoped_thread_id(user_id, thread_id)
        ctx = self.compact_memory.context(scoped)

        facts: dict[str, str] = {}
        summary_facts, _ = _parse_summary_parts(str(ctx["summary"]))
        if summary_facts:
            facts = merge_profile_facts(facts, summary_facts)

        for msg in ctx["messages"]:  # type: ignore[union-attr]
            if msg["role"] != "user":
                continue
            recent_updates = self._extract_confident_updates(str(msg["content"]))
            if recent_updates:
                facts = merge_profile_facts(facts, recent_updates)

        profile_text = self.profile_store.read_text(user_id)
        if profile_text:
            structured = self.profile_store.facts(user_id)
            if structured:
                # Structured User.md values reflect latest persisted corrections.
                facts.update(structured)
            else:
                raw_updates = extract_profile_updates(profile_text)
                if raw_updates:
                    facts = merge_profile_facts(facts, raw_updates)

        return facts

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Generate a deterministic answer grounded in persistent profile and thread memory."""

        facts = self._combined_facts(user_id, thread_id)
        return answer_recall_from_facts(
            message,
            facts,
            no_info_reply="Mình chưa có thông tin này trong hồ sơ hoặc hội thoại hiện tại.",
        )

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
