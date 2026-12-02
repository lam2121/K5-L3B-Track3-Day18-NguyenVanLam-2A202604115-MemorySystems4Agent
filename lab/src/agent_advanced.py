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
    invoke_live_with_retry,
    merge_profile_facts,
)
from model_provider import (
    build_chat_model,
    input_tokens_from_usage,
    message_text,
    turn_messages,
)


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
        self._live_compactions: dict[str, int] = {}
        self._live_prev_msg_count: dict[str, int] = {}
        self.last_pruned_fields: list[str] = []

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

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
            return self._reply_live(user_id, thread_id, message)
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
        return sum(
            self.compact_memory.compaction_count(scoped) + self._live_compactions.get(scoped, 0)
            for scoped in scopes
        )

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

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Invoke the live LangChain agent with `User.md` tools, dynamic prompt, and summarization."""

        if self.decay_half_life is not None:
            step = self.profile_store.advance_decay_step(user_id)
            self.last_pruned_fields = self.profile_store.apply_decay(
                user_id,
                current_step=step,
                half_life=self.decay_half_life,
                min_strength=self.decay_min_strength,
            )

        scoped = self._scoped_thread_id(user_id, thread_id)
        ctx = AgentContext(user_id=user_id, memory_path=str(self.profile_store.path_for(user_id)))
        result = invoke_live_with_retry(
            self.langchain_agent,
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": scoped}},
            context=ctx,
        )

        all_msgs = result.get("messages", [])
        new_msgs = turn_messages(all_msgs)
        last_msg = new_msgs[-1] if new_msgs else all_msgs[-1]
        response_text = message_text(last_msg)

        prev_count = self._live_prev_msg_count.get(scoped, 0)
        if prev_count > 0 and len(all_msgs) <= prev_count:
            self._live_compactions[scoped] = self._live_compactions.get(scoped, 0) + 1
        self._live_prev_msg_count[scoped] = len(all_msgs)

        provider_input = input_tokens_from_usage(new_msgs)
        if provider_input is not None:
            prompt_tokens = provider_input
        else:
            profile_tokens = estimate_tokens(self.profile_store.read_text(user_id))
            msg_tokens = sum(estimate_tokens(message_text(m)) for m in all_msgs)
            prompt_tokens = profile_tokens + msg_tokens

        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "agent_tokens": turn_tokens,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        """Build optional live LangChain agent with `User.md` tools, dynamic prompt, and summarization."""

        from langchain.agents import create_agent
        from langchain.agents.middleware import SummarizationMiddleware, dynamic_prompt
        try:
            from langchain.agents.middleware import ModelRequest
        except ImportError:
            from langchain.agents.middleware.types import ModelRequest
        from langchain.tools import tool
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.runtime import get_runtime

        # Expose lazy-imported annotation in module globals because
        # `from __future__ import annotations` defers typing resolution.
        globals()["ModelRequest"] = ModelRequest

        profile_store = self.profile_store
        confidence_threshold = self.config.confidence_threshold

        def _ctx_user_id(runtime_ctx: Any) -> str:
            if isinstance(runtime_ctx, dict):
                return str(runtime_ctx["user_id"])
            return str(runtime_ctx.user_id)

        def _current_user_id() -> str:
            return _ctx_user_id(get_runtime(AgentContext).context)

        @tool
        def read_user_profile(section: str = "all") -> str:
            """Read the persistent `User.md` profile for the current user (`section` defaults to `'all'`)."""

            _ = section
            return profile_store.read_text(_current_user_id()) or "(Chưa có hồ sơ User.md)"

        @tool
        def write_user_profile(content: str) -> str:
            """Overwrite the persistent `User.md` profile with clean Markdown."""

            profile_store.write_text(_current_user_id(), content)
            return "Đã lưu hồ sơ User.md."

        @tool
        def edit_user_profile(search_text: str, replacement: str) -> str:
            """Replace the first occurrence of `search_text` inside `User.md`."""

            changed = profile_store.edit_text(_current_user_id(), search_text, replacement)
            return "Đã cập nhật User.md." if changed else "Không tìm thấy đoạn cần sửa trong User.md."

        @tool
        def upsert_user_fact(field: str, value: str) -> str:
            """Update or replace one structured profile field in `User.md`."""

            profile_store.upsert_facts(_current_user_id(), {field: value})
            return f"Đã cập nhật trường '{field}' trong User.md."

        @dynamic_prompt
        def profile_system_prompt(request: ModelRequest) -> str:
            uid = _ctx_user_id(request.runtime.context)
            profile_text = profile_store.read_text(uid) or "(Chưa có hồ sơ User.md)"
            return (
                "Bạn là trợ lý AI có bộ nhớ dài hạn theo từng người dùng.\n"
                f"Ngưỡng tin cậy tối thiểu để ghi fact mới: {confidence_threshold:.2f}.\n"
                "Quy tắc:\n"
                "- Chỉ lưu fact ổn định (tên, nơi ở hiện tại, nghề nghiệp, style trả lời, sở thích, đồ uống, món ăn, thú cưng) bằng tool.\n"
                "- Không lưu câu hỏi, câu đùa, suy đoán lưỡng lự hay địa điểm chỉ đi họp/du lịch ngắn ngày.\n"
                "- Khi người dùng đính chính fact cũ, cập nhật đè bằng giá trị mới và không lặp lại fact cũ như còn hiệu lực.\n"
                "- Trả lời ngắn gọn, bám sát style người dùng ưa thích.\n\n"
                f"Hồ sơ hiện tại (`User.md` của user `{uid}`):\n{profile_text}"
            )

        model = build_chat_model(self.config.model)
        return create_agent(
            model=model,
            tools=[read_user_profile, write_user_profile, edit_user_profile, upsert_user_fact],
            checkpointer=InMemorySaver(),
            context_schema=AgentContext,
            middleware=[
                profile_system_prompt,
                SummarizationMiddleware(
                    model=model,
                    trigger=("tokens", self.config.compact_threshold_tokens),
                    keep=("messages", self.config.compact_keep_messages),
                ),
            ],
        )
