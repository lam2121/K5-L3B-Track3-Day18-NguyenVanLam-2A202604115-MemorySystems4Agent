from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    answer_recall_from_facts,
    estimate_tokens,
    extract_profile_updates,
    merge_profile_facts,
)
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only (no persistent `User.md`, no compaction)."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Process one user turn within `thread_id` and return response plus token counts."""

        if not self.force_offline and self.langchain_agent is not None:
            result = self.langchain_agent.invoke(
                {"messages": [{"role": "user", "content": message}]},
                config={"configurable": {"thread_id": thread_id}},
            )
            response_text = str(result["messages"][-1].content)
            return {"response": response_text, "mode": "live"}
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        """Return cumulative agent token count (user + assistant turns) for `thread_id`."""

        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        """Return cumulative prompt context tokens processed across turns in `thread_id`."""

        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _in_thread_facts(self, session: SessionState) -> dict[str, str]:
        """Extract facts strictly from prior and current messages in this single thread."""

        facts: dict[str, str] = {}
        for msg in session.messages:
            if msg["role"] != "user":
                continue
            updates = extract_profile_updates(msg["content"])
            if updates:
                facts = merge_profile_facts(facts, updates)
        return facts

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Handle one turn deterministically offline using only within-thread RAM history."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Baseline passes full thread history (including current user message) into every turn.
        prompt_tokens = sum(estimate_tokens(msg["content"]) for msg in session.messages)
        facts = self._in_thread_facts(session)
        response_text = answer_recall_from_facts(
            message,
            facts,
            no_info_reply="Mình chưa có thông tin này trong phiên trò chuyện hiện tại.",
        )

        session.messages.append({"role": "assistant", "content": response_text})
        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        session.token_usage += turn_tokens
        session.prompt_tokens_processed += prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "agent_tokens": turn_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
