from __future__ import annotations

from dataclasses import dataclass
import dataclasses
import unicodedata
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens, extract_profile_updates_with_confidence, invoke_live_with_retry

ROOT = Path(__file__).resolve().parents[3]


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _make_bonus_config(tmp_path: Path, confidence_threshold: float = 0.7):
    base = load_config(ROOT)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return dataclasses.replace(
        base,
        state_dir=state_dir,
        confidence_threshold=confidence_threshold,
        compact_threshold_tokens=200,
        compact_keep_messages=2,
    )


def test_b1_confidence_scoring_separates_clear_and_hedged_claims() -> None:
    """B1: clear statements score >= 0.7 while hedged statements score < 0.7."""

    clear = extract_profile_updates_with_confidence("Mình đang sống ở Huế. Nghề nghiệp hiện tại là backend engineer.")
    hedged = extract_profile_updates_with_confidence("Có lẽ mình chuyển sang sống ở Đà Lạt. Mình đang cân nhắc làm product manager.")

    assert clear["location"][0] == "Huế" and clear["location"][1] >= 0.7
    assert clear["profession"][0] == "backend engineer" and clear["profession"][1] >= 0.7
    assert hedged["location"][0] == "Đà Lạt" and hedged["location"][1] < 0.7
    assert hedged["profession"][0] == "product manager" and hedged["profession"][1] < 0.7


def test_b1_confidence_threshold_blocks_low_confidence_overwrite(tmp_path: Path) -> None:
    """B1 before/after: threshold=0.7 preserves true facts; threshold=0.0 lets hedges overwrite."""

    turns = [
        "Mình tên là Minh Quân. Mình đang sống ở Huế và làm backend engineer.",
        "Có lẽ mình chuyển sang sống ở Đà Lạt nhưng chưa chắc.",
        "Mình đang cân nhắc làm product manager vào năm sau.",
    ]

    unfiltered_agent = AdvancedAgent(_make_bonus_config(tmp_path / "t0", confidence_threshold=0.0), force_offline=True)
    filtered_agent = AdvancedAgent(_make_bonus_config(tmp_path / "t07", confidence_threshold=0.7), force_offline=True)
    strict_agent = AdvancedAgent(_make_bonus_config(tmp_path / "t99", confidence_threshold=0.99), force_offline=True)

    for turn in turns:
        unfiltered_agent.reply("u", "t1", turn)
        filtered_agent.reply("u", "t1", turn)
        strict_agent.reply("u", "t1", turn)

    ans_unfiltered = _norm(unfiltered_agent.reply("u", "fresh", "Mình đang ở đâu và làm nghề gì?")["response"])
    ans_filtered = _norm(filtered_agent.reply("u", "fresh", "Mình đang ở đâu và làm nghề gì?")["response"])
    ans_strict = _norm(strict_agent.reply("u", "fresh", "Mình tên gì và ở đâu?")["response"])

    assert "đà lạt" in ans_unfiltered and "product manager" in ans_unfiltered
    assert "huế" in ans_filtered and "backend engineer" in ans_filtered
    assert "đà lạt" not in ans_filtered and "product manager" not in ans_filtered
    assert "minh quân" not in ans_strict and "huế" not in ans_strict


def test_b2_memory_decay_time_and_frequency_effects(tmp_path: Path) -> None:
    """B2: reinforced facts survive longer than single-mention facts; unreinforced valid facts risk decay."""

    cfg = _make_bonus_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True, decay_half_life=4.0, decay_min_strength=0.35)

    # Turn 1: mention pet once and location once.
    agent.reply("u_decay", "s1", "Mình đang sống ở Huế. Mình nuôi một bé corgi tên Bơ.")
    # Turns 2-4: reinforce location multiple times, never mention pet again.
    agent.reply("u_decay", "s1", "Mình vẫn ở Huế.")
    agent.reply("u_decay", "s1", "Mình đang sống ở Huế để làm việc.")
    agent.reply("u_decay", "s1", "Mình vẫn đang ở Huế.")
    # Turns 5-10: filler turns advancing logical time without mentioning either fact.
    for idx in range(6):
        agent.reply("u_decay", "s2", f"Hôm nay trời mát, mình đọc tài liệu kỹ thuật số {idx}.")

    # After 9 turns without pet reinforcement (age=9, count=1, half_life=4 -> strength ~0.21 < 0.35),
    # pet decays from User.md while heavily reinforced location (age=6, count=4, eff_hl=10 -> strength ~0.66) survives.
    facts_after = agent.profile_store.facts("u_decay")
    assert facts_after.get("location") == "Huế"
    assert "pet" not in facts_after

    recall_loc = _norm(agent.reply("u_decay", "fresh_loc", "Hiện tại mình đang ở đâu?")["response"])
    recall_pet = _norm(agent.reply("u_decay", "fresh_pet", "Mình nuôi con gì?")["response"])
    assert "huế" in recall_loc
    assert "corgi" not in recall_pet


@dataclass
class _FakeMsg:
    type: str
    content: str
    usage_metadata: dict[str, int] | None = None


class _FakeCompiledGraph:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, object]] = []

    def invoke(self, payload, config=None, context=None):
        thread_id = config["configurable"]["thread_id"]
        user_text = payload["messages"][-1]["content"]
        self.calls.append((thread_id, user_text, context))
        human = _FakeMsg(type="human", content=user_text)
        ai = _FakeMsg(
            type="ai",
            content=f"Phản hồi live giả lập cho: {user_text}",
            usage_metadata={"input_tokens": 42},
        )
        return {"messages": [human, ai]}


def test_b3_live_routing_and_force_offline_guard(tmp_path: Path) -> None:
    """B3: verify force_offline skips live initialization and _reply_live extracts response and usage."""

    live_cfg = dataclasses.replace(_make_bonus_config(tmp_path), live_mode=True)

    # Even with live_mode=True, force_offline=True must stay completely offline without building LangChain agent.
    offline_base = BaselineAgent(live_cfg, force_offline=True)
    offline_adv = AdvancedAgent(live_cfg, force_offline=True)
    assert offline_base.langchain_agent is None
    assert offline_adv.langchain_agent is None
    assert offline_base.reply("u", "t1", "Xin chào")["mode"] == "offline"
    assert offline_adv.reply("u", "t1", "Xin chào")["mode"] == "offline"

    # Inject a deterministic fake LangChain compiled graph to verify _reply_live path without network calls.
    base_live = BaselineAgent(_make_bonus_config(tmp_path / "b"), force_offline=False)
    adv_live = AdvancedAgent(_make_bonus_config(tmp_path / "a"), force_offline=False)
    fake_base_graph = _FakeCompiledGraph()
    fake_adv_graph = _FakeCompiledGraph()
    base_live.langchain_agent = fake_base_graph
    adv_live.langchain_agent = fake_adv_graph

    base_res = base_live.reply("u1", "t_live", "Xin chào")
    adv_res = adv_live.reply("u1", "t_live", "Mình ở Huế")

    assert base_res["mode"] == "live" and base_res["prompt_tokens"] == 42
    assert adv_res["mode"] == "live" and adv_res["prompt_tokens"] == 42
    assert base_live.prompt_token_usage("t_live") == 42
    assert adv_live.prompt_token_usage("t_live") == 42
    assert base_live.token_usage("t_live") == estimate_tokens("Xin chào") + estimate_tokens(base_res["response"])
    assert adv_live.token_usage("t_live") == estimate_tokens("Mình ở Huế") + estimate_tokens(adv_res["response"])
    assert fake_adv_graph.calls[0][2].user_id == "u1"


def test_b3_live_retry_recovers_from_transient_503() -> None:
    """B3: verify transient 503/429 API errors are retried cleanly."""

    class _FlakyGraph:
        def __init__(self) -> None:
            self.attempts = 0

        def invoke(self, payload, config=None):
            self.attempts += 1
            if self.attempts < 3:
                raise RuntimeError("503 UNAVAILABLE: high demand")
            return {"messages": [_FakeMsg(type="ai", content="OK after retry")]}

    graph = _FlakyGraph()
    result = invoke_live_with_retry(
        graph,
        {"messages": [{"role": "user", "content": "ping"}]},
        config={"configurable": {"thread_id": "t"}},
        max_retries=3,
        base_delay=0.0,
    )
    assert graph.attempts == 3
    assert result["messages"][-1].content == "OK after retry"
