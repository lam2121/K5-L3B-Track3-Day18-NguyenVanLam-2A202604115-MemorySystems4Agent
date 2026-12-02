from __future__ import annotations

import dataclasses
import unicodedata
from pathlib import Path

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import extract_profile_updates_with_confidence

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
