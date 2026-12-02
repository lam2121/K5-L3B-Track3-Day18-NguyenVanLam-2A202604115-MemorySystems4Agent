from __future__ import annotations

import dataclasses
import unicodedata
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens

ROOT = Path(__file__).resolve().parents[3]


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated config rooted under `tmp_path` with a low compaction threshold."""

    base = load_config(ROOT)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return dataclasses.replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=100,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, read, edited once, isolated, and path-contained."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("user_one") == ""
    assert store.file_size("user_one") == 0

    written_path = store.write_text("user_one", "Huế và Huế và Đà Lạt")
    store.write_text("user_two", "Cần Thơ")
    assert written_path == store.path_for("user_one")
    assert store.read_text("user_one") == "Huế và Huế và Đà Lạt"

    assert store.edit_text("user_one", "Huế", "Nha Trang") is True
    assert store.read_text("user_one") == "Nha Trang và Huế và Đà Lạt"
    assert store.edit_text("user_one", "không có trong file", "X") is False
    assert store.read_text("user_two") == "Cần Thơ"
    assert store.file_size("user_one") == len("Nha Trang và Huế và Đà Lạt".encode("utf-8"))

    try:
        escaped = store.path_for("../../etc/passwd")
    except ValueError:
        pass
    else:
        assert escaped.resolve().is_relative_to(store.root_dir.resolve())


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent turns and early facts."""

    cfg = make_config(tmp_path)
    manager = CompactMemoryManager(
        threshold_tokens=cfg.compact_threshold_tokens,
        keep_messages=cfg.compact_keep_messages,
    )
    manager.append("thread-a", "user", "Mình tên là Bảo Trâm.")
    for idx in range(10):
        manager.append(
            "thread-a",
            "user",
            ("Tài liệu thiết kế hệ thống phân tán và lưu trữ nhật ký dài. " * 6) + f"#{idx}",
        )

    ctx = manager.context("thread-a")
    assert manager.compaction_count("thread-a") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread-a")
    assert len(ctx["messages"]) == cfg.compact_keep_messages
    assert ctx["messages"][-1]["content"].endswith("#9")
    assert "bảo trâm" in _norm(str(ctx["summary"]))

    manager.append("thread-b", "user", "Tin ngắn độc lập")
    assert manager.compaction_count("thread-b") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across new threads/restarts while Baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    fact_msg = "Mình tên là Thảo Vy. Mình đang sống ở Cần Thơ và làm kỹ sư dữ liệu."
    baseline.reply("outside_user", "session-1", fact_msg)
    advanced.reply("outside_user", "session-1", fact_msg)

    base_same = _norm(baseline.reply("outside_user", "session-1", "Mình tên gì?")["response"])
    base_new = _norm(baseline.reply("outside_user", "session-2", "Mình tên gì?")["response"])
    assert "thảo vy" in base_same
    assert "thảo vy" not in base_new
    assert baseline.memory_file_size("outside_user") == 0

    restarted = AdvancedAgent(cfg, force_offline=True)
    adv_new = _norm(
        restarted.reply(
            "outside_user",
            "session-2",
            "Mình tên gì, đang ở đâu và làm nghề gì?",
        )["response"]
    )
    assert "thảo vy" in adv_new
    assert "cần thơ" in adv_new
    assert "kỹ sư dữ liệu" in adv_new


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt tokens of Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(24):
        turn = ("Phân tích kiến trúc memory ba lớp cho AI agent với ngữ cảnh dài. " * 6) + str(idx)
        baseline.reply("bench_user", "long-thread", turn)
        advanced.reply("bench_user", "long-thread", turn)

    assert baseline.compaction_count("long-thread") == 0
    assert advanced.compaction_count("long-thread") > 0
    assert 0 < advanced.prompt_token_usage("long-thread") < baseline.prompt_token_usage("long-thread")
    assert advanced.token_usage("long-thread") >= estimate_tokens("long-thread")


def test_correction_and_noise_outside_dataset(tmp_path: Path) -> None:
    """Verify out-of-dataset correction overwrites old fact and rejects joke/meeting noise."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)
    agent.reply("u_ext", "t1", "Mình đang sống ở Hải Phòng. Mình làm giáo viên.")
    agent.reply("u_ext", "t1", "Mình không còn ở Hải Phòng, giờ mình chuyển sang sống ở Vũng Tàu.")
    agent.reply("u_ext", "t1", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("u_ext", "t1", "Chủ tịch chỉ là câu đùa, nghề của mình vẫn là giáo viên.")
    agent.reply("u_ext", "t2", "Mình có sống ở Hải Phòng không?")

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans = _norm(restarted.reply("u_ext", "t3", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"])
    assert "vũng tàu" in ans and "giáo viên" in ans
    assert "hải phòng" not in ans and "tokyo" not in ans and "chủ tịch" not in ans


def test_user_and_shared_thread_isolation(tmp_path: Path) -> None:
    """Verify distinct users sharing the same thread_id stay completely isolated."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)
    agent.reply("alice", "daily", "Mình tên là Ngọc Mai. Mình ở Đà Lạt.")
    agent.reply("bob", "daily", "Mình tên là Quốc Hùng. Mình ở Vinh.")

    alice_ans = _norm(agent.reply("alice", "daily", "Mình tên gì và ở đâu?")["response"])
    bob_fresh = _norm(agent.reply("bob", "fresh", "Mình tên gì và ở đâu?")["response"])
    assert "ngọc mai" in alice_ans and "đà lạt" in alice_ans
    assert "quốc hùng" not in alice_ans and "vinh" not in alice_ans
    assert "quốc hùng" in bob_fresh and "vinh" in bob_fresh
    assert "ngọc mai" not in bob_fresh and "đà lạt" not in bob_fresh
