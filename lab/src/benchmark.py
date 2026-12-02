from __future__ import annotations

import argparse
import dataclasses
import json
import tempfile
import unicodedata
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config

_REFUSAL_MARKERS = (
    "không biết",
    "chưa có thông tin",
    "không có thông tin",
    "chưa biết",
)


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations list from disk."""

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 1.0 if all expected substrings appear, 0.5 if partial, else 0.0."""

    targets = [_norm(item) for item in expected if _norm(item)]
    if not targets:
        return 0.0
    answer_norm = _norm(answer)
    hits = sum(1 for item in targets if item in answer_norm)
    if hits == len(targets):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality score in [0.0, 5.0] for offline evaluation.

    Formula:
    - Empty/blank response -> 0.0
    - Fact coverage (0.0 - 3.5): 3.5 * (matched_expected / total_expected)
    - Substance & non-refusal (0.0 - 1.0): +0.5 if len >= 8 chars, +0.5 if not a pure refusal
    - Conciseness (0.0 - 0.5): +0.5 if len <= 350 chars, +0.25 if <= 700 chars, else 0.0
    """

    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0

    targets = [_norm(item) for item in expected if _norm(item)]
    answer_norm = _norm(cleaned)
    coverage = (sum(1 for item in targets if item in answer_norm) / len(targets)) if targets else 0.0
    coverage_score = 3.5 * coverage

    is_refusal = any(marker in answer_norm for marker in _REFUSAL_MARKERS) and coverage == 0.0
    substance_score = 0.0
    if len(cleaned) >= 8:
        substance_score += 0.5
    if not is_refusal:
        substance_score += 0.5

    if len(cleaned) <= 350:
        conciseness_score = 0.5
    elif len(cleaned) <= 700:
        conciseness_score = 0.25
    else:
        conciseness_score = 0.0

    total = coverage_score + substance_score + conciseness_score
    return round(min(5.0, max(0.0, total)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over `conversations`, asking each recall question in a fresh thread."""

    users = list(dict.fromkeys(str(conv["user_id"]) for conv in conversations))
    before_bytes = sum(int(agent.memory_file_size(user_id)) for user_id in users)

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv["id"])
        train_thread = f"{conv_idx}:{conv_id}:train"
        used_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_idx}:{conv_id}:recall:{q_idx}"
            used_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, str(item["question"]))
            answer = str(result.get("response", ""))
            expected = [str(x) for x in item.get("expected_contains", [])]
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    after_bytes = sum(int(agent.memory_file_size(user_id)) for user_id in users)
    agent_tokens_only = sum(int(agent.token_usage(tid)) for tid in used_threads)
    prompt_tokens_processed = sum(int(agent.prompt_token_usage(tid)) for tid in used_threads)
    compactions = sum(int(agent.compaction_count(tid)) for tid in used_threads)

    avg_recall = (sum(recall_scores) / len(recall_scores)) if recall_scores else 0.0
    avg_quality = (sum(quality_scores) / len(quality_scores)) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=round(avg_recall, 3),
        response_quality=round(avg_quality, 2),
        memory_growth_bytes=after_bytes - before_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows into a Markdown table with all six required metrics."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_rows = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table_rows, headers=headers, tablefmt="github")


def _run_suite(conversations: list[dict[str, Any]], base_config: LabConfig) -> list[BenchmarkRow]:
    """Run Baseline and Advanced offline on clean isolated temporary state directories."""

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        baseline_dir = tmp_root / "baseline"
        advanced_dir = tmp_root / "advanced"
        baseline_dir.mkdir(parents=True, exist_ok=True)
        advanced_dir.mkdir(parents=True, exist_ok=True)

        baseline_cfg = dataclasses.replace(base_config, state_dir=baseline_dir)
        advanced_cfg = dataclasses.replace(base_config, state_dir=advanced_dir)

        baseline = BaselineAgent(baseline_cfg, force_offline=True)
        advanced = AdvancedAgent(advanced_cfg, force_offline=True)

        return [
            run_agent_benchmark("Baseline", baseline, conversations, baseline_cfg),
            run_agent_benchmark("Advanced", advanced, conversations, advanced_cfg),
        ]


def run_bonus_ablation(base_config: LabConfig, standard: list[dict[str, Any]]) -> str:
    """Run offline B1 (confidence threshold) and B2 (controlled memory decay) ablations."""

    confidence_suite = [
        {
            "id": "conf-01",
            "user_id": "conf_user",
            "turns": [
                "Mình tên là Minh Quân. Mình đang sống ở Huế và làm backend engineer.",
                "Có lẽ mình chuyển sang sống ở Đà Lạt nhưng chưa chắc.",
                "Mình đang cân nhắc làm product manager vào năm sau.",
                "Hình như đồ uống yêu thích của mình là trà xanh.",
            ],
            "recall_questions": [
                {
                    "question": "Mình tên gì, đang ở đâu và làm nghề gì?",
                    "expected_contains": ["Minh Quân", "Huế", "backend engineer"],
                },
            ],
        },
        {
            "id": "conf-02",
            "user_id": "conf_user",
            "turns": [
                "Đồ uống yêu thích là cà phê đen.",
            ],
            "recall_questions": [
                {
                    "question": "Hiện tại mình đang ở đâu, làm nghề gì và thích uống gì?",
                    "expected_contains": ["Huế", "backend engineer", "cà phê đen"],
                },
            ],
        },
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        b1_rows: list[BenchmarkRow] = []
        for label, threshold in (("Adv (threshold=0.0)", 0.0), ("Adv (threshold=0.7)", 0.7)):
            state_dir = tmp_root / f"b1_{threshold}"
            state_dir.mkdir(parents=True, exist_ok=True)
            cfg = dataclasses.replace(base_config, state_dir=state_dir, confidence_threshold=threshold)
            agent = AdvancedAgent(cfg, force_offline=True)
            b1_rows.append(run_agent_benchmark(label, agent, confidence_suite, cfg))

        b2_rows: list[BenchmarkRow] = []
        for label, half_life in (
            ("Adv (no decay)", None),
            ("Adv (half_life=18)", 18.0),
            ("Adv (half_life=8)", 8.0),
        ):
            state_dir = tmp_root / f"b2_{half_life}"
            state_dir.mkdir(parents=True, exist_ok=True)
            cfg = dataclasses.replace(base_config, state_dir=state_dir)
            agent = AdvancedAgent(cfg, force_offline=True, decay_half_life=half_life, decay_min_strength=0.35)
            b2_rows.append(run_agent_benchmark(label, agent, standard, cfg))

    return "\n".join(
        [
            "## Bonus B1 — Confidence Threshold Ablation (Hedged Noise Case)",
            format_rows(b1_rows),
            "",
            "## Bonus B2 — Controlled Memory Decay Ablation (Standard Suite)",
            format_rows(b2_rows),
        ]
    )


def run_live_comparison(base_config: LabConfig, conversations: list[dict[str, Any]], max_convs: int = 3) -> str:
    """Compare offline vs live mode on a slice of `conversations` when `base_config.live_mode` is True."""

    if not base_config.live_mode:
        return (
            "## Bonus B3 — Live Mode Not Enabled\n"
            "Set LAB_FORCE_OFFLINE=0, LLM_PROVIDER, LLM_MODEL, and credentials in `.env` "
            "(and install `lab/config/requirements-live.txt`) before running `--live`."
        )

    subset = conversations[: max(1, max_convs)]
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        specs = (
            ("Offline Baseline", BaselineAgent, True),
            ("Offline Advanced", AdvancedAgent, True),
            ("Live Baseline", BaselineAgent, False),
            ("Live Advanced", AdvancedAgent, False),
        )
        rows: list[BenchmarkRow] = []
        for idx, (label, cls, offline_flag) in enumerate(specs):
            state_dir = tmp_root / f"live_{idx}"
            state_dir.mkdir(parents=True, exist_ok=True)
            cfg = dataclasses.replace(base_config, state_dir=state_dir)
            agent = cls(cfg, force_offline=offline_flag)
            rows.append(run_agent_benchmark(label, agent, subset, cfg))

    return "\n".join(
        [
            f"## Bonus B3 — Offline vs Live Comparison ({len(subset)} conversations; provider={base_config.model.provider}, model={base_config.model.model_name})",
            format_rows(rows),
        ]
    )


def main() -> None:
    """Run Standard and Long-Context Stress benchmark suites and print comparison tables."""

    parser = argparse.ArgumentParser(description="Run Day18 Track3 offline memory benchmarks.")
    parser.add_argument("--bonus", action="store_true", help="Also run B1/B2 bonus ablation tables.")
    parser.add_argument("--live", action="store_true", help="Run B3 offline-vs-live comparison if configured.")
    parser.add_argument("--live-convs", type=int, default=3, help="Number of conversations for --live slice.")
    args = parser.parse_args()

    config = load_config(Path(__file__).resolve().parents[2])
    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    standard_rows = _run_suite(standard, config)
    stress_rows = _run_suite(stress, config)

    print("## Standard Benchmark (conversations.json)")
    print(format_rows(standard_rows))
    print()
    print("## Long-Context Stress Benchmark (advanced_long_context.json)")
    print(format_rows(stress_rows))

    if args.bonus:
        print()
        print(run_bonus_ablation(config, standard))

    if args.live:
        warnings.filterwarnings("ignore", message=".*sampling parameter.*", category=UserWarning)
        print()
        print(run_live_comparison(config, standard, max_convs=args.live_convs))


if __name__ == "__main__":
    main()
