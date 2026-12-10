"""Evaluate the example dataset and write a Markdown report.

Usage:
    python demo.py                 # heuristic judge, fully offline
    LLM_BASE_URL=... LLM_API_KEY=... python demo.py --llm-judge

With ``--llm-judge`` the run also writes ``examples/llm_judge_trace.jsonl``:
one line per item with the raw judge response, the reason, the model name,
the prompt hash and the latency, so the scores in the report can be
audited later without re-running anything.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.report import render_markdown
from src.runner import run_evaluation

EXAMPLES = Path(__file__).parent / "examples"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm-judge", action="store_true")
    args = parser.parse_args()

    judge = None
    if args.llm_judge:
        from src.judges import LLMJudge
        from src.llm_client import OpenAICompatibleLLM

        judge = LLMJudge(OpenAICompatibleLLM())

    cost = os.environ.get("LLM_COST_PER_1K_TOKENS")
    result = run_evaluation(
        EXAMPLES / "qa_dataset.jsonl",
        judge=judge,
        cost_per_1k_tokens=float(cost) if cost else None,
    )
    report = render_markdown(result)
    report_path = EXAMPLES / ("llm_judge_report.md" if args.llm_judge else "sample_report.md")
    report_path.write_text(report, encoding="utf-8")

    if args.llm_judge:
        trace_path = EXAMPLES / "llm_judge_trace.jsonl"
        with trace_path.open("w", encoding="utf-8") as handle:
            for row in result["rows"]:
                handle.write(json.dumps({
                    "question": row["question"],
                    "verdict": row["verdict"],
                    "score": row["score"],
                    "reason": row.get("judge_reason"),
                    "raw_response": row.get("judge_raw"),
                    "model": row.get("judge_model"),
                    "prompt_sha256": row.get("judge_prompt_sha256"),
                    "latency_ms": row.get("judge_latency_ms"),
                }, ensure_ascii=False) + "\n")

    agg = result["aggregates"]
    print(f"evaluated {agg['items']} items ({'LLM judge' if args.llm_judge else 'heuristic judge, offline'})")
    if agg["judge_errors"]:
        print(f"  WARNING: {agg['judge_errors']} item(s) failed to grade; means cover {agg['graded_items']} items")
    for key in ("mean_score", "mean_correctness", "mean_groundedness",
                "hallucination_rate", "pass_rate"):
        print(f"  {key.replace('_', ' '):20} {agg[key]}")
    if agg.get("judge_calls") is not None:
        print(f"  judge p50/p95 (ms)   {agg['judge_p50_ms']} / {agg['judge_p95_ms']}")
        print(f"  judge calls/tokens   {agg['judge_calls']} / {agg['total_tokens']}")
    print("\nper-item:")
    for i, row in enumerate(result["rows"], 1):
        flag = ""
        if row.get("hallucination_flag"):
            flag = "  <-- hallucination"
        print(f"  [{i}] {row['verdict']:11} score={row['score']:.2f} "
              f"grounded={'-' if row.get('groundedness') is None else format(row['groundedness'], '.2f')} "
              f"{row['question'][:46]}{flag}")
    print(f"\nreport written to {report_path}")


if __name__ == "__main__":
    main()
