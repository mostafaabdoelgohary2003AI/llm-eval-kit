"""Batch evaluation runner: JSONL in, scored rows + aggregates out.

Aggregates state their own denominators. A judge that errors on some
items, or an item with no context (so groundedness cannot be measured),
is counted and reported rather than silently dropped from a mean.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .judges import HeuristicJudge
from .scorers import TfidfSimilarity

REQUIRED_FIELDS = {"question", "prediction"}


def load_dataset(path: str | Path) -> list[dict]:
    items = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        missing = REQUIRED_FIELDS - item.keys()
        if missing:
            raise ValueError(f"{path}:{line_no} missing fields: {sorted(missing)}")
        items.append(item)
    return items


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = int(round(pct / 100 * len(ordered) + 0.5)) - 1
    return round(ordered[max(0, min(len(ordered) - 1, rank))], 3)


def run_evaluation(dataset_path: str | Path, judge=None, cost_per_1k_tokens: float | None = None) -> dict:
    items = load_dataset(dataset_path)
    if judge is None:
        similarity = TfidfSimilarity().fit(
            [t for item in items for t in (item["prediction"], item.get("reference", ""))]
        )
        judge = HeuristicJudge(similarity)

    started = time.perf_counter()
    rows = []
    for item in items:
        grade = judge.grade(item)
        rows.append({**{k: item[k] for k in ("question", "prediction") if k in item}, **grade})
    wall_ms = round((time.perf_counter() - started) * 1000, 3)

    scored = [r for r in rows if r["verdict"] != "judge_error"]
    judge_errors = len(rows) - len(scored)
    grounded_rows = [r for r in scored if r.get("groundedness") is not None]
    flagged_rows = [r for r in scored if r.get("hallucination_flag") is not None]
    latencies = [r["judge_latency_ms"] for r in scored if r.get("judge_latency_ms") is not None]

    client_stats = judge.llm.stats() if hasattr(getattr(judge, "llm", None), "stats") else None
    total_tokens = client_stats["total_tokens"] if client_stats else None
    aggregates = {
        "items": len(rows),
        "graded_items": len(scored),
        "judge_errors": judge_errors,
        "partial": judge_errors > 0,
        "items_without_context": sum(1 for r in scored if r.get("groundedness") is None),
        "mean_score": _mean([r["score"] for r in scored]),
        "mean_correctness": _mean([r["correctness"] for r in scored if r.get("correctness") is not None]),
        "mean_groundedness": _mean([r["groundedness"] for r in grounded_rows]),
        "groundedness_items": len(grounded_rows),
        "hallucination_rate": _mean([float(r["hallucination_flag"]) for r in flagged_rows]),
        "hallucination_items": len(flagged_rows),
        "pass_rate": _mean([1.0 if r["verdict"] == "pass" else 0.0 for r in scored]),
        "wall_ms": wall_ms,
        "judge_p50_ms": _percentile(latencies, 50),
        "judge_p95_ms": _percentile(latencies, 95),
        "judge_calls": client_stats["calls"] if client_stats else None,
        "judge_retries": client_stats["retries"] if client_stats else None,
        "judge_model": client_stats["model"] if client_stats else None,
        "total_tokens": total_tokens,
        "estimated_cost_usd": (
            round(total_tokens / 1000 * cost_per_1k_tokens, 6)
            if total_tokens and cost_per_1k_tokens
            else None
        ),
    }
    return {"aggregates": aggregates, "rows": rows}
