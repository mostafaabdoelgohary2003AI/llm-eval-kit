import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.runner import load_dataset, run_evaluation


class FakeJudge:
    """Judge whose answers are scripted per item, with optional client stats."""

    def __init__(self, grades, stats=None):
        self.grades = list(grades)
        self.llm = self
        self._stats = stats

    def grade(self, item):
        return self.grades.pop(0)

    def stats(self):
        return self._stats


def _row(**over):
    base = {"score": 0.8, "correctness": 0.8, "groundedness": 0.8,
            "hallucination_flag": False, "verdict": "pass"}
    base.update(over)
    return base


def _write(tmp_path, items):
    path = tmp_path / "set.jsonl"
    path.write_text("\n".join(json.dumps(i) for i in items) + "\n", encoding="utf-8")
    return path


def test_judge_errors_are_counted_not_silently_dropped(tmp_path):
    path = _write(tmp_path, [
        {"question": "a", "prediction": "x", "reference": "x", "context": "c"},
        {"question": "b", "prediction": "y", "reference": "y", "context": "c"},
    ])
    judge = FakeJudge([
        _row(score=1.0),
        {"score": 0.0, "verdict": "judge_error", "judge_reason": "timeout"},
    ])
    agg = run_evaluation(path, judge=judge)["aggregates"]
    assert agg["items"] == 2
    assert agg["graded_items"] == 1
    assert agg["judge_errors"] == 1
    assert agg["partial"] is True
    assert agg["mean_score"] == 1.0
    assert agg["pass_rate"] == 1.0


def test_items_without_context_are_excluded_from_groundedness(tmp_path):
    path = _write(tmp_path, [
        {"question": "a", "prediction": "x", "reference": "x", "context": "c"},
        {"question": "b", "prediction": "y", "reference": "y"},
    ])
    judge = FakeJudge([
        _row(groundedness=1.0),
        _row(groundedness=None, hallucination_flag=None),
    ])
    agg = run_evaluation(path, judge=judge)["aggregates"]
    assert agg["items_without_context"] == 1
    assert agg["groundedness_items"] == 1
    assert agg["mean_groundedness"] == 1.0
    assert agg["hallucination_items"] == 1
    assert agg["hallucination_rate"] == 0.0


def test_latency_tokens_and_cost_are_reported(tmp_path):
    path = _write(tmp_path, [{"question": "a", "prediction": "x", "reference": "x", "context": "c"}])
    stats = {"model": "m", "calls": 1, "retries": 0, "seconds": 0.4,
             "latencies_ms": [120.0], "prompt_tokens": 100, "completion_tokens": 20,
             "total_tokens": 120}
    judge = FakeJudge([_row(judge_latency_ms=120.0)], stats=stats)
    agg = run_evaluation(path, judge=judge, cost_per_1k_tokens=0.5)["aggregates"]
    assert agg["judge_model"] == "m"
    assert agg["judge_calls"] == 1
    assert agg["judge_p50_ms"] == 120.0
    assert agg["judge_p95_ms"] == 120.0
    assert agg["total_tokens"] == 120
    assert agg["estimated_cost_usd"] == 0.06


def test_cost_is_absent_without_a_price(tmp_path):
    path = _write(tmp_path, [{"question": "a", "prediction": "x", "reference": "x", "context": "c"}])
    agg = run_evaluation(path, judge=FakeJudge([_row()]))["aggregates"]
    assert agg["estimated_cost_usd"] is None
    assert agg["judge_calls"] is None


def test_heuristic_run_has_no_client_stats(tmp_path):
    path = _write(tmp_path, [{"question": "a", "prediction": "x", "reference": "x", "context": "c"}])
    agg = run_evaluation(path)["aggregates"]
    assert agg["judge_calls"] is None
    assert agg["wall_ms"] >= 0


def test_load_dataset_rejects_missing_fields(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"question": "a"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing fields"):
        load_dataset(path)


def test_load_dataset_skips_blank_lines(tmp_path):
    path = tmp_path / "ok.jsonl"
    path.write_text('\n{"question": "a", "prediction": "b"}\n\n', encoding="utf-8")
    assert len(load_dataset(path)) == 1
