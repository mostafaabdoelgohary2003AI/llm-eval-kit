import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.report import render_markdown


def _agg(**over):
    base = {
        "items": 2, "graded_items": 2, "judge_errors": 0, "partial": False,
        "items_without_context": 0, "mean_score": 0.5, "mean_correctness": 0.5,
        "mean_groundedness": 0.5, "groundedness_items": 2, "hallucination_rate": 0.0,
        "hallucination_items": 2, "pass_rate": 0.5, "wall_ms": 3.0,
        "judge_p50_ms": None, "judge_p95_ms": None, "judge_calls": None,
        "judge_retries": None, "judge_model": None, "total_tokens": None,
        "estimated_cost_usd": None,
    }
    base.update(over)
    return base


ROWS = [
    {"question": "a", "prediction": "x", "verdict": "pass", "score": 0.8,
     "correctness": 0.8, "groundedness": 0.8, "hallucination_flag": False},
    {"question": "b", "prediction": "y", "verdict": "fail", "score": 0.2,
     "correctness": 0.2, "groundedness": None, "hallucination_flag": None},
]


def test_offline_report_states_denominators():
    text = render_markdown({"aggregates": _agg(), "rows": ROWS})
    assert "| items | 2 |" in text
    assert "| graded items | 2 |" in text
    assert "offline heuristic judge" in text
    assert "not measured" in text


def test_partial_run_is_announced_at_the_top():
    text = render_markdown({"aggregates": _agg(judge_errors=1, graded_items=1, partial=True), "rows": ROWS})
    assert text.splitlines()[2].startswith("> **Partial run:**")
    assert "1 of 2 items could not be graded" in text


def test_missing_context_is_announced():
    text = render_markdown({"aggregates": _agg(items_without_context=1), "rows": ROWS})
    assert "had no context" in text


def test_judge_evidence_section_renders_reasons():
    rows = [dict(ROWS[0], judge_reason="matches the source", judge_prompt_sha256="abc123",
                 judge_latency_ms=42.0, judge_model="m")]
    text = render_markdown({"aggregates": _agg(judge_calls=1, judge_model="m",
                                               judge_p50_ms=42.0, judge_p95_ms=42.0,
                                               total_tokens=120, estimated_cost_usd=0.001),
                            "rows": rows})
    assert "## Judge evidence" in text
    assert "matches the source" in text
    assert "abc123" in text
    assert "estimated cost | 0.001 USD" in text
