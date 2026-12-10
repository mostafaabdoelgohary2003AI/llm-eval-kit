"""Render an evaluation result as a Markdown report.

The report leads with what could not be measured (judge errors, items with
no context) before the scores, and it carries the judge's own reason for
every item so a reader can audit a verdict instead of trusting a number.
Full raw judge responses live in the trace file the demo writes next to
the report.
"""

from __future__ import annotations


def _fmt(value) -> str:
    return "-" if value is None else str(value)


def render_markdown(result: dict, title: str = "LLM evaluation report") -> str:
    agg = result["aggregates"]
    lines = [f"# {title}", ""]

    if agg.get("judge_errors"):
        lines += [
            f"> **Partial run:** {agg['judge_errors']} of {agg['items']} items could not be "
            f"graded (judge errors). Every mean below is over the {agg['graded_items']} "
            "graded items only, and the pass rate uses the same denominator.",
            "",
        ]
    if agg.get("items_without_context"):
        lines += [
            f"> **{agg['items_without_context']} item(s) had no context**, so groundedness "
            "and the hallucination flag were not measured for them. They are excluded "
            "from those two means instead of being scored as fully grounded.",
            "",
        ]

    lines += [
        "| metric | value |",
        "| --- | --- |",
        f"| items | {agg['items']} |",
        f"| graded items | {agg['graded_items']} |",
        f"| judge errors | {agg['judge_errors']} |",
        f"| items without context | {agg['items_without_context']} |",
        f"| mean score | {_fmt(agg['mean_score'])} |",
        f"| mean correctness | {_fmt(agg['mean_correctness'])} |",
        f"| mean groundedness | {_fmt(agg['mean_groundedness'])} (over {agg['groundedness_items']} items) |",
        f"| hallucination rate | {_fmt(agg['hallucination_rate'])} (over {agg['hallucination_items']} items) |",
        f"| pass rate | {_fmt(agg['pass_rate'])} |",
        "",
    ]

    if agg.get("judge_calls") is not None:
        lines += [
            "## Judge cost and latency",
            "",
            "| metric | value |",
            "| --- | --- |",
            f"| judge model | {_fmt(agg.get('judge_model'))} |",
            f"| judge calls | {agg['judge_calls']} |",
            f"| judge retries | {_fmt(agg.get('judge_retries'))} |",
            f"| judge p50 latency | {_fmt(agg.get('judge_p50_ms'))} ms |",
            f"| judge p95 latency | {_fmt(agg.get('judge_p95_ms'))} ms |",
            f"| total tokens | {_fmt(agg.get('total_tokens'))} |",
            f"| estimated cost | {_fmt(agg.get('estimated_cost_usd'))} USD |",
            "",
        ]
    else:
        lines += [
            "## Run cost and latency",
            "",
            "| metric | value |",
            "| --- | --- |",
            "| judge model | offline heuristic judge (no API calls) |",
            f"| wall time for the whole set | {agg['wall_ms']} ms |",
            "",
        ]

    lines += [
        "| # | verdict | score | correctness | groundedness | hallucination | question |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, row in enumerate(result["rows"], 1):
        question = row["question"].replace("|", "\\|")[:60]
        flag = row.get("hallucination_flag")
        flag_text = "not measured" if flag is None else ("yes" if flag else "no")
        lines.append(
            f"| {i} | {row['verdict']} | {_fmt(row['score'])} | "
            f"{_fmt(row.get('correctness'))} | {_fmt(row.get('groundedness'))} | "
            f"{flag_text} | {question} |"
        )

    evidence = [r for r in result["rows"] if r.get("judge_reason")]
    if evidence:
        lines += [
            "",
            "## Judge evidence",
            "",
            "| # | verdict | reason | prompt hash | latency (ms) |",
            "| --- | --- | --- | --- | --- |",
        ]
        for i, row in enumerate(result["rows"], 1):
            if not row.get("judge_reason"):
                continue
            reason = row["judge_reason"].replace("|", "\\|")
            lines.append(
                f"| {i} | {row['verdict']} | {reason} | "
                f"{row.get('judge_prompt_sha256', '-')} | {_fmt(row.get('judge_latency_ms'))} |"
            )
        lines += [
            "",
            "Full raw judge responses are written to `examples/llm_judge_trace.jsonl`.",
        ]

    lines += [
        "",
        "## Reading this report",
        "",
        "- Rows flagged for hallucination assert content the source context does not",
        "  support. Investigate those first: they are the dangerous failures, not the",
        "  low-scoring ones.",
        "- A low score with high groundedness usually means the retriever supplied the",
        "  wrong passage, which is a retrieval problem rather than a generation problem.",
        "- Scores are only comparable across runs that used the same judge, the same",
        "  weights and the same item set.",
        "",
    ]
    return "\n".join(lines)
