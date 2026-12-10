"""Judges combine scorers into a verdict.

``HeuristicJudge`` is deterministic and offline. ``LLMJudge`` asks an
OpenAI-compatible model to grade against a rubric and parses the JSON it
returns, keeping the raw response, the reason, the model name, a hash of
the exact prompt and the latency of the call so every score can be
audited after the fact.

Scoring weights
    heuristic judge: correctness 0.45, TF-IDF similarity 0.25, groundedness 0.30
    LLM judge:       correctness 0.50, groundedness 0.50 (the two axes of
                     the rubric; unchanged from earlier runs so scores stay
                     comparable)

Both renormalise over whichever components could be measured. A component
that could not be measured (no reference, no context) is reported as
``None`` rather than folded in as zero or one, and the runner reports how
many items fell in each bucket.
"""

from __future__ import annotations

import hashlib
import json
import time

from .scorers import TfidfSimilarity, groundedness, token_f1

WEIGHTS = {"correctness": 0.45, "semantic_similarity": 0.25, "groundedness": 0.30}
LLM_WEIGHTS = {"correctness": 0.50, "groundedness": 0.50}
PASS_THRESHOLD = 0.6


def _weighted_score(components: dict[str, float | None],
                    weights: dict[str, float] | None = None) -> float:
    """Weighted mean over the components that were actually measured."""
    weights = weights or WEIGHTS
    used = {k: v for k, v in components.items() if v is not None}
    total_weight = sum(weights[k] for k in used)
    if not used or total_weight == 0:
        return 0.0
    return round(sum(weights[k] * v for k, v in used.items()) / total_weight, 4)


class HeuristicJudge:
    """Rubric: correctness (vs reference), groundedness (vs context)."""

    def __init__(self, similarity: TfidfSimilarity | None = None) -> None:
        self.similarity = similarity or TfidfSimilarity()

    def grade(self, item: dict) -> dict:
        prediction = item["prediction"]
        reference = item.get("reference", "") or ""
        context = item.get("context", "") or ""
        correctness = token_f1(prediction, reference)
        semantic = self.similarity.similarity(prediction, reference) if reference.strip() else None
        grounded = groundedness(prediction, context)
        components = {
            "correctness": correctness,
            "semantic_similarity": semantic,
            "groundedness": grounded,
        }
        score = _weighted_score(components)
        hallucinated = None if grounded is None else (grounded < 0.5 and correctness < 0.3)
        return {
            "correctness": correctness,
            "semantic_similarity": semantic,
            "groundedness": grounded,
            "groundedness_skipped": grounded is None,
            "hallucination_flag": hallucinated,
            "score": score,
            "verdict": "pass" if score >= PASS_THRESHOLD and hallucinated is not True else "fail",
        }


class LLMJudge:
    """LLM-as-judge with a rubric prompt, robust JSON parsing and a trace."""

    RUBRIC = (
        "Grade the PREDICTION against the REFERENCE answer, using the CONTEXT "
        "as the only source of truth. Reply with a single JSON object: "
        '{"correctness": 0-1, "groundedness": 0-1, "hallucination": true/false, '
        '"reason": "one sentence"}'
    )

    def __init__(self, llm) -> None:
        self.llm = llm  # any client with .complete(system, user) -> str

    @property
    def model(self) -> str:
        return getattr(self.llm, "model", "") or ""

    def _prompt(self, item: dict) -> str:
        return (
            f"CONTEXT:\n{item.get('context') or '(none)'}\n\n"
            f"QUESTION:\n{item['question']}\n\n"
            f"REFERENCE:\n{item.get('reference') or '(none)'}\n\n"
            f"PREDICTION:\n{item['prediction']}"
        )

    def grade(self, item: dict) -> dict:
        user = self._prompt(item)
        prompt_sha = hashlib.sha256((self.RUBRIC + "\n" + user).encode("utf-8")).hexdigest()[:16]
        trace = {"judge_model": self.model, "judge_prompt_sha256": prompt_sha}
        raw = ""
        started = time.perf_counter()
        try:
            raw = self.llm.complete(self.RUBRIC, user)
            start, end = raw.find("{"), raw.rfind("}")
            if start == -1 or end == -1:
                raise ValueError(f"judge did not return JSON: {raw[:120]}")
            parsed = json.loads(raw[start : end + 1])
            correctness = float(parsed.get("correctness", 0))
            has_context = bool((item.get("context") or "").strip())
            grounded = float(parsed.get("groundedness", 0)) if has_context else None
            hallucinated = bool(parsed.get("hallucination", False)) if has_context else None
            score = _weighted_score({"correctness": correctness, "groundedness": grounded}, LLM_WEIGHTS)
            return {
                "correctness": correctness,
                "groundedness": grounded,
                "groundedness_skipped": grounded is None,
                "hallucination_flag": hallucinated,
                "score": score,
                "verdict": "pass" if score >= PASS_THRESHOLD and hallucinated is not True else "fail",
                "judge_reason": str(parsed.get("reason", ""))[:300],
                "judge_raw": raw[:4000],
                "judge_latency_ms": round((time.perf_counter() - started) * 1000, 3),
                **trace,
            }
        except Exception as exc:  # a judge failure must not kill the run
            return {
                "score": 0.0,
                "verdict": "judge_error",
                "judge_reason": str(exc)[:200],
                "judge_raw": raw[:4000],
                "judge_latency_ms": round((time.perf_counter() - started) * 1000, 3),
                **trace,
            }
