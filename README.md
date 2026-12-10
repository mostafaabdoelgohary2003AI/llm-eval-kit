<p align="center"><img src="assets/logo.png" width="128" alt="llm-eval-kit logo"></p>

# llm-eval-kit

An evaluation harness for LLM outputs: deterministic scorers, a heuristic
rubric judge, an optional LLM-as-judge, and Markdown reports that keep the
judge's own reasoning next to every score. Built to answer one question
honestly: *is this answer actually good, or does it just sound good?*

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

## Why

LLM features ship on vibes far too often. This kit makes evaluation a runnable
artifact: a labelled dataset (JSONL), one command, and a report that separates
wrong answers from ungrounded answers, with the evidence needed to audit both.

## What it measures

| metric | source of truth | question it answers |
| --- | --- | --- |
| token F1 | reference answer | does it say the right things? |
| TF-IDF cosine | reference answer | is it the right answer, paraphrased? |
| groundedness | retrieved context | does the source actually support it? |
| hallucination flag | both | does it assert unsupported claims? |

**Scoring weights.** The heuristic judge scores `0.45 × correctness + 0.25 ×
TF-IDF similarity + 0.30 × groundedness`, renormalised over whichever
components could be measured. The LLM judge scores `0.50 × correctness + 0.50
× groundedness` (the two axes of its rubric; unchanged from earlier runs so
scores stay comparable). An item passes at `score ≥ 0.6` with no hallucination
flag.

**A component that cannot be measured is reported as missing, not filled in.**
An answer with no context has no groundedness score and no hallucination flag,
because a source-less answer cannot be shown to be grounded. Those items are
counted (`items without context`) and excluded from those two means.

## Quickstart

```bash
pip install -r requirements.txt
python demo.py     # offline, heuristic judge, writes examples/sample_report.md
```

Bring your own data, one JSON object per line:

```json
{"question": "...", "context": "...", "reference": "...", "prediction": "..."}
```

`context` is what the system retrieved (for RAG), `reference` is your golden
answer, `prediction` is what the LLM actually answered.

With a hosted judge:

```bash
export LLM_API_KEY="..."                       # Gemini API key by default
export LLM_COST_PER_1K_TOKENS="0.0001"         # optional: adds a cost estimate
python demo.py --llm-judge
```

## What a run looks like (real output, `examples/qa_dataset.jsonl`)

```text
evaluated 5 items (heuristic judge, offline)
  mean score           0.4351
  mean correctness     0.3384
  mean groundedness    0.6327
  hallucination rate   0.2
  pass rate            0.4

per-item:
  [1] pass        score=0.62 grounded=0.94 What was Omar's role in FireGuard?
  [2] fail        score=0.18 grounded=0.40 What was Omar's role in FireGuard?  <-- hallucination
  [3] fail        score=0.35 grounded=0.71 How many charging sessions did the Warsaw proj
  [4] pass        score=0.63 grounded=0.53 ما المشكلة التي يحلها RAG؟
  [5] fail        score=0.39 grounded=0.57 How many charging sessions did the Warsaw proj
```

Item 2 is the one planted hallucination in the 5-item example set, so this is a
smoke test of the mechanism, not a measured recall ("trained the YOLO model
himself, 99% accuracy" — the context says his role was deployment). The judge
catches it by triangulating low groundedness against low correctness, which a
similarity-only check would miss.

## The LLM-as-judge run, and how to check it

`python demo.py --llm-judge` writes two files:

- `examples/llm_judge_report.md` — the scores plus a **judge evidence** table:
  the judge's one-sentence reason, a hash of the exact prompt and the latency
  for every item.
- `examples/llm_judge_trace.jsonl` — the **raw response** from the model for
  every item, next to the model name, the prompt hash and the latency. Nothing
  in the report has to be taken on trust: the trace shows what the judge
  actually returned.

The stored run in `examples/` is real. Re-run on 10 December 2026 against
`gemini-3.1-flash-lite` over the 5 example items, it reproduced the stored
numbers exactly:

| metric | heuristic judge | LLM judge |
| --- | --- | --- |
| mean score | 0.4351 | 0.5 |
| mean correctness | 0.3384 | 0.4 |
| mean groundedness | 0.6327 | 0.6 |
| hallucination rate | 0.2 | 0.4 |
| pass rate | 0.4 | 0.4 |
| judge calls / tokens | — (offline) | 5 / 1123 |
| judge latency p50 / p95 | — | 537 ms / 24,194 ms |

The two judges agree on the pass rate and disagree on which items are
hallucinations, which is the reason to run both tiers. The p95 is honest and
uncomfortable: one of the five calls took 24 seconds, and a mean of ~1 s would
have hidden it.

Five items is a smoke test. Treat it as a check that the mechanism works, never
as a benchmark.

## Design decisions

- **Heuristic first, LLM second.** The deterministic judge runs in CI on every
  commit for free; the LLM judge runs before a release, where its cost and its
  latency are acceptable.
- **Evidence over scores.** Every judged row keeps its raw response, reason,
  prompt hash, model and latency. A score that changes between runs can then be
  traced to a system change or a judge change instead of guessed at.
- **Missing data is reported, not imputed.** No context means no groundedness
  score; a failed judge call means the item is excluded from the means and the
  run is marked partial at the top of the report.
- **Two numbers instead of one.** Correctness and groundedness are reported
  separately because "wrong answer" and "unsupported answer" need different
  fixes: the first is a generation problem, the second is usually a retrieval
  problem.

## Known limitations

- Surface-overlap judges underestimate good paraphrases; that is exactly why
  `LLMJudge` exists as the second tier. Use heuristics for CI, LLM-as-judge for
  release decisions.
- Word-level groundedness will not catch a subtly twisted claim: swapping "not"
  for "is" keeps almost every word.
- The heuristic judge is English-token oriented; Arabic answers are scored
  through the same tokenizer, which splits on whitespace and punctuation and
  does not handle Arabic morphology. Treat non-English heuristic scores as
  indicative only.
- Five items is a demo. Real sets start at ~100.
- A judge error currently drops the item from the means rather than retrying
  it; the report says how many items that was.

## Project structure

```text
src/
  scorers.py    # exact match, token F1, groundedness, TF-IDF similarity
  judges.py     # HeuristicJudge (offline) + LLMJudge (rubric -> JSON + trace)
  runner.py     # JSONL loading, batch scoring, aggregates with denominators
  report.py     # Markdown report renderer (warnings, evidence, cost)
  llm_client.py # OpenAI-compatible client with usage, latency and retry stats
examples/
  qa_dataset.jsonl        # 5 items incl. a planted hallucination
  sample_report.md        # real generated report (heuristic)
  llm_judge_report.md     # real generated report (LLM judge, with evidence)
  llm_judge_trace.jsonl   # raw judge responses behind that report
tests/                    # offline pytest suite, no network
```

## Tests and CI

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q --cov=src --cov-report=term-missing
```

30 tests, 99 percent statement coverage. GitHub Actions runs the same command
on Python 3.10 and 3.11 with an 80 percent coverage gate.

## Roadmap

- [ ] RAGAS-style faithfulness / answer-relevance decomposition
- [ ] Pairwise A/B comparison mode for prompt iterations
- [ ] CI gate that fails the build when the hallucination rate regresses
- [ ] Retry a failed judge call once before dropping the item
- [ ] Per-language breakdown for mixed Arabic/English sets

## Notes

- Developed with AI pair-programming assistance; metric choices and the
  failure-mode taxonomy are my own.
- License: MIT (see `LICENSE`).
