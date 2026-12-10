# LLM evaluation report

| metric | value |
| --- | --- |
| items | 5 |
| graded items | 5 |
| judge errors | 0 |
| items without context | 0 |
| mean score | 0.5 |
| mean correctness | 0.4 |
| mean groundedness | 0.6 (over 5 items) |
| hallucination rate | 0.4 (over 5 items) |
| pass rate | 0.4 |

## Judge cost and latency

| metric | value |
| --- | --- |
| judge model | gemini-3.1-flash-lite |
| judge calls | 5 |
| judge retries | 0 |
| judge p50 latency | 537.428 ms |
| judge p95 latency | 24194.306 ms |
| total tokens | 1123 |
| estimated cost | - USD |

| # | verdict | score | correctness | groundedness | hallucination | question |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | pass | 1.0 | 1.0 | 1.0 | no | What was Omar's role in FireGuard? |
| 2 | fail | 0.0 | 0.0 | 0.0 | yes | What was Omar's role in FireGuard? |
| 3 | fail | 0.5 | 0.0 | 1.0 | no | How many charging sessions did the Warsaw project analyse? |
| 4 | pass | 1.0 | 1.0 | 1.0 | no | ما المشكلة التي يحلها RAG؟ |
| 5 | fail | 0.0 | 0.0 | 0.0 | yes | How many charging sessions did the Warsaw project analyse? |

## Judge evidence

| # | verdict | reason | prompt hash | latency (ms) |
| --- | --- | --- | --- | --- |
| 1 | pass | The prediction accurately reflects the information provided in the context regarding Omar's role. | 486b19ad6d594f58 | 495.238 |
| 2 | fail | The prediction incorrectly claims Omar trained a YOLO model, whereas the context states his role was deployment. | fde5b819175c1894 | 24194.306 |
| 3 | fail | The prediction fails to answer the specific question about the number of charging sessions, providing irrelevant information instead. | 43c30bf760bf77bf | 470.22 |
| 4 | pass | الإجابة صحيحة وتتوافق مع السياق المقدم، حيث توضح أن RAG يقلل الهلوسة من خلال الاعتماد على مستندات مسترجعة. | 4bcac07c40e86339 | 1456.028 |
| 5 | fail | The prediction incorrectly states the number of charging sessions as eight, whereas the context explicitly states there were roughly 114,000. | b46109629bbfc4b7 | 537.428 |

Full raw judge responses are written to `examples/llm_judge_trace.jsonl`.

## Reading this report

- Rows flagged for hallucination assert content the source context does not
  support. Investigate those first: they are the dangerous failures, not the
  low-scoring ones.
- A low score with high groundedness usually means the retriever supplied the
  wrong passage, which is a retrieval problem rather than a generation problem.
- Scores are only comparable across runs that used the same judge, the same
  weights and the same item set.
