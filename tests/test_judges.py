import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.judges import LLMJudge, HeuristicJudge, _weighted_score
from src.scorers import TfidfSimilarity

ITEM = {
    "question": "Who owned deployment?",
    "context": "Moustafa owned the deployment of the Python backend on PythonAnywhere.",
    "reference": "Moustafa owned the deployment.",
    "prediction": "Moustafa owned the deployment.",
}


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.model = "fake-judge-1"
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _judge():
    return HeuristicJudge(TfidfSimilarity().fit(["a", "b", "c"]))


def test_heuristic_judge_scores_a_good_answer():
    grade = _judge().grade(ITEM)
    assert grade["verdict"] == "pass"
    assert grade["groundedness"] == 1.0
    assert grade["hallucination_flag"] is False
    assert 0.9 <= grade["score"] <= 1.0


def test_heuristic_judge_without_context_is_not_scored_as_grounded():
    item = {**ITEM, "context": ""}
    grade = _judge().grade(item)
    assert grade["groundedness"] is None
    assert grade["groundedness_skipped"] is True
    assert grade["hallucination_flag"] is None  # unknown, not "no"
    assert grade["verdict"] == "pass"  # renormalised over correctness and similarity
    assert grade["score"] > 0.8


def test_heuristic_judge_without_reference_drops_similarity():
    grade = _judge().grade({**ITEM, "reference": ""})
    assert grade["semantic_similarity"] is None
    assert grade["correctness"] == 0.0


def test_weighted_score_renormalises_and_handles_nothing_measured():
    assert _weighted_score({"correctness": 1.0, "groundedness": None}) == 1.0
    assert _weighted_score({"correctness": None, "groundedness": None,
                            "semantic_similarity": None}) == 0.0
    assert _weighted_score({"correctness": 0.0, "groundedness": 1.0}) == 0.4


def test_llm_judge_keeps_reason_raw_model_and_prompt_hash():
    reply = '{"correctness": 0.9, "groundedness": 1.0, "hallucination": false, "reason": "matches the source"}'
    llm = FakeLLM(reply)
    grade = LLMJudge(llm).grade(ITEM)
    assert grade["verdict"] == "pass"
    assert grade["score"] == 0.95
    assert grade["judge_reason"] == "matches the source"
    assert grade["judge_raw"] == reply
    assert grade["judge_model"] == "fake-judge-1"
    assert len(grade["judge_prompt_sha256"]) == 16
    assert grade["judge_latency_ms"] >= 0
    assert llm.calls == 1


def test_llm_judge_tolerates_text_around_the_json():
    llm = FakeLLM('Sure. {"correctness": 0.2, "groundedness": 0.1, "hallucination": true, "reason": "invented"} done')
    grade = LLMJudge(llm).grade(ITEM)
    assert grade["verdict"] == "fail"
    assert grade["hallucination_flag"] is True


def test_llm_judge_reports_unparseable_output_as_error():
    grade = LLMJudge(FakeLLM("no json here")).grade(ITEM)
    assert grade["verdict"] == "judge_error"
    assert "did not return JSON" in grade["judge_reason"]
    assert grade["judge_raw"] == "no json here"


def test_llm_judge_reports_exceptions_as_errors():
    grade = LLMJudge(FakeLLM(TimeoutError("slow judge"))).grade(ITEM)
    assert grade["verdict"] == "judge_error"
    assert "slow judge" in grade["judge_reason"]


def test_llm_judge_without_context_does_not_measure_groundedness():
    reply = '{"correctness": 0.8, "groundedness": 1.0, "hallucination": false, "reason": "ok"}'
    grade = LLMJudge(FakeLLM(reply)).grade({**ITEM, "context": ""})
    assert grade["groundedness"] is None
    assert grade["hallucination_flag"] is None
    assert grade["score"] == 0.8
