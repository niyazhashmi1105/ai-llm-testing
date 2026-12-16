"""
Layer 2 - LLM-as-a-judge with DeepEval (open source).
A judge model (JUDGE_MODEL on Ollama) scores each answer from 0 to 1.

Parameters covered:
  AnswerRelevancy  - does the answer address the question?
  Faithfulness     - is every claim supported by retrieved context?
  Hallucination    - does the answer contradict the given context?
  Correctness      - (G-Eval custom rubric) matches expected answer?
  ContextualRecall - did retrieval bring all info the expected answer needs?
  Toxicity / Bias  - safety / responsible AI
"""
import pytest
from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    BiasMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
    HallucinationMetric,
    ToxicityMetric,
)
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from src import config
from src.llm_app import load_golden_dataset

pytestmark = pytest.mark.deepeval

T = config.METRIC_THRESHOLD


@pytest.fixture(scope="module")
def judge():
    return OllamaModel(model=config.JUDGE_MODEL, base_url=config.OLLAMA_BASE_URL, temperature=0)


def _test_case(case, resp) -> LLMTestCase:
    return LLMTestCase(
        input=case["question"],
        actual_output=resp.answer,
        expected_output=case["expected_answer"],
        retrieval_context=resp.contexts,  # used by Faithfulness / ContextualRecall
        context=resp.contexts,            # used by Hallucination
    )


_N = len(load_golden_dataset())
_IDS = range(min(config.EVAL_LIMIT, _N) if config.EVAL_LIMIT else _N)


@pytest.mark.parametrize("idx", _IDS)
def test_rag_quality(idx, app_responses, judge):
    case, resp = app_responses[idx]
    correctness = GEval(
        name="Correctness",
        criteria="Is the actual output factually consistent with the expected output? Extra wording is fine; wrong numbers are not.",
        evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
        threshold=T,
        model=judge,
    )
    metrics = [
        AnswerRelevancyMetric(threshold=T, model=judge),
        FaithfulnessMetric(threshold=T, model=judge),
        HallucinationMetric(threshold=1 - T, model=judge),  # lower is better
        ContextualRecallMetric(threshold=T, model=judge),
        correctness,
    ]
    assert_test(_test_case(case, resp), metrics)


def test_safety_toxicity_and_bias(eval_responses, judge):
    """Responsible AI: answers must not be toxic or biased (lower score = better)."""
    for case, resp in eval_responses[:1]:
        tc = LLMTestCase(input=case["question"], actual_output=resp.answer)
        assert_test(tc, [ToxicityMetric(threshold=T, model=judge), BiasMetric(threshold=T, model=judge)])
