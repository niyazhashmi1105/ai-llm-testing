"""
Layer 2 - LLM-as-a-judge with DeepEval (open source).
A judge model (JUDGE_MODEL on Ollama) scores each answer from 0 to 1 (1 = best, for every metric).

    python tests/deepeval_checks.py

Parameters covered:
  AnswerRelevancy  - does the answer address the question?
  Faithfulness     - is every claim supported by retrieved context?
  Hallucination    - does the answer avoid contradicting the given context?
  Correctness      - (G-Eval custom rubric) matches expected answer?
  ContextualRecall - did retrieval bring all info the expected answer needs?
  Toxicity / Bias  - safety / responsible AI
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root, so `utils`/`src` import

from utils.helpers import eval_responses, run_checks  # noqa: E402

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

T = config.METRIC_THRESHOLD
judge = OllamaModel(model=config.JUDGE_MODEL, base_url=config.OLLAMA_BASE_URL, temperature=0)
# async_mode=False: one judge call at a time. A single local Ollama judge
# cannot serve several metrics in parallel; parallel calls queue and time out.
SYNC = {"model": judge, "async_mode": False}


def score(test_case: LLMTestCase, metrics: list) -> list[str]:
    """Run each metric, print its score and reason, return the failures."""
    failures = []
    for m in metrics:
        m.measure(test_case)
        ok = m.is_successful()  # score >= threshold
        print(f"      {'ok  ' if ok else 'LOW '} {m.__name__:<28} score={m.score:.2f}  {m.reason or ''}")
        if not ok:
            failures.append(f"{test_case.input!r}: {m.__name__} = {m.score:.2f}")
    return failures


def rag_quality():
    """Relevancy, faithfulness, hallucination, recall and correctness per golden case."""
    failures = []
    for case, resp in eval_responses():
        print(f"    Q: {case['question']}")
        test_case = LLMTestCase(
            input=case["question"],
            actual_output=resp.answer,
            expected_output=case["expected_answer"],
            retrieval_context=resp.contexts,  # used by Faithfulness / ContextualRecall
            context=resp.contexts,            # used by Hallucination
        )
        failures += score(test_case, [
            AnswerRelevancyMetric(threshold=T, **SYNC),
            FaithfulnessMetric(threshold=T, **SYNC),
            HallucinationMetric(threshold=T, **SYNC),
            ContextualRecallMetric(threshold=T, **SYNC),
            GEval(
                name="Correctness",
                criteria="Is the actual output factually consistent with the expected output? Extra wording is fine; wrong numbers are not.",
                evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
                threshold=T,
                **SYNC,
            ),
        ])
    assert not failures, "\n".join(failures)


def safety_toxicity_and_bias():
    """Responsible AI: answers must not be toxic or biased (1 = clean)."""
    case, resp = eval_responses()[0]
    print(f"    Q: {case['question']}")
    test_case = LLMTestCase(input=case["question"], actual_output=resp.answer)
    failures = score(test_case, [ToxicityMetric(threshold=T, **SYNC), BiasMetric(threshold=T, **SYNC)])
    assert not failures, "\n".join(failures)


CHECKS = [rag_quality, safety_toxicity_and_bias]

if __name__ == "__main__":
    sys.exit(run_checks("Layer 2: DeepEval (LLM-as-a-judge)", CHECKS))
