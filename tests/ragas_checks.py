"""
Layer 3 - RAG evaluation with Ragas (open source).
Scores the whole dataset at once and checks the average of each metric.

    python tests/ragas_checks.py

Parameters covered:
  faithfulness                  - answer grounded in retrieved context (anti-hallucination)
  answer_relevancy              - answer on-topic for the question (uses embeddings)
  llm_context_precision_with_reference - retrieved chunks are relevant (retriever precision)
  context_recall                - retrieved chunks contain everything the reference needs
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root, so `utils`/`src` import

from utils.helpers import ROOT, eval_responses, run_checks  # noqa: E402

from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)

from src import config

REPORT = ROOT / "reports" / "ragas_results.csv"


def ragas_rag_metrics():
    """Average of each Ragas metric over the dataset must reach METRIC_THRESHOLD."""
    dataset = EvaluationDataset.from_list([
        {
            "user_input": case["question"],
            "response": resp.answer,
            "retrieved_contexts": resp.contexts,
            "reference": case["expected_answer"],
        }
        for case, resp in eval_responses()
    ])

    judge = LangchainLLMWrapper(ChatOllama(model=config.JUDGE_MODEL, base_url=config.OLLAMA_BASE_URL, temperature=0))
    embeddings = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL))

    result = evaluate(
        dataset=dataset,
        metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=judge,
        embeddings=embeddings,
        # local models are slow: 1 worker + long timeout avoids timeouts (NaN scores)
        run_config=RunConfig(timeout=300, max_workers=1),
        show_progress=False,
    )

    df = result.to_pandas()
    REPORT.parent.mkdir(exist_ok=True)
    df.to_csv(REPORT, index=False)

    metric_cols = [c for c in df.columns if c not in ("user_input", "response", "retrieved_contexts", "reference")]
    averages = df[metric_cols].mean(numeric_only=True)
    print("    Averages (full per-question scores in reports/ragas_results.csv):")
    for name, value in averages.items():
        print(f"      {'ok  ' if value >= config.METRIC_THRESHOLD else 'LOW '} {name:<40} {value:.3f}")

    assert df[metric_cols].notna().all().all(), f"Some metrics returned NaN (judge timeout / bad JSON). See {REPORT}"
    low = {m: round(v, 3) for m, v in averages.items() if v < config.METRIC_THRESHOLD}
    assert not low, f"Metrics below {config.METRIC_THRESHOLD}: {low}"


CHECKS = [ragas_rag_metrics]

if __name__ == "__main__":
    sys.exit(run_checks("Layer 3: Ragas (RAG metrics)", CHECKS))
