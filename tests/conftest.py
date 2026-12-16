"""Shared fixtures. Skips everything cleanly if Ollama is not running."""
import json
import urllib.request

import pytest

from src import config
from src.llm_app import ask, load_golden_dataset


def _ollama_models() -> set[str]:
    try:
        with urllib.request.urlopen(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=3) as r:
            return {m["name"] for m in json.load(r)["models"]}
    except Exception:
        return set()


def _has(models: set[str], name: str) -> bool:
    return name in models or f"{name}:latest" in models


@pytest.fixture(scope="session", autouse=True)
def require_ollama():
    models = _ollama_models()
    if not models:
        pytest.skip(f"Ollama not reachable at {config.OLLAMA_BASE_URL}. Run: ollama serve")
    missing = [m for m in (config.APP_MODEL, config.JUDGE_MODEL, config.EMBED_MODEL) if not _has(models, m)]
    if missing:
        pytest.skip(f"Missing Ollama models: {missing}. Run: ollama pull <model>")


@pytest.fixture(scope="session")
def golden_dataset() -> list[dict]:
    return load_golden_dataset()


@pytest.fixture(scope="session")
def app_responses(golden_dataset):
    """Run the app once per golden question and reuse the answers in all tests."""
    return [(case, ask(case["question"])) for case in golden_dataset]


@pytest.fixture(scope="session")
def eval_responses(app_responses):
    """Subset for the slow judge layers. Set EVAL_LIMIT=0 in .env to use all cases."""
    return app_responses[: config.EVAL_LIMIT] if config.EVAL_LIMIT else app_responses
