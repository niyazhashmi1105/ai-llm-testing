"""
Run all three layers in order:  python utils/run_all.py
Each layer can also be run on its own, e.g.  python tests/basic_checks.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root

from tests import basic_checks, deepeval_checks, ragas_checks  # noqa: E402
from utils.helpers import run_checks  # noqa: E402

codes = [
    run_checks("Layer 1: basic checks", basic_checks.CHECKS),
    run_checks("Layer 2: DeepEval (LLM-as-a-judge)", deepeval_checks.CHECKS),
    run_checks("Layer 3: Ragas (RAG metrics)", ragas_checks.CHECKS),
]
sys.exit(max(codes))
