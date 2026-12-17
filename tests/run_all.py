"""
Run all three layers in order:  python tests/run_all.py
Each layer can also be run on its own, e.g.  python tests/basic_checks.py
"""
import sys

import basic_checks
import deepeval_checks
import ragas_checks
from helpers import run_checks

codes = [
    run_checks("Layer 1: basic checks", basic_checks.CHECKS),
    run_checks("Layer 2: DeepEval (LLM-as-a-judge)", deepeval_checks.CHECKS),
    run_checks("Layer 3: Ragas (RAG metrics)", ragas_checks.CHECKS),
]
sys.exit(max(codes))
