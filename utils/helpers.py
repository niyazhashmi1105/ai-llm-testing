"""
Tiny test runner shared by all check scripts. No pytest needed.

A "check" is a plain function that uses `assert`. run_checks() calls each one,
prints PASS / FAIL with the reason, and returns an exit code (0 = all passed).
"""
import contextlib
import io
import json
import sys
import time
import traceback
import urllib.request
import warnings
from functools import cache
from pathlib import Path

# Hide library deprecation noise (pytest.ini used to do this).
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Make `from src import ...` work no matter which folder you run the script from.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.llm_app import ask, load_golden_dataset  # noqa: E402

from utils.report import write_html_report  # noqa: E402

GREEN, RED, YELLOW, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[0m"


# ---------- Shared data (computed once, reused by every check) ----------
@cache
def app_responses() -> list:
    """Run the app once per golden question: [(case, AppResponse), ...]."""
    return [(case, ask(case["question"])) for case in load_golden_dataset()]


def eval_responses() -> list:
    """Smaller subset for the slow judge layers. EVAL_LIMIT=0 in .env = all cases."""
    return app_responses()[: config.EVAL_LIMIT] if config.EVAL_LIMIT else app_responses()


# ---------- Ollama pre-flight ----------
def require_ollama() -> None:
    """Stop early with a clear message if Ollama or a model is missing."""
    try:
        with urllib.request.urlopen(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=3) as r:
            models = {m["name"] for m in json.load(r)["models"]}
    except Exception:
        sys.exit(f"Ollama not reachable at {config.OLLAMA_BASE_URL}. Run: ollama serve")
    needed = (config.APP_MODEL, config.JUDGE_MODEL, config.EMBED_MODEL)
    missing = [m for m in needed if m not in models and f"{m}:latest" not in models]
    if missing:
        sys.exit(f"Missing Ollama models: {missing}. Run: ollama pull <model>")


# ---------- Runner ----------
REPORT_HTML = ROOT / "reports" / "report.html"
RESULTS: list[dict] = []  # every check run in this process; feeds the HTML report


class _Tee(io.StringIO):
    """Show printed output in the terminal and also keep a copy for the report."""

    def write(self, text):
        sys.__stdout__.write(text)
        return super().write(text)


def run_checks(title: str, checks: list) -> int:
    require_ollama()
    print(f"\n=== {title} ===")
    passed = 0
    for check in checks:
        start = time.perf_counter()
        captured = _Tee()
        try:
            with contextlib.redirect_stdout(captured):
                check()
            status, detail = "PASS", ""
            passed += 1
        except AssertionError as e:
            status, detail = "FAIL", str(e)
        except Exception:
            status, detail = "ERROR", traceback.format_exc()
        seconds = time.perf_counter() - start
        colour = {"PASS": GREEN, "FAIL": RED, "ERROR": YELLOW}[status]
        print(f"{colour}{status}{RESET}  {check.__name__}  ({seconds:.1f}s)")
        if detail:
            print("      " + detail.strip().replace("\n", "\n      "))
        RESULTS.append({
            "layer": title, "name": check.__name__, "doc": (check.__doc__ or "").strip().split("\n")[0],
            "status": status, "seconds": seconds, "detail": detail, "output": captured.getvalue(),
        })

    failed = len(checks) - passed
    colour = GREEN if failed == 0 else RED
    print(f"{colour}{passed} passed, {failed} failed{RESET}")
    # Rewritten after every layer, so it always holds everything run so far.
    print(f"HTML report: {write_html_report(RESULTS, REPORT_HTML)}")
    return 0 if failed == 0 else 1
