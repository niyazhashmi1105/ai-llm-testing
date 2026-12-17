"""All settings in one place. Values come from .env (see .env.example)."""
import os

from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
APP_MODEL = os.getenv("APP_MODEL", "qwen2.5:1.5b")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "llama3")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
METRIC_THRESHOLD = float(os.getenv("METRIC_THRESHOLD", "0.5"))
MAX_LATENCY_SECONDS = float(os.getenv("MAX_LATENCY_SECONDS", "30"))

# How many golden cases the slow judge layers (DeepEval, Ragas) use. 0 = all.
EVAL_LIMIT = int(os.getenv("EVAL_LIMIT", "2"))

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
# Local judges are slow: give each judge call up to 10 min instead of DeepEval's ~90 s default.
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "600")
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "3600")
