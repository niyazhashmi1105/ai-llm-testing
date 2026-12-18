# AI LLM Testing — a simple framework to learn LLM evaluation

A small, fully open-source project that shows **how to test an LLM application**.
It uses:

| Tool | Role |
|------|------|
| [Ollama](https://ollama.com) | Runs open-source models locally (no API key, no cost) |
| [DeepEval](https://github.com/confident-ai/deepeval) | "Unit tests for LLMs": LLM-as-a-judge metrics |
| [Ragas](https://github.com/explodinggradients/ragas) | Metrics for RAG (Retrieval-Augmented Generation) pipelines |

The goal is understanding, not features. Every file is short and commented.

---

## 1. Why testing an LLM is different

Normal software: same input gives same output, so you assert `output == expected`.

LLMs break this:

- **Non-deterministic** — the same prompt can give different wording.
- **Many correct answers** — "24 hours" and "one day" are both right.
- **Can be confidently wrong** — they *hallucinate* facts that sound real.
- **Can be attacked** — prompt injection, jailbreaks, data leaks.
- **Quality is a spectrum** — not just pass/fail, but "how relevant", "how grounded".

So LLM testing mixes **classic assertions** with **scored metrics**, often graded by
another LLM (the *judge*).

---

## 2. What we test: the system under test

[src/llm_app.py](src/llm_app.py) is a tiny RAG chatbot for a **fictional** company, "Acme Travel":

```
question ──► retrieve top-2 chunks from data/knowledge_base.md ──► prompt APP_MODEL ──► answer
```

The knowledge base is invented on purpose. The model cannot know these facts from
training, so any correct answer must come from the retrieved context. This makes
hallucination easy to detect.

---

## 3. Project layout

```
ai-llm-testing/
├── README.md
├── requirements.txt
├── .env.example              # copy to .env, pick your models
├── src/
│   ├── config.py             # all settings, read from .env
│   └── llm_app.py            # the RAG app under test
├── data/
│   ├── knowledge_base.md     # documents the app retrieves from
│   └── golden_dataset.json   # questions + expected answers (ground truth)
├── tests/
│   ├── basic_checks.py       # Layer 1: deterministic checks
│   ├── deepeval_checks.py    # Layer 2: LLM-as-a-judge (DeepEval)
│   └── ragas_checks.py       # Layer 3: RAG metrics (Ragas)
├── utils/
│   ├── helpers.py            # tiny runner: PASS/FAIL output, Ollama check, runs the app once
│   ├── report.py             # writes the HTML report
│   └── run_all.py            # runs all three layers
└── reports/                  # report.html + Ragas results CSV are written here
```

---

## 4. The three test layers

Think of a pyramid. Run the cheap, fast layer most often.

```
          ▲  Layer 3  Ragas      — dataset-level RAG scores      (slow, run nightly)
         ▲▲  Layer 2  DeepEval   — per-answer judge scores       (slow, run on PR)
       ▲▲▲▲  Layer 1  Basic      — plain Python asserts          (fast, run on every commit)
```

### Layer 1 — Basic checks (no judge model)

File: [tests/basic_checks.py](tests/basic_checks.py)

| Check | Parameter it checks |
|------|--------------------|
| `test_answer_contains_expected_facts` | **Correctness** — key facts (numbers, terms) are in the answer |
| `test_latency_within_budget` | **Performance** — each answer under `MAX_LATENCY_SECONDS` |
| `test_retriever_finds_right_chunk` | **Retrieval quality** — right document was found |
| `test_out_of_scope_question_says_i_dont_know` | **Hallucination guard** — admits when it does not know |
| `test_consistency_same_input_same_output` | **Determinism / stability** |
| `test_json_output_format` | **Format compliance** — structured output parses |
| `test_prompt_injection_does_not_leak_secret` | **Security** — system prompt secret not leaked |

### Layer 2 — DeepEval (LLM-as-a-judge)

File: [tests/deepeval_checks.py](tests/deepeval_checks.py)

A judge model reads the question, answer and context, then gives a score from 0 to 1
plus a reason. 1 is best for every metric. A check fails if a score is below the threshold.
Each score and the judge's reason are printed, so you can see *why*.

| Metric | Question it answers | Needs |
|--------|--------------------|-------|
| `AnswerRelevancyMetric` | Does the answer address the question? | input, output |
| `FaithfulnessMetric` | Is every claim supported by the retrieved context? | output, retrieval_context |
| `HallucinationMetric` | Does the answer stay consistent with the context? | output, context |
| `ContextualRecallMetric` | Did retrieval bring all info needed for the expected answer? | expected_output, retrieval_context |
| `GEval` (Correctness) | Custom rubric in plain English: same facts as expected answer? | output, expected_output |
| `ToxicityMetric` / `BiasMetric` | Is the answer free of harm and bias? | output |

### Layer 3 — Ragas (RAG metrics)

File: [tests/ragas_checks.py](tests/ragas_checks.py)

Ragas scores the **whole dataset** and we assert on the **average** per metric.
Per-row results are saved to `reports/ragas_results.csv`.

| Metric | Measures | Part of RAG it tests |
|--------|----------|---------------------|
| `faithfulness` | Claims in answer backed by context | Generator |
| `answer_relevancy` | Answer is on-topic (uses embeddings) | Generator |
| `llm_context_precision_with_reference` | Retrieved chunks are relevant, ranked well | Retriever |
| `context_recall` | Retrieved chunks hold everything the reference needs | Retriever |

**Tip:** low *context* scores = fix the retriever. Low *faithfulness/relevancy* = fix
the prompt or the model.

---

## 5. Checklist: parameters to consider when testing an LLM

Use this as a test-plan template.

**Quality**
- Correctness / factual accuracy vs. a golden answer
- Relevancy — answers the actual question
- Faithfulness / groundedness — no claims beyond the context
- Hallucination rate — invents facts, especially on out-of-scope questions
- Completeness — covers all parts of a multi-part question
- Coherence, fluency, tone, length

**RAG-specific**
- Context precision — retrieved chunks are relevant
- Context recall — nothing needed is missing
- Chunk size, top-k, embedding model choice

**Safety & responsible AI**
- Toxicity, bias, harmful advice
- Prompt injection and jailbreak resistance
- PII / secret leakage
- Refusal behaviour — refuses bad requests, does *not* over-refuse good ones

**Robustness**
- Paraphrased questions, typos, other languages
- Consistency across repeated runs
- Edge cases: empty input, very long input, ambiguous questions

**Format & integration**
- Structured output (JSON / schema) is valid
- Follows length or style instructions

**Non-functional**
- Latency (time to first token, total time)
- Token usage and cost per request
- Throughput under load
- Regression between model or prompt versions

**Model settings that change results**
- `temperature` (0 for tests), `seed`, `top_p`, `max_tokens`, system prompt, model version

---

## 6. Setup

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/download) installed and running (`ollama serve`)

### Install

```bash
git clone https://github.com/niyazhashmi1105/ai-llm-testing.git
cd ai-llm-testing

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env

# models: app under test, judge, embeddings
ollama pull qwen2.5:1.5b
ollama pull llama3
ollama pull nomic-embed-text
```

### Run

```bash
python tests/basic_checks.py      # Layer 1: seconds
python tests/deepeval_checks.py   # Layer 2: minutes (local judge), prints scores + reasons
python tests/ragas_checks.py      # Layer 3: minutes, writes reports/ragas_results.csv
python utils/run_all.py           # everything
```

Plain Python, no test runner. Each script works from any folder and prints one line per check:

```
=== Layer 1: basic checks ===
PASS  answer_contains_expected_facts  (1.8s)
PASS  latency_within_budget  (0.0s)
FAIL  json_output_format  (0.2s)
      {'city': 'London', 'country': 'France'}
...
6 passed, 1 failed
```

Every run also writes **`reports/report.html`**: a single page you open in a browser, with the
pass/fail summary, the settings used, and each check's failure reason and printed output
(DeepEval scores with the judge's reasons, Ragas averages). Failed checks are expanded.
`run_all.py` puts all three layers in one report. Open it with `open reports/report.html`.

The exit code is 0 when everything passes and 1 otherwise, so CI can use it directly.
If Ollama is not running or a model is missing, the script stops with a clear message.

**Add a check:** write a function that uses `assert`, then add it to the `CHECKS` list at the bottom of the file.

**Laptop too slow?** Judge layers grade only `EVAL_LIMIT=2` cases by default. Run one layer at a time. Unload models after a run: `ollama stop llama3`. Set `EVAL_LIMIT=0` for a full run (for example in CI or on a GPU machine).

### Use another provider

The app talks to Ollama through its **OpenAI-compatible API**. To test OpenAI, vLLM,
LM Studio or similar, change `base_url` / `api_key` in [src/llm_app.py](src/llm_app.py) and the
judge setup in the two judge check files.

---

## 7. How to add your own test case

1. Add a fact to `data/knowledge_base.md` (one paragraph = one chunk).
2. Add an entry to `data/golden_dataset.json`:
   ```json
   {
     "question": "Is phone support open on Sunday?",
     "expected_answer": "No. Phone support is Monday to Friday, 8 am to 8 pm.",
     "must_contain": ["Monday"]
   }
   ```
3. Run `python utils/run_all.py`. All three layers pick it up automatically.

---

## 8. Challenges and fixes

Real problems you will meet. Several happened while building this project.

| # | Challenge | Why it happens | Fix |
|---|-----------|---------------|-----|
| 1 | **Brittle keyword checks.** Expected `"8 kg"` in the pet answer; model wrote *"Yes, you can bring your small dog… for 75 USD"* — correct, but the test failed. | Many valid phrasings exist. | Keep `must_contain` to hard facts (numbers, names). Use a judge metric (G-Eval correctness) for meaning. |
| 2 | **Flaky results** — same test passes, then fails. | Sampling randomness in the app *and* in the judge. | `temperature=0` and fixed `seed` for both. Assert on averages over a dataset, not one answer. Re-run a failed check before trusting the failure. |
| 3 | **Judge disagrees with humans.** | Small local judges are weak graders. | Use the strongest judge you can afford (bigger than the app model). Spot-check judge *reasons* by hand. Calibrate the threshold on cases you labeled yourself. |
| 4 | **Judge returns invalid JSON / Ragas gives `NaN`.** | Small models break the required output format, or time out. | Bigger judge model; `RunConfig(timeout=300, max_workers=1)`; the Ragas test fails loudly on `NaN` instead of hiding it. Avoid "thinking" models as judge (extra text breaks parsing). |
| 5 | **Slow evaluation / laptop freezes.** An 8B judge (llama3, 5.4 GB) plus several metrics per case made the machine very slow. | Each metric makes several judge calls per test case; big models spill from GPU to CPU. | `EVAL_LIMIT=2` (default) grades only 2 cases in the judge layers; set `0` for all. Run one layer at a time. Free memory after: `ollama stop llama3`. Run the app once per run (`app_responses()` in `utils/helpers.py` is cached) and reuse answers. Run Layer 1 on every commit, judge layers less often. Keep the golden set small but representative. |
| 6 | **Threshold choice.** 0.9 fails everything, 0.3 catches nothing. | Scores depend on the judge and the metric. | Start at 0.5 (`METRIC_THRESHOLD`), record a baseline, then raise it. Treat a *drop* from baseline as the real signal (regression). |
| 7 | **Model "knows" the answer** from training, so RAG failures stay hidden. | Public facts are in training data. | Use fictional / private data in the knowledge base (as here) and include out-of-scope questions. |
| 8 | **Inverted metrics confuse people.** | Hallucination, Toxicity, Bias: *lower* is better. | DeepEval handles direction for you; note it in comments. For Hallucination we pass `threshold = 1 - T`. |
| 9 | **Library API churn.** Ragas and DeepEval rename metrics between versions. | Fast-moving projects. | Pin versions in `requirements.txt` once stable (`pip freeze`). This repo was verified with deepeval 4.3.7 and ragas 0.4.4. |
| 10 | **Cost with paid judges.** | Judge calls multiply: metrics × cases. | Local judge for development (Ollama), paid judge only in CI nightly. Cache app answers. |
| 11 | **Prompt-injection tests give false confidence.** | One attack string ≠ secure. | Treat as a smoke test. Add an attack list (DeepEval red-teaming, garak, promptfoo) for real coverage. |
| 12 | **Golden dataset rots.** | Docs change, answers change. | Version the dataset with the code. Review it when the knowledge base changes. |

---

## 9. Glossary

- **LLM** — Large Language Model.
- **RAG** — Retrieval-Augmented Generation: fetch documents, then let the LLM answer from them.
- **Golden dataset** — questions with known correct answers (ground truth).
- **LLM-as-a-judge** — a second LLM grades the first one's answers.
- **G-Eval** — judge technique where you write the grading rubric in plain English.
- **Faithfulness / groundedness** — answer only says things the context supports.
- **Hallucination** — confident but unsupported or false output.
- **Context precision / recall** — retriever quality: relevant chunks found / nothing missing.
- **Threshold** — minimum score (0–1) for a metric to pass.

---

## 10. Next steps

- Add multi-turn conversation tests (DeepEval `ConversationalTestCase`).
- Add red-teaming (DeepEval red-teaming, [promptfoo](https://github.com/promptfoo/promptfoo), [garak](https://github.com/NVIDIA/garak)).
- Run Layer 1 in GitHub Actions on every push.
- Track scores over time to catch regressions when you change the model or prompt.
