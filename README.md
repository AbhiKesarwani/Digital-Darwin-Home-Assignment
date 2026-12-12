# Digital Darwin home assignment

Author: **Abhinav Kesarwani**. Submission for the Digital Darwin home assignment (deadline 12 December 2026). All companies
and data in it are fictional.

| Section | Task | Where |
| --- | --- | --- |
| A | Multi-agent customer-support system for Saathi Mart with three MCP servers | [section_a/](section_a/README.md) |
| B | LoRA fine-tune of a small model for Hinglish order-complaint extraction | [section_b/](section_b/README.md); adapter on [Hugging Face](https://huggingface.co/AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora) |
| C | Written system design: policy assistant with access control for Brahmaputra Logistics | Word document, submitted separately as `AbhinavKesarwani_section_c.docx` (a copy is in [section_c/](section_c/)) |

## Results

**Section A.** Historical internal regression benchmark: 20 hand-written cases, run once on 12 December 2026 with
`openai/gpt-4o-mini` through OpenRouter ([eval/results.json](section_a/eval/results.json)).

| Metric | Result |
| --- | --- |
| Answer accuracy | 20/20 |
| Correct abstention | 1/1 |
| Sub-agent accuracy | 20/20 |
| Tool-choice accuracy | 20/20 |
| Citation accuracy | 20/20 |
| Clarification accuracy (additional) | 2/2 |
| Model requests | 165 in total, mean 8.25, maximum 10; no case over the 10-request limit |

This benchmark predates the final code, its prompts were refined on the same cases, and abstention rests on one case. A full
run with the current code and current models has not been made. Other evidence: three MCP servers with nine tools over stdio,
a 1,206-row SQLite database and 37 help articles (12 in Hinglish), 444 offline tests passing before the final changes, and 221
affected tests passing after them (the suite now has 465 tests; the full suite was not rerun after the last change). Details
and caveats: [section_a/README.md](section_a/README.md#evaluation-results).

**Section B.** `Qwen/Qwen3-1.7B` with a LoRA adapter (rank 16, alpha 32, 17,432,576 trainable parameters), trained in fp16
on one Kaggle T4. Frozen synthetic test set of 240 records, strict scoring
([base](section_b/artifacts/kaggle/evidence_20261211T074615Z/persist/baseline/test/metrics.json),
[fine-tuned](section_b/artifacts/kaggle/evidence_20261211T074615Z/persist/finetuned/test/metrics.json)):

| Metric | Base | Fine-tuned |
| --- | --- | --- |
| Valid JSON | 100% | 100% |
| Schema-valid outputs | 99.58% | 100% |
| Field micro-F1 | 82.09% | 97.99% |
| Exact match | 33.33% | 91.67% |

Exact match rose 58.33 percentage points. The data is synthetic (1,600 train, 240 validation, 240 test; 40% Hinglish), so
accuracy on real complaints is unknown. [Loss curve](section_b/artifacts/analysis/phase07/loss_curve.png) ·
[error analysis](section_b/docs/PHASE07_ERROR_ANALYSIS.md) · [failure examples](section_b/README.md#failure-analysis-and-limitations).

**Section C.** A four-page design for an internal assistant answering HR, travel and safety policy questions over 50,000 policy
files, showing which policy version applied on a given date and only documents allowed for the user's grade and department,
within the stated speed, cost and India-residency limits. Its latency, capacity and cost figures are estimates with working,
not measurements.

## Quick evaluation

Python 3.11. Each section has its own virtual environment and `requirements.txt`; run commands from that section's folder.

| Command | Needs | Writes |
| --- | --- | --- |
| **Section A** (`cd section_a`, then `pip install -r requirements.txt`) | | |
| `python -m pytest tests/ -q` | nothing external | nothing |
| `python -m eval.evaluate --score-only eval/run --results out/rescore.json` | nothing external | `out/rescore.json` |
| `python -m app.run --input data/cases.jsonl --output out/` | LLM settings in `.env` | `out/` |
| `python -m eval.evaluate --run-dir out/benchmark --results out/benchmark/results.json` | LLM settings, up to 200 requests | `out/benchmark/` |
| `make eval` (the assignment's command) | LLM settings, up to 200 requests | **overwrites** `eval/run/` and `eval/results.json` |
| **Section B** (`cd section_b`, then `pip install -r requirements.txt -r requirements-dev.txt`) | | |
| `python -m pytest tests/test_scratch.py tests/test_predict.py -q` | nothing external | nothing |
| `python scripts/freeze_dataset.py --profile final --verify` | nothing external | nothing (checks dataset hashes) |
| `python scripts/verify_answers.py` | nothing external | nothing |
| `python scripts/phase07_analysis.py --evidence artifacts/kaggle/evidence_20261211T074615Z --out tmp/phase07_check` | nothing external | `tmp/phase07_check/` (recomputes the metrics from saved predictions) |
| `python predict.py --model-dir AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora --input examples/fresh_complaints.jsonl --output preds.jsonl` | about 4.1 GB model download; GPU recommended | `preds.jsonl` |

The full instructions are in [section_a/USER_MANUAL.md](section_a/USER_MANUAL.md) and
[section_b/README.md](section_b/README.md#quickstart). Retraining Section B needs a T4 GPU and is described in its README.

## Requirements and evidence

| Requirement | Evidence |
| --- | --- |
| A: orchestrator and three sub-agents | [agents/](section_a/agents/) ([graph.py](section_a/agents/graph.py), [roles.py](section_a/agents/roles.py), [worker.py](section_a/agents/worker.py)) |
| A: three MCP servers, nine tools | [mcp_servers/](section_a/mcp_servers/), [core/mcp_client.py](section_a/core/mcp_client.py) |
| A: database and help articles | [data/saathi_mart.db](section_a/data/saathi_mart.db), [data/docs/](section_a/data/docs/) |
| A: refund rules | [services/policy.py](section_a/services/policy.py), [mcp_servers/refund_policy.py](section_a/mcp_servers/refund_policy.py) |
| A: `python -m app.run --input ... --output ...` | [app/run.py](section_a/app/run.py) |
| A: 20 cases with expected answers | [data/cases.jsonl](section_a/data/cases.jsonl), [data/expected.jsonl](section_a/data/expected.jsonl) |
| A: `make eval` and five metrics | [eval/evaluate.py](section_a/eval/evaluate.py), [eval/metrics.py](section_a/eval/metrics.py), [eval/results.json](section_a/eval/results.json), [traces](section_a/eval/run/traces/) |
| A: retry, abstention, 10-request limit | [tests/test_runtime.py](section_a/tests/test_runtime.py), [tests/test_llm_limits.py](section_a/tests/test_llm_limits.py), [tests/test_mcp_integration.py](section_a/tests/test_mcp_integration.py) |
| B: train, validation and test data | [train](section_b/data/train.jsonl), [validation](section_b/data/validation.jsonl), [test](section_b/data/test.jsonl), [manual review](section_b/docs/HUMAN_AUDIT_REPORT.md) |
| B: LoRA training | [src/training.py](section_b/src/training.py), [scripts/train.py](section_b/scripts/train.py), [Kaggle notebook](section_b/notebooks/kaggle_gpu_execution.ipynb) |
| B: base and fine-tuned evaluation | [scripts/evaluate.py](section_b/scripts/evaluate.py), [evaluation/metrics.py](section_b/evaluation/metrics.py), saved metrics linked above |
| B: loss curve | [loss_curve.png](section_b/artifacts/analysis/phase07/loss_curve.png) |
| B: prediction CLI | [predict.py](section_b/predict.py) |
| B: attention from scratch | [scratch.py](section_b/scratch.py), [tests/test_scratch.py](section_b/tests/test_scratch.py) |
| B: written answers | [answers.md](section_b/answers.md) |
| B: failure analysis | [README section](section_b/README.md#failure-analysis-and-limitations), [all 20 errors](section_b/docs/PHASE07_ERROR_ANALYSIS.md) |
| B: published model | [Hugging Face adapter](https://huggingface.co/AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora) (no weights in this repository) |

## Repository layout

```
section_a/   multi-agent system, MCP servers, data, evaluation, tests
section_b/   dataset, training and evaluation code, saved evidence, predict.py, scratch.py, answers.md
section_c/   copy of the Section C Word document
```

`section_b/docs/` also keeps the development record (`PROGRESS.md`, `IMPLEMENTATION_PLAN.md`, decisions and risk register).
It is the only description of some saved evidence folders, such as the GPU verification runs in `artifacts/phase01/`.

## Limitations to keep in mind

- Section A's benchmark is historical and internal; the current models have only had single-case live checks.
- Section A trusts the model for the request type and for mapping a complaint to an order item; both can produce a valid but
  wrong answer, as described in its README.
- Section B's data is synthetic from one generator, with one training run and one seed.
- Section C's estimates are calculated, not measured.
