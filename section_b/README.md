# Section B — Hinglish Order Complaint Extraction (Small-LM Fine-Tuning)

> **Status: Phase 03 complete — dataset frozen (2026-12-10).** 2,080 records (1600/240/240) with an AI-assisted human audit of 121 records.
> Phase 01B (Colab GPU verification) is still pending; no baseline or fine-tuning has been run and no model results exist.

Digital Darwin home assignment, Section B: fine-tune a small language model (LoRA/QLoRA, free T4 GPU) to extract
`intent, sentiment, order_id, product_name, city, amount_inr` from English/Hinglish order-complaint messages as JSON.

Planning and engineering documentation lives in [`docs/`](docs/). Start with [`docs/PROGRESS.md`](docs/PROGRESS.md).

Final sections to be completed before submission: install/run/test instructions, dataset methodology, results table
(base vs fine-tuned), evaluation commands, Hugging Face testing, five failure examples, limitations.

## Dataset tooling (Phase 02; dataset generated in Phase 03)
Design: [`docs/DATASET_SPEC.md`](docs/DATASET_SPEC.md), labels: [`docs/ANNOTATION_GUIDELINES.md`](docs/ANNOTATION_GUIDELINES.md).
```bash
python scripts/generate_scenarios.py generate --profile final     # seeded scenarios (labels fixed first)
python scripts/generate_scenarios.py render --profile final       # Claude Web batch prompts
python scripts/ingest_generated_batch.py --profile final --batch batch_0001 --response reply.txt
python scripts/build_splits.py --profile final
python scripts/validate_dataset.py --profile final
python scripts/analyze_dataset.py --profile final
python scripts/prepare_manual_audit.py sample --profile final --n 120
python -m pytest tests -q
```
`data/pilot/` is a 32-record pipeline test (texts written by Claude Code) and is **not** part of the dataset.

## Dataset status (Phase 03)
The 2,080-record dataset (`data/{train,validation,test}.jsonl`, 1600/240/240) is generated and passes all automated checks (`validate_dataset.py`, `deduplicate_dataset.py`, family isolation; `pytest tests -q` 78 passed). Messages were written directly by Claude Code (no templates, no external API) from seeded label scenarios; a separate LLM-assisted semantic audit (`docs/SEMANTIC_AUDIT.md`) found and fixed 37 text defects. **An AI-assisted human verification of 121 records was completed (108 accept / 13 correct / 0 reject, `docs/HUMAN_AUDIT_REPORT.md`) and the splits are frozen (`data/DATASET_MANIFEST.json`; `python scripts/freeze_dataset.py --profile final --verify`).** Complete it with `python scripts/prepare_manual_audit.py summarize --profile final --sheet data/audit/manual_audit_sheet.csv`, rebuild with `--overrides data/audit/overrides.jsonl --exclude data/audit/rejected_ids.txt`, then validate, deduplicate and freeze.

### Human audit page (Phase 03, v2 with AI suggestions)
Build (only needed if the sheet or `data/audit/ai_suggestions.json` changes): `python scripts/build_review_ui.py` → `data/audit/review_ui.html`.
Launch: double-click `data/audit/review_ui.html` (Chrome/Edge/Firefox; offline). Enter your name once. Each record shows the message, the **original expected** annotations, the **AI-suggested** annotations (differences highlighted) and your answer. Press **Verified** to confirm the AI-suggested values are correct (recorded as `accept` if they equal the original, otherwise as `correct` with an error category), or **Not Verified** to unlock the six fields, edit them and **Save**, or **Reject record**. After each saved decision the page jumps to the next undecided record. The AI suggestions are not a review: `reviewed_*` stays blank until you press a decision button. Progress autosaves in the browser (same browser, same file path); *Backup JSON* / *Import…* move it elsewhere. **Export CSV** downloads `manual_audit_sheet_reviewed.csv`; save it over `data/audit/manual_audit_sheet.csv`, then run `python scripts/prepare_manual_audit.py summarize --profile final --sheet data/audit/manual_audit_sheet.csv`.

### Final dataset (frozen 2026-12-10)
`data/{train,validation,test}.jsonl` = 1600/240/240. Rebuild only with `python scripts/build_splits.py --profile final --overrides data/audit/overrides.jsonl --exclude data/audit/rejected_ids.txt`. The audit is *AI-assisted verification of a 121-record sample by one reviewer*, not independent annotation; its 89 % acceptance rate is not model accuracy.

## Evaluation (Phase 04 — infrastructure only; no baseline result yet)
`python scripts/evaluate.py --config configs/baseline.yaml --check-only` verifies the frozen dataset hashes. The real baseline needs a GPU (Colab T4): see the Colab commands in `docs/EVALUATION_SPEC.md` §10. Code: `src/prompts.py`, `src/parsing.py`, `src/model_loader.py`, `src/generation.py`, `evaluation/metrics.py`, `scripts/evaluate.py`. Strict scoring is the headline; normalized/recovered views are secondary. Test split requires `--confirm-test`. Results will appear under `artifacts/baseline/` after the Colab run; none are claimed here.

## Fine-tuning (Phase 05 — pipeline only; no training has been run)
`python scripts/train.py --config configs/training.yaml --check-config` validates config, dataset hashes, split leakage and reports the production gates. Production training refuses to start without Phase 01B GPU evidence and a complete baseline for the same model/revision/data/prompt; `--diagnostic --tiny-model` runs the whole pipeline on a tiny random CPU model (non-production, not evidence). Method: LoRA r16/α32 on all 7 projections, fp16 autocast + GradScaler (fp32 adapters), response-only loss on JSON + `<|im_end|>`, max_seq_len 768 (measured: examples are 528–709 tokens), best adapter by validation loss. Colab commands:
```
# 0. setup (same for every Colab session)
!git clone https://github.com/AbhiKesarwani/Digital-Darwin-Home-Assignment.git
%cd Digital-Darwin-Home-Assignment/section_b
!pip install -q -r requirements.txt          # provisional pins; record `pip freeze`
from google.colab import drive; drive.mount('/content/drive')
# 1. config + data + leakage + gate report (no model)
!python scripts/train.py --config configs/training.yaml --check-config
!python scripts/train.py --config configs/training.yaml --token-stats          # real tokenizer; must report n_over_max_seq_len 0
# 2. Phase 01B GPU evidence at the TRAINING shape (micro-batch 2 x 768)
!python scripts/gpu_smoke_test.py --model-id Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --out-dir artifacts/phase01 --max-len 768 --micro-batch 2 --grad-accum 8
#    if it OOMs: --micro-batch 1 --grad-accum 16 (and set training.micro_batch_size 1, gradient_accumulation_steps 16 in the yaml) and/or --grad-ckpt (and training.gradient_checkpointing true); the gate compares them all
# 3. baseline FIRST (Phase 04): validation, then test once
!python scripts/evaluate.py --config configs/baseline.yaml --split validation
!python scripts/evaluate.py --config configs/baseline.yaml --split test --confirm-test
# 4. production training (Phase 06) -> refuses unless every gate passes
!python scripts/train.py --config configs/training.yaml --gpu-evidence artifacts/phase01/runs/<RUN>/smoke_test.json --output-dir /content/drive/MyDrive/dd_sectionb/training
# 5. after a disconnect: same command + --resume (refuses if config/data/prompt/tokenizer fingerprint changed)
!python scripts/train.py --config configs/training.yaml --gpu-evidence artifacts/phase01/runs/<RUN>/smoke_test.json --output-dir /content/drive/MyDrive/dd_sectionb/training --resume
```
Outputs (`<output-dir>/qwen3-1.7b-lora-r16/`): `run_metadata.json`, `trainable_parameters.json`, `schedule.json`, `train_log.jsonl`, `loss_history.json` (train/val/lr), `loss_curve.png`, `training_summary.json` (duration, throughput, peak GPU memory, reload check), `best_adapter/` (adapter + tokenizer + metadata), `checkpoints/step-N/` (resume only; never committed). Copy everything except weights/checkpoints into `artifacts/training/` in the repo; publish `best_adapter` to Hugging Face (Phase 11).

## Colab execution
`notebooks/master_gpu_execution.ipynb` orchestrates the GPU smoke test, baseline and training; follow `docs/COLAB_RUNBOOK.md`.
Verified on a Colab T4 (archived evidence in `artifacts/`): the Phase 01B smoke test (2×768, fp16) and the Phase 04 base-model
baseline (test, strict: valid JSON 1.0, schema 0.996, field-F1 0.821, exact match 0.333). The first fine-tuning run finished
its optimization but was lost before finalization (see Phase 06 recovery in `docs/IMPLEMENTATION_PLAN.md`); **no fine-tuned
result exists yet**. Production training now requires a verified external backup (Drive or a private HF repo).
