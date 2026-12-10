# Section B — Hinglish Order Complaint Extraction (Small-LM Fine-Tuning)

> **Status: UNDER DEVELOPMENT.** Phase 01 GPU verification pending; Phase 02 dataset tooling implemented and
> pilot-tested. The assignment dataset has NOT been generated yet. No model results exist; none are reported here.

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
The 2,080-record dataset (`data/{train,validation,test}.jsonl`, 1600/240/240) is generated and passes all automated checks (`validate_dataset.py`, `deduplicate_dataset.py`, family isolation; `pytest tests -q` 78 passed). Messages were written directly by Claude Code (no templates, no external API) from seeded label scenarios; a separate LLM-assisted semantic audit (`docs/SEMANTIC_AUDIT.md`) found and fixed 37 text defects. **Human review of `data/audit/manual_audit_sheet.csv` (121 rows) is still pending and the splits are not frozen.** Complete it with `python scripts/prepare_manual_audit.py summarize --profile final --sheet data/audit/manual_audit_sheet.csv`, rebuild with `--overrides data/audit/overrides.jsonl --exclude data/audit/rejected_ids.txt`, then validate, deduplicate and freeze.

### Human audit page (Phase 03)
Build (already built; rebuild only if the sheet changes): `python scripts/build_review_ui.py` → `data/audit/review_ui.html`.
Launch: double-click `data/audit/review_ui.html` (or open it in Chrome/Edge/Firefox — offline, no server). Enter your name, then for each record type the six answers yourself (use **null** for absent entities), press *Reveal expected labels*, then choose **accept** (only if your answers equal the expected ones), **correct** (edit your fields to the right values, pick an error category) or **reject**. Progress autosaves in the browser (same browser and same file location); *Backup JSON* / *Import…* move progress between browsers. Press **Export CSV** to download `manual_audit_sheet_reviewed.csv` (undecided rows stay blank), save it over `data/audit/manual_audit_sheet.csv`, then run `python scripts/prepare_manual_audit.py summarize --profile final --sheet data/audit/manual_audit_sheet.csv`.
