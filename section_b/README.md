# Section B — Hinglish Order Complaint Extraction (Small-LM Fine-Tuning)

> **Status (2026-12-11): Section B complete and published.** Model: <https://huggingface.co/AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora>
> (public LoRA adapter, Apache-2.0, commit `4ed6493e…`). Results below are independently recomputed from saved predictions. Remaining: final audit/packaging (Phase 12).

Digital Darwin home assignment, Section B: fine-tune a small language model (LoRA/QLoRA, free T4 GPU) to extract
`intent, sentiment, order_id, product_name, city, amount_inr` from English/Hinglish order-complaint messages as JSON.

Planning and engineering documentation lives in [`docs/`](docs/). Start with [`docs/PROGRESS.md`](docs/PROGRESS.md).

Final sections to be completed before submission: install/run/test instructions, dataset methodology, results table
(base vs fine-tuned), evaluation commands, Hugging Face testing, five failure examples, limitations.

## Quick start
**Model (Hugging Face):** [AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora](https://huggingface.co/AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora) — LoRA adapter on `Qwen/Qwen3-1.7B@70d244cc86cc…`, best checkpoint (step 200), adapter SHA-256 `8a932f61…c74`.
```bash
# install (Python 3.11)
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                           # exact pins; add -r requirements-dev.txt to run the tests
# predict with the published model (downloads base + adapter; CUDA -> fp16, otherwise CPU fp32, slow)
python predict.py --model-dir AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora --input examples/fresh_complaints.jsonl --output preds.jsonl
# or with a local adapter folder
python predict.py --model-dir path/to/best_adapter --input in.jsonl --output out.jsonl
# tests / checks (CPU)
python -m pytest tests -q                                  # full suite (356 tests, ~3-6 min)
python -m pytest tests/test_scratch.py -q                  # attention from scratch (scratch.py)
python scripts/verify_answers.py                           # re-derives every number in answers.md
python scripts/evaluate.py --config configs/baseline.yaml --check-only   # frozen dataset hashes
```
**How the models were tested:** the frozen test split (240 records) was run once for the base model and once for the fine-tuned model with identical prompt/decoding/parser/metrics
(`scripts/evaluate.py`; GPU steps via `notebooks/kaggle_gpu_execution.ipynb`, see `docs/KAGGLE_RUNBOOK.md`); metrics were recomputed from the saved raw predictions
(`scripts/phase07_analysis.py`). **Hugging Face check (Phase 11):** the published repo was resolved anonymously by `predict.py --model-dir AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora`,
which loaded the pinned base + remote adapter on CPU and produced 5/5 schema-valid records for `examples/fresh_complaints.jsonl`, byte-identical to the predictions made with the local adapter
(`artifacts/phase11/`). Reproduce training: `notebooks/kaggle_gpu_execution.ipynb` (one T4, ≈1.5–2 h) or `scripts/train.py` (see "Fine-tuning" below). Math answers: [`answers.md`](answers.md).

## Results (Phase 07 — verified from saved predictions)

Model: `Qwen/Qwen3-1.7B` (revision `70d244cc86cc…`) + LoRA r16/α32 on all 7 projections, fp16, 300 optimizer steps (3 epochs × 100, effective batch 16, lr 2e-4 cosine), trained on one Kaggle T4 (≈35 min).
Best adapter = lowest **validation** loss (0.007209 at step 200); the test split was never used for training or selection and was generated once per model.
Same prompt (`extract-v1`), greedy decoding, 128 new tokens, fp16 and parser for both models. Frozen **test** split, n = 240, strict scoring:

| Metric (strict) | Base Qwen3-1.7B | Fine-tuned (LoRA) | Change |
|---|---|---|---|
| Valid JSON | 100.00% | 100.00% | +0.00 pts |
| Schema validity | 99.5833% | 100.00% | +0.42 pts |
| Field micro-F1 | 82.09% | 97.99% | +15.91 pts |
| Exact match | 33.33% | 91.67% | +58.33 pts |
| Intent macro-F1 | 85.24% | 97.06% | +11.82 pts |
| Sentiment macro-F1 | 52.41% | 97.00% | +44.58 pts |

**Field micro-F1 vs exact match.** Field F1 pools the six fields over all records (a record with one wrong field still earns credit for the other five);
exact match requires all six fields to equal the gold *and* a schema-valid output, so it is the stricter, per-record number. The fine-tuned model gets 97.99% F1 but 91.67% exact match
(20 of 240 records have at least one wrong field; 18 have exactly one).

By language (test):

| Language | n | Exact match (base) | Exact match (fine-tuned) | Field F1 (base) | Field F1 (fine-tuned) |
|---|---|---|---|---|---|
| English | 144 | 36.81% | 93.75% | 85.22% | 98.72% |
| Hinglish | 96 | 28.12% | 88.54% | 77.43% | 96.90% |

Details: [`docs/PHASE07_ERROR_ANALYSIS.md`](docs/PHASE07_ERROR_ANALYSIS.md) (all 20 errors, statistics, verification), machine-readable
[`artifacts/analysis/phase07/error_analysis.json`](artifacts/analysis/phase07/error_analysis.json) and `verified_evaluation.json`;
loss curve: [`artifacts/analysis/phase07/loss_curve.png`](artifacts/analysis/phase07/loss_curve.png) (train loss per step, validation every 25 steps; validation loss bottoms at step 200 and rises slightly afterwards).

### Five real failures of the fine-tuned model (test split, unedited predictions)
These five were picked from the 20 incorrect test records to cover different failure modes (distractor amount, ordered-vs-received product, non-delivery city, borderline sentiment, intent boundary). Explanations are hypotheses from the message and the prediction only; they are not claims about the model's internals.

**ddb-test-00009** (english, subtype `leaking_spilled`, category `amount_distractor_selected`; base model exactly correct: no; gold ambiguity: none)

> Hello, order #38966973 for mustard oil arrived with the bottle leaking inside the carton and the other item, priced at 139.25 rupees, was fine. I paid ₹640 for the oil. The payment page was slow during checkout but that is not my complaint here, the leak is. Please send a replacement bottle in a sealed bag

  - `amount_inr`: gold `640`, predicted `139.25` (wrong value)

*Why (hypothesis from the text, not model internals):* The message states two prices: 139.25 for 'the other item' (explicitly described as fine) and 640 paid for the leaking oil. The prediction is the distractor price, so the model attached the amount to the wrong item. Guideline A-2 (prices of other items are not the amount) decides the gold.

*Gold label:* The text unambiguously ties 640 to the oil that leaked; the gold is correct.

**ddb-test-00094** (hinglish, subtype `different_product`, category `product_name_received_instead_of_ordered_and_sentiment_negated_emotion`; base model exactly correct: no; gold ambiguity: low)

> hello, order OD155470941728 mein mustard oil mangaya tha Rohtak ke liye, lekin cashew nuts aa gaye, 8 December ko mila. mujhe pata hai ki ye galti se hota hai, isliye mai pareshan nahi hu. please sahi tel bhej do aur cashew nuts wapas le jane ka tareeka bata do

  - `sentiment`: gold `"neutral"`, predicted `"negative"` (wrong value)
  - `product_name`: gold `"mustard oil"`, predicted `"cashew nuts"` (wrong value)

*Why (hypothesis from the text, not model internals):* Product: the customer ordered mustard oil and received cashew nuts; rule P-3 requires the ORDERED product, but the prediction is the received one (in test-00105, a similar case, the ordered product was extracted correctly, so the behaviour is not consistent). 'mustard oil' is not a train label. Sentiment: 'mai pareshan nahi hu' (I am not upset) is neutral under S-4; the prediction 'negative' reflects the wrong-item situation rather than the stated tone.

*Gold label:* Product gold is unambiguous. Sentiment gold 'neutral' follows S-4, but a wrong-item delivery being read as negative is understandable.

**ddb-test-00175** (english, subtype `broken_crushed`, category `city_spurious_non_delivery_city`; base model exactly correct: no; gold ambiguity: high)

> Hi, the hoodie in order QL6-5277-YE arrived with the box torn and the hoodie crushed and dirty. I was in Thrissur last week and my brother received the parcel, he told me about the damage. I am frustrated, please send a fresh one

  - `city`: gold `null`, predicted `"Thrissur"` (spurious value)

*Why (hypothesis from the text, not model internals):* Thrissur appears only as where the customer was last week and where 'my brother received the parcel'. The gold is null (guideline C-2: travel / relative's city is not the city); the prediction extracted it. The text can be read as the parcel having been delivered in Thrissur, so the extraction is not unreasonable.

*Gold label:* Gold depends on a subtle rule. Also, docs/ANNOTATION_GUIDELINES.md says such only-a-non-delivery-city cases are 'not generated', yet the generator has an only_other_city edge (26 train / 4 validation / 2 test records): documentation/data inconsistency to fix in the write-up.

**ddb-test-00131** (hinglish, subtype `refund_not_received_after_return`, category `sentiment_positive_vs_neutral_courtesy_closing`; base model exactly correct: no; gold ambiguity: high)

> namaste, aloe vera gel ka return Belagavi se 28 November ko kiya tha aur ₹749 ka refund abhi tak nahi aaya, 12 din ho gaye. bas status jaanna hai ki kab tak aayega, koi jaldi nahi hai. thanks aur dhanyavaad

  - `sentiment`: gold `"positive"`, predicted `"neutral"` (wrong value)

*Why (hypothesis from the text, not model internals):* A status query for a pending refund with 'koi jaldi nahi hai' (no hurry) and a closing 'thanks aur dhanyavaad'. Guideline S-3 says a sign-off 'thank you' does not make a message positive, and the prediction 'neutral' follows that rule. The gold 'positive' was set by the pre-freeze human audit (generator scenario said neutral; audit item A008 changed it to positive), so the model reproduced the original, pre-audit label.

*Gold label:* Gold is a borderline human judgement that conflicts with the literal reading of S-3; this is the most clearly questionable label in the error set.

**ddb-test-00074** (hinglish, subtype `delivery_agent_behaviour`, category `intent_other_vs_late_delivery_minor_remark`; base model exactly correct: no; gold ambiguity: moderate)

> Namaste, aapki taraf se Rs.7,400/- ke cycling helmet ka order mila, delivery wale ne bahut achhe se baat ki aur helmet ko dhyan se diya. Bas ek chhoti si baat thi ki delivery ek din late thi, lekin koi baat nahi, aap logon ki service achhi hai. Thank you

  - `intent`: gold `"other"`, predicted `"late_delivery"` (wrong value)

*Why (hypothesis from the text, not model internals):* The message praises the delivery person and the service and only remarks that delivery was a day late, adding 'lekin koi baat nahi' (but no problem). The gold is 'other' (praise / agent feedback, rules I-4, I-7); the prediction 'late_delivery' follows the minor lateness remark.

*Gold label:* A real lateness is stated, so a late_delivery reading is understandable; the customer explicitly waives it and asks for nothing.

### Limitations
* **Synthetic data:** all data is LLM-generated from a fixed scenario catalogue and audited by one reviewer (121 records, AI-assisted); scores measure this distribution, not real customer traffic. All 6 product-name errors are on product names never seen as a training label.
* **Small test set** (240; ±~3.5 points at 91.7% exact match); one seed, one run; validation scores are optimistic because validation loss selected the checkpoint.
* **Annotation ambiguity:** in 10 of the 20 errors I rate the gold label as moderately or highly ambiguous (e.g. two sentiments that a pre-freeze human audit flipped; labels were not changed after the fact).

## Prediction CLI (`predict.py`, Phase 08)
```bash
python predict.py --model-dir <folder | Hugging Face repo id> --input test.jsonl --output preds.jsonl
```
* **Input:** JSONL, one object per line with string `id` and `input`. A gold `output` may be present or absent; it is never read.
* **Output:** one line per input record, same order and ids: `{"id": "...", "output": {intent, sentiment, order_id, product_name, city, amount_inr}}`
  (missing information is `null`, `amount_inr` is a JSON number).
* **`--model-dir`** accepts (a) a local LoRA adapter folder (contains `adapter_config.json`; a parent folder holding `best_adapter/` also works) — the pinned base
  `Qwen/Qwen3-1.7B@70d244cc86cc…` is downloaded from the Hub (no token needed) and the adapter applied; (b) a local merged/full model folder (`config.json`);
  (c) a Hugging Face repo id `owner/name` holding either an adapter or a merged model (public repos need no key).
* **Protocol** (identical to the evaluation): prompt `extract-v1`, greedy decoding, Qwen3 thinking off, ≤128 new tokens, only new tokens decoded, native layers (no Hub kernels).
  `--device auto|cuda|cpu` (CUDA → float16, CPU → float32; a GPU is not required but CPU is slow), `--batch-size` (default 8), `--skip-invalid`, `--diagnostics FILE`, `--fail-on-fallback`.
* **Malformed model output** (documented policy): a schema-valid answer is used as is; JSON wrapped in fences/prose is extracted and used (`model_recovered`);
  anything else gets a **fallback object** (`other` / `neutral` / all entities `null` — nothing is invented). Fallback records are not model predictions: they are counted
  and listed on stderr and, with `--diagnostics`, written with their raw model text. The strict evaluation metrics above never use this recovery.
* **Failures:** invalid input (malformed JSON, missing `id`/`input`, duplicate ids) exits 3 with line numbers and writes nothing; model loading/generation failure exits 4;
  the output file is written atomically, so a failed run never leaves a partial file (an existing output is kept).
* Example: `python predict.py --model-dir artifacts/kaggle/best_adapter_20261211T074615Z/best_adapter --input examples/fresh_complaints.jsonl --output out.jsonl --device cpu`
  (the adapter weights are not in Git; they are in the Kaggle archive and on Hugging Face).
  Verified on CPU (float32, ≈4.5 min incl. model loading for 5 records): `examples/fresh_complaints.jsonl` → `artifacts/phase08/smoke_predictions.jsonl`. Loading from the published Hugging Face repo was verified in Phase 11 (identical output). The CUDA path of `predict.py` itself has not been run on this machine (CPU-only torch).

## Attention from scratch (`scratch.py`, Phase 09) and written answers (`answers.md`, Phase 10)
`scratch.py` implements `sdpa(q, k, v, causal=False, key_padding_mask=None)` in plain PyTorch (23 physical lines; masks, stable softmax, zero rows for fully masked queries, autograd).
Tests (reference = PyTorch SDPA, test-only): `python -m pytest tests/test_scratch.py -q`. `answers.md` answers the four questions with derivations; every number is re-derived by
`python scripts/verify_answers.py` (tests: `tests/test_answers.py`).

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
The 2,080-record dataset (`data/{train,validation,test}.jsonl`, 1600/240/240) is generated and passes all automated checks (`validate_dataset.py`, `deduplicate_dataset.py`, family isolation; the full 356-test suite passes, see Quick start). Messages were written directly by Claude Code (no templates, no external API) from seeded label scenarios; a separate LLM-assisted semantic audit (`docs/SEMANTIC_AUDIT.md`) found and fixed 37 text defects. **An AI-assisted human verification of 121 records was completed (108 accept / 13 correct / 0 reject, `docs/HUMAN_AUDIT_REPORT.md`) and the splits are frozen (`data/DATASET_MANIFEST.json`; `python scripts/freeze_dataset.py --profile final --verify`).** To redo the audit: `python scripts/prepare_manual_audit.py summarize --profile final --sheet data/audit/manual_audit_sheet.csv`, rebuild with `--overrides data/audit/overrides.jsonl --exclude data/audit/rejected_ids.txt`, then validate, deduplicate and freeze.

### Human audit page (Phase 03, v2 with AI suggestions)
Build (only needed if the sheet or `data/audit/ai_suggestions.json` changes): `python scripts/build_review_ui.py` → `data/audit/review_ui.html`.
Launch: double-click `data/audit/review_ui.html` (Chrome/Edge/Firefox; offline). Enter your name once. Each record shows the message, the **original expected** annotations, the **AI-suggested** annotations (differences highlighted) and your answer. Press **Verified** to confirm the AI-suggested values are correct (recorded as `accept` if they equal the original, otherwise as `correct` with an error category), or **Not Verified** to unlock the six fields, edit them and **Save**, or **Reject record**. After each saved decision the page jumps to the next undecided record. The AI suggestions are not a review: `reviewed_*` stays blank until you press a decision button. Progress autosaves in the browser (same browser, same file path); *Backup JSON* / *Import…* move it elsewhere. **Export CSV** downloads `manual_audit_sheet_reviewed.csv`; save it over `data/audit/manual_audit_sheet.csv`, then run `python scripts/prepare_manual_audit.py summarize --profile final --sheet data/audit/manual_audit_sheet.csv`.

### Final dataset (frozen 2026-12-10)
`data/{train,validation,test}.jsonl` = 1600/240/240. Rebuild only with `python scripts/build_splits.py --profile final --overrides data/audit/overrides.jsonl --exclude data/audit/rejected_ids.txt`. The audit is *AI-assisted verification of a 121-record sample by one reviewer*, not independent annotation; its 89 % acceptance rate is not model accuracy.

## Evaluation (Phase 04 — infrastructure; real baseline and fine-tuned results: see Results above)
`python scripts/evaluate.py --config configs/baseline.yaml --check-only` verifies the frozen dataset hashes. The real baseline needs a GPU (Colab T4): see the Colab commands in `docs/EVALUATION_SPEC.md` §10. Code: `src/prompts.py`, `src/parsing.py`, `src/model_loader.py`, `src/generation.py`, `evaluation/metrics.py`, `scripts/evaluate.py`. Strict scoring is the headline; normalized/recovered views are secondary. Test split requires `--confirm-test`. Verified baseline and fine-tuned results are in `artifacts/baseline/evidence_20261210/` and `artifacts/kaggle/evidence_20261211T074615Z/` (summarised in `artifacts/analysis/phase07/verified_evaluation.json`).

## Fine-tuning (Phase 05 pipeline; trained in Phase 06 on a Kaggle T4)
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
its optimization but was lost before finalization (see Phase 06 recovery in `docs/IMPLEMENTATION_PLAN.md`); the Colab run was lost; training was
re-run on **Kaggle** (`notebooks/kaggle_gpu_execution.ipynb`, `docs/KAGGLE_RUNBOOK.md`) with a verified private Hugging Face backup, adapter reload check (max logit diff 0.0) and fine-tuned evaluation in the same session. Archived evidence: `artifacts/kaggle/`.
