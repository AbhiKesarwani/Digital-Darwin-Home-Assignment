# Section B: Hinglish order-complaint extraction

A LoRA fine-tune of `Qwen/Qwen3-1.7B` that reads a customer's order complaint in English or Hinglish (30–120 words) and
returns one JSON object with `intent, sentiment, order_id, product_name, city, amount_inr` (`null` when the message does
not contain a value).

**Model:** [AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora](https://huggingface.co/AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora)
(public LoRA adapter, Apache-2.0)

## Results at a glance

Frozen **synthetic** test set, 240 records, strict scoring. These are not measurements on real customer complaints.

| Metric | Base Qwen3-1.7B | Fine-tuned (LoRA) |
|---|---:|---:|
| Strict valid JSON | 100.00% | 100.00% |
| Schema validity | 99.58% | 100.00% |
| Field F1 (micro) | 82.09% | 97.99% |
| Exact match | 33.33% | 91.67% |
| Exact match, English (n = 144) | 36.81% | 93.75% |
| Exact match, Hinglish (n = 96) | 28.12% | 88.54% |
| Intent macro-F1 | 85.24% | 97.06% |
| Sentiment macro-F1 | 52.41% | 97.00% |

* Records that are not an exact match fell from **160 to 20** (an 87.5% relative reduction; exact match rose 58.33 percentage points).
* Non-null entity values predicted where the gold value is `null` fell from **126 to 1**.
* 17,432,576 trainable LoRA parameters; 300 optimizer steps in about 35 minutes on one T4; the published checkpoint is step 200, chosen by validation loss.

## Quickstart

Python 3.11. The first prediction downloads the base model and adapter (about **4.1 GB**). No Hugging Face token is needed.

```bash
git clone https://github.com/AbhiKesarwani/Digital-Darwin-Home-Assignment.git
cd Digital-Darwin-Home-Assignment/section_b

python3.11 -m venv .venv                 # Windows: py -3.11 -m venv .venv
source .venv/bin/activate                # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt          # exact pins
pip install -r requirements-dev.txt      # only needed to run the tests
```

**Predict** (the required interface is `python predict.py --model-dir <folder or Hugging Face repo> --input test.jsonl --output preds.jsonl`):

```bash
# 5 example complaints (quick check)
python predict.py --model-dir AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora --input examples/fresh_complaints.jsonl --output preds.jsonl

# the 240-record test set (use a GPU)
python predict.py --model-dir AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora --input data/test.jsonl --output preds.jsonl
```

Predictions are written to the `--output` file, one line per input line, in the same order:

```json
input:  {"id": "demo-1", "input": "Hi, my order 7781203 of a steel water bottle was supposed to arrive on Monday but it is Friday and nothing yet. I paid Rs 649 and I am really annoyed. I live in Pune. Please tell me where it is."}
output: {"id": "demo-1", "output": {"intent": "late_delivery", "sentiment": "negative", "order_id": "7781203", "product_name": "steel water bottle", "city": "Pune", "amount_inr": 649}}
```

A gold `output` field in the input is optional and is never read.

**Test and verify:**

```bash
python -m pytest tests/test_scratch.py tests/test_predict.py -q       # attention and prediction CLI, no model download
python -m pytest tests -q                                             # full suite, 356 tests, several minutes
python scripts/freeze_dataset.py --profile final --verify             # dataset files match their recorded SHA-256 hashes
python scripts/evaluate.py --config configs/baseline.yaml --check-only
python scripts/phase07_analysis.py --evidence artifacts/kaggle/evidence_20261211T074615Z --out tmp/phase07_check   # recompute metrics from saved predictions
```

### Hardware notes

* **GPU recommended.** On CPU (float32), generation took about 19–20 s per complaint in a nine-input run, excluding model loading,
  so 240 records take well over an hour. CUDA uses float16.
* **The GPU path of `predict.py` has not been run.** Training and evaluation ran on T4 GPUs; `predict.py` was run on CPU only.
* **Windows:** the pinned `torch==2.15.0` from PyPI is a CPU-only build. For a GPU, install the CUDA build of the same version from pytorch.org (not tested here).
* **Linux:** the PyPI build is a CUDA build (CUDA 13.2 runtime on the T4 used here) and needs a recent NVIDIA driver. Check with
  `python -c "import torch; print(torch.cuda.is_available())"`.
* The dependency pins were verified on the T4 and in a local Windows environment. A clean install on a new machine has not been verified.

### `predict.py` options

* `--model-dir` accepts a Hugging Face repo id, a local LoRA adapter folder (with `adapter_config.json`), or a local merged model folder.
  To use a local adapter: `hf download AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora --revision 4ed6493ee59a21cebb9ccc82c795bbc3f2f4f798 --local-dir tmp/adapter`,
  then pass `--model-dir tmp/adapter`. The base model is still downloaded from the Hub.
* `--device auto|cuda|cpu`, `--batch-size` (default 8), `--skip-invalid`, `--diagnostics FILE`, `--fail-on-fallback`.
* Prompt `extract-v1`, greedy decoding, Qwen3 thinking off, at most 128 new tokens (the same protocol as the evaluation).
* If an answer is wrapped in prose or code fences, the JSON is extracted. If it still does not fit the schema, the record gets a fallback object
  (`other` / `neutral` / all entities `null`), which is reported on stderr. Nothing is invented.
* Invalid input exits with code 3 and writes nothing; model loading or generation failure exits with code 4. Output is written atomically.
* `.env.example` lists the variables used only for publishing and training backup; prediction needs none of them.

## Deliverables

| Deliverable | Location |
|---|---|
| Training, validation, test data | [train](data/train.jsonl) · [validation](data/validation.jsonl) · [test](data/test.jsonl) |
| Data method and manual review | [below](#dataset-and-methodology) · [audit report](docs/HUMAN_AUDIT_REPORT.md) · [audit sheet](data/audit/manual_audit_sheet.csv) · [labelling rules](docs/ANNOTATION_GUIDELINES.md) · [manifest](data/DATASET_MANIFEST.json) |
| Training configuration and code | [configs/training.yaml](configs/training.yaml) · [src/training.py](src/training.py) · [scripts/train.py](scripts/train.py) · [Kaggle notebook](notebooks/kaggle_gpu_execution.ipynb) |
| Loss curve | [loss_curve.png](artifacts/analysis/phase07/loss_curve.png) · [training log](artifacts/kaggle/training_run_20261211T074615Z/train_log.jsonl) |
| Base-model results (test) | [metrics.json](artifacts/kaggle/evidence_20261211T074615Z/persist/baseline/test/metrics.json) · [predictions](artifacts/kaggle/evidence_20261211T074615Z/persist/baseline/test/raw_predictions.jsonl) |
| Fine-tuned results (test) | [metrics.json](artifacts/kaggle/evidence_20261211T074615Z/persist/finetuned/test/metrics.json) · [predictions](artifacts/kaggle/evidence_20261211T074615Z/persist/finetuned/test/raw_predictions.jsonl) |
| Error analysis (all 20 errors) | [PHASE07_ERROR_ANALYSIS.md](docs/PHASE07_ERROR_ANALYSIS.md) |
| Prediction script | [predict.py](predict.py) |
| Attention from scratch and its tests | [scratch.py](scratch.py) · [tests/test_scratch.py](tests/test_scratch.py) |
| Written answers | [answers.md](answers.md) |
| Published adapter | [Hugging Face](https://huggingface.co/AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora) |

## Dataset and methodology

2,080 synthetic records: **1,600 train, 240 validation, 240 test**. The datasets are already generated, reviewed and frozen;
**you do not need to regenerate them.**

* Messages are 30–120 words; 40% of every split is Hinglish (640 / 96 / 96), the rest English.
* Eight intents, balanced in every split; three sentiments; the six output fields above.
* **How the data was made:** a seeded scenario catalogue fixed the labels first, then Claude Code (`claude-sonnet-5-5`, as recorded in the
  [manifest](data/DATASET_MANIFEST.json) and for every batch in `data/batches/generation_manifest.json`) wrote the messages directly, with no
  templates. `prompts/dataset_generation.md` describes an earlier Claude Web workflow that was not used for the final data.
* **Checks:** schema and label validation, de-duplication, and a separate LLM-assisted [semantic review](docs/SEMANTIC_AUDIT.md) that rewrote 37 defective texts.
* **Splits:** by scenario family, so no family appears in two splits. No exact duplicate messages were found.
* **Manual review:** 121 records (about 40 per split) were reviewed by the developer with AI-suggested labels shown: 108 accepted, 13 corrected.
  In 105 cases the suggestion was confirmed as shown. This is an AI-assisted check of a sample by one person, not independent annotation.

**Known data limits.** The train, validation and test sets come from the same generator, so test scores do not show how the model handles
other writing. Some sentiment and intent labels are judgement calls. A later audit found label errors that remain in the frozen data:
`ddb-train-00302`, `-00872` and `-01430` give a warehouse or hub city as `city`, and `ddb-validation-00020` takes the product and amount from the
item that did arrive. The labelling rules say messages whose only city is not the delivery city are not generated, but the data contains some.
No labels were changed after the freeze.

<details>
<summary>Optional: rebuilding the splits (use a disposable clone)</summary>

This is a development operation and overwrites files under `data/`. **Do not run it in the copy you are evaluating.**
Both audit arguments are required; without them the 13 corrections are lost. With both, the rebuild reproduced the frozen files byte for byte.

```bash
python scripts/build_splits.py --profile final --overrides data/audit/overrides.jsonl --exclude data/audit/rejected_ids.txt
python scripts/freeze_dataset.py --profile final --verify
```

`scripts/validate_dataset.py` repeats the semantic checks but rewrites a hashed report, after which the frozen-data verification
(and therefore `evaluate.py`) fails in that copy. The hash verification above proves the files are unchanged; it does not repeat those checks.
The other generation scripts are kept to show how the data was produced.
</details>

## Training approach

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Method | LoRA, r = 16, alpha = 32, dropout 0.05, no bias, on `q, k, v, o, gate, up, down` |
| Trainable parameters | 17,432,576 (about 1% of the model) |
| Hardware and precision | One Kaggle T4; fp16 autocast with gradient scaling |
| Optimizer | AdamW, learning rate 2e-4, cosine schedule, 5% warm-up |
| Batch and length | Effective batch 16 (2 × 8), max length 768, seed 42 |
| Duration | 3 epochs = 300 optimizer steps, about 35 minutes |
| Loss | Computed on the response only (the JSON and end token) |
| Selection | Lowest validation loss: **step 200**, 0.007209 |

![Training and validation loss](artifacts/analysis/phase07/loss_curve.png)

The run's `training_summary.json` records `epochs_completed: 2`, a reporting bug fixed afterwards; the log contains all 300 steps.
The test set was not used for training or checkpoint selection.

**Repeating the training** is a separate and much longer exercise than recomputing the results. It needs a T4, a base-model baseline produced
first, and GPU memory evidence that `scripts/train.py` checks before it starts; see [docs/KAGGLE_RUNBOOK.md](docs/KAGGLE_RUNBOOK.md) and the notebook
(which also needs a Hugging Face write token for backups). `python scripts/train.py --config configs/training.yaml --check-config` shows the gates without training.

## Evaluation and reproducibility

The base model was evaluated first (Colab T4), then the fine-tuned model (Kaggle T4), with the same prompt, greedy decoding, parser and metric code.
The test split was generated once per model, under inference settings approved on validation results.

### Metric definitions ([evaluation/metrics.py](evaluation/metrics.py))

All rates use all 240 records; a malformed answer is never excluded. The headline numbers use the raw model text:
**no repair or recovery is applied** (unlike `predict.py`).

* **Strict valid JSON:** the whole answer parses as one JSON object.
* **Schema validity:** additionally, exactly the six keys with valid types and labels.
* **Field comparison:** strings must be identical (case and spacing included); `amount_inr` is compared as a number (450 equals 450.0); `null` matching `null` is correct.
* **Field F1:** micro-average over all six fields and all records. A correct non-null value is a true positive; a wrong non-null prediction is a false
  positive; a non-null gold value that is not matched is a false negative. A correct `null` counts as none of these. This is not an accuracy.
* **Macro-F1 (intent, sentiment):** the unweighted mean of the per-label F1 scores.
* **Exact match:** schema-valid and all six fields correct.

### Recompute, re-run, retrain

1. **Recompute the saved results (CPU, no model):** the `phase07_analysis.py` command in the quickstart. It writes to `tmp/`, leaving the saved evidence untouched.
2. **Run inference again (CUDA GPU):** the commands below. They follow the commands used in the Colab and Kaggle notebooks, with a local output folder; they were not re-executed for this write-up.

```bash
# base model
python scripts/evaluate.py --config configs/baseline.yaml --split validation --output-dir tmp/baseline_eval
python scripts/evaluate.py --config configs/baseline.yaml --split test --confirm-test --approval artifacts/baseline/evidence_20261210/inference_approval.json --output-dir tmp/baseline_eval
```

For the fine-tuned model, download the adapter to `tmp/adapter` (command under [`predict.py` options](#predictpy-options)), copy
`configs/baseline.yaml` to `tmp/finetuned.yaml`, and change only these keys:

```yaml
run_name: finetuned-qwen3-1.7b
model:
  adapter_dir: tmp/adapter        # keep the other model keys
output_dir: tmp/finetuned_eval
```

```bash
python scripts/evaluate.py --config tmp/finetuned.yaml --split validation
python scripts/evaluate.py --config tmp/finetuned.yaml --split test --confirm-test --approval artifacts/baseline/evidence_20261210/inference_approval.json
```

(The notebook builds this config with `scripts/colab_support.py make-finetuned-config`, which additionally requires the integrity markers of the
original training folder, so it does not accept a Hub download.)

3. **Retrain:** see [Training approach](#training-approach).

### How the published model was tested on Hugging Face

`predict.py --model-dir AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora` resolved the repository anonymously, loaded the pinned base plus
the remote adapter on CPU, and produced 5/5 schema-valid records for `examples/fresh_complaints.jsonl`, byte-identical to the local adapter's
([artifacts/phase11/](artifacts/phase11/)). A later check with nine new complaints (not included in the repository) gave 9/9 schema-valid outputs,
6/9 exact matches and 50/54 correct fields. Nine cases are too few to estimate accuracy.

**Adapter provenance.** Weights published at commit `4ed6493ee59a21cebb9ccc82c795bbc3f2f4f798`, SHA-256
`8a932f6124acd0c28b1709fb704d74c0cf301c03235cc5cf5b3a1b40a26d8c74`, identical to the local best checkpoint. The evaluation run recorded the
adapter's path rather than its hash. `predict.py` loads the repository's current `main`, which is now commit
`3ced0b9ba3d61ee9cda07d494c715bf83db39705`: a later, documentation-only change to the model card with the same weights, configuration and tokenizer files.

## Failure analysis and limitations

Five of the 20 incorrect test records, taken unchanged from the saved predictions. The explanations are plausible readings of the text, not claims
about the model's internals.

| Case | Complaint excerpt | Expected → predicted | Likely mechanism |
|---|---|---|---|
| `ddb-test-00009` | "the other item, priced at 139.25 rupees, was fine. I paid ₹640 for the oil" | `amount_inr`: 640 → 139.25 | Took the other item's price, a distractor |
| `ddb-test-00053` | "mujhe boAt Airdopes 141 mile hain aur ek earbud kaam hi nahi karta" | `product_name`: "boAt Airdopes 141" → "boAt Airdopes" | Dropped the model number of a name not seen in training |
| `ddb-test-00094` | "mustard oil mangaya tha Rohtak ke liye, lekin cashew nuts aa gaye … mai pareshan nahi hu" | `product_name`: "mustard oil" → "cashew nuts"; `sentiment`: neutral → negative | Took the received item instead of the ordered one, and the situation over the stated tone |
| `ddb-test-00153` | "board game uske andar tha hi nahi, sirf sports shoes the jo bilkul sahi hain" | `intent`: missing_item → wrong_item | The other item mentioned in the box reads like a wrong delivery |
| `ddb-test-00231` | "wapas chala gaya … koi shikayat nahi hai bas jaankari ke liye" | `intent`: other → late_delivery | Feedback about a delivery agent mapped to a delivery problem, although no delay is stated |

**Patterns**

* All 6 product-name errors are on names never used as a training label. Among test records with a product, exact match is **82.2%** for unseen names (37 of 45) and **92.1%** for seen ones (105 of 114).
* `missing_item` has the lowest intent F1 (0.93).
* In 10 of the 20 errors the gold label is moderately or highly ambiguous.

**Limitations**

* All data is synthetic and from one generation method; accuracy on real complaints is unknown.
* The test set is small (the 95% interval for exact match is about 87.5–94.5%), with one training run and one seed.
* The Hinglish–English gap is too small for this test set to establish.
* Not intended for automated decisions without review, or for Devanagari or other languages.

## Attention implementation and mathematical answers

[scratch.py](scratch.py) implements `sdpa(q, k, v, causal=False, key_padding_mask=None)` in plain PyTorch (23 lines; causal and padding masks,
zero output rows for fully masked queries, autograd). Its tests compare against PyTorch's own attention:

```bash
python -m pytest tests/test_scratch.py -q
```

[answers.md](answers.md) answers the four questions with working; `python scripts/verify_answers.py` re-derives the numbers.
