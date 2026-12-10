# EVALUATION SPEC — PRELIMINARY

Status: **proposed**, to be finalized/approved before Phase 04. Do not run experiments until the scoring definitions in §4 are approved.

## 1. Mandatory metrics (ASG)
1. **Share of valid JSON outputs** — fraction of test records whose *raw* generation parses as a JSON object.
2. **Field F1** — see §4.
3. **Exact match** — fraction of records where all six fields match the gold (after normalization §4).
Reported for base model and fine-tuned model in one table in the README. Denominator = all test records (never silently exclude failures).

## 2. Proposed diagnostics (PRM)
Schema validity (exactly six keys, allowed labels, correct types) · intent macro-F1 · sentiment macro-F1 · per-field accuracy · entity extraction P/R/F1 · null-handling accuracy (null↔null, false-null, false-value) · hallucinated-entity rate (non-null prediction whose value is not grounded in input) · English vs Hinglish breakdown · confusion matrices (intent, sentiment) · latency/throughput where practical.

## 3. Fair-comparison principles
Same frozen test records; same task instruction and chat-template usage (base model uses its own chat template where it has one); same decoding (greedy, same max_new_tokens, same stop/EOS handling); same parser; same metric code; record dtype/quantization for both runs and flag any difference as a confound; raw predictions preserved byte-for-byte; no per-model prompt tuning on test; thinking mode for Qwen3 handled identically (proposed: disabled for both); no manual editing of predictions.
Base model is zero-shot with the instruction describing schema and labels (AMB-04). A few-shot base-model variant may be reported **additionally** (optional) but the headline compares identical prompts.

## 4. Scoring definitions (PROPOSED — unresolved items marked ⚠)
- **Parsing (strict):** raw text must be `json.loads`-able to a dict. Leading/trailing whitespace allowed. Markdown fences or surrounding prose ⇒ counted **invalid** in the strict view. ⚠ A separate "recovered" view (extract first `{...}`) may be reported, labelled as repaired, never as valid-JSON rate.
- **Schema valid:** parsed dict with exactly the six keys; intent/sentiment in label sets; order_id/product_name/city str|null; amount_inr int/float (not bool/str)|null.
- **Invalid JSON / non-dict:** all six fields count as wrong (predicted = missing).
- **Missing key / extra key:** missing key = wrong for that field; extra keys ignored for field scoring but make schema-invalid.
- **Normalization before compare:** strings: Unicode NFKC, strip, collapse whitespace, case-insensitive; ⚠ product_name: no stemming (exact after normalization) as headline, optional lenient view; order_id: case-insensitive, whitespace stripped, otherwise exact; amount: numeric equality with tolerance 1e-6 (₹450 == 450.0); numeric string for amount = wrong type ⇒ wrong.
- **Per-field correctness:** pred == gold after normalization (null==null is correct).
- **Field F1 (proposed headline):** micro-averaged over the *entity-bearing fields* is ambiguous; ⚠ propose: treat each of 6 fields on each record as one prediction. Per-field: TP = non-null gold and pred equal; FP = non-null pred not equal to gold (wrong value or gold null); FN = non-null gold not correctly predicted. Null-gold & null-pred = TN (excluded from P/R). For categorical fields (intent, sentiment) every record is non-null so accuracy-like. **Field F1 = micro-average of TP/FP/FN over all six fields and all records.** Also report macro over fields and per-field F1. Alternative (simple per-field accuracy mean) reported as diagnostic. This definition must be approved (AMB-03).
- **Exact match:** all six normalized fields equal gold; invalid JSON ⇒ not a match.
- **Hallucination:** pred non-null (order_id/product_name/city) whose normalized value is not a substring/fuzzy-supported by the input; amount not present as a number in input.

## 5. Procedure (commands to be finalized in Phase 04)
`python scripts/evaluate.py --model <base|adapter> --data data/test.jsonl --out artifacts/<run>/` produces `raw_predictions.jsonl`, `metrics.json`, `metadata.json` (model revision, dtype/quant, decoding, git commit, data SHA-256, library versions). A separate `metrics` step recomputes from raw predictions so metrics are reproducible without a GPU.

## 6. Model selection discipline
Checkpoint/hyperparameter choices use **validation only**. Test evaluated once per final model (baseline once; final fine-tuned once), plus not-for-selection reruns only for reproducibility checking. Any additional test run must be disclosed.

## 7. Internal aspirational targets (not requirements)
Valid JSON ≥98%, schema validity ≥97%, field F1 ≥92%, exact match ≥80%, intent macro-F1 ≥90%, sentiment macro-F1 ≥85%. Report actuals regardless.

## 8. Error analysis (R34)
Select five **genuine** failures from raw test predictions by a documented, non-cherry-picked rule (e.g. stratified: one per error type), include id/input/gold/pred/explanation; explanations must be derived from the actual input, not invented.

## 10. Phase 04 implemented definitions (supersede the "proposed" wording in §4; final approval = Phase 04 user gate)
Code: `evaluation/metrics.py` (formulas in its module docstring), `src/parsing.py`, `scripts/evaluate.py`. **Strict scoring is the primary/headline view; normalized and recovered views are reported separately and never replace it.**

**Denominator.** Always N = all records of the split. Malformed output, empty output and generation errors stay in the denominator (never excluded).

**Parse levels (per record).** (1) *raw valid JSON*: trimmed text parses as a JSON object (no code-fence/prose stripping; NaN/Infinity and duplicate keys rejected). (2) *schema-valid*: additionally exactly the six keys, correct types/labels per `ExtractionOutput` (strict). (3) otherwise invalid/incomplete (`invalid_json`, `json_not_object`, `json_object_schema_invalid`, `empty`). Raw responses are stored verbatim; nothing is silently repaired.

**Strict field equality.** Strings: exact (case, whitespace, Unicode form). `amount_inr`: numeric equality (450 = 450.0); a string, bool or non-finite is wrong. null = null is correct; null vs value (either way) is wrong. A missing key/unparsable response is wrong for every field, and counts as FN (gold non-null) but never as a FP (no value was predicted).
**Normalized (secondary):** NFKC, trim, collapse whitespace, casefold for strings; amount tolerance 1e-6. **Recovered (secondary):** `recover_json` (strip a ```json fence, or take the first JSON object from surrounding prose) then normalized scoring; reports `n_repaired`.

| Metric | Definition |
|---|---|
| valid_json_rate | #raw valid JSON objects / N |
| schema_valid_rate | #schema-valid / N |
| exact_match (record) | schema-valid and all six fields strictly equal gold / N (normalized view: all six equal after normalization) |
| field_f1_micro (**assignment "field-level F1"**) | TP, FP, FN summed over all six fields × all records; F1 = 2TP/(2TP+FP+FN). TP = non-null gold predicted correctly; FP = non-null prediction that is wrong or where gold is null; FN = non-null gold not correctly predicted; null/null excluded |
| per_field precision/recall/F1/accuracy | same counts per field; accuracy counts null = null as correct |
| field_f1_macro_over_fields | mean of the six per-field F1 |
| intent / sentiment macro-F1 | mean over gold labels with support > 0 of one-vs-rest F1 from the confusion matrix; an out-of-set/missing prediction is column `<invalid_or_missing>` (hurts recall, adds no false positive for a real label) |
| confusion matrices | gold rows × predicted columns (+ `<invalid_or_missing>`) |
| null_vs_nonnull (4 entity fields) | gold-null: predicted-null / false-value / missing; gold-non-null: correct / wrong value / false-null / missing; null_accuracy, nonnull_accuracy |
| by_language | all headline metrics on english vs hinglish subsets; language comes from `data/metadata/*.meta.jsonl` **at scoring time only** (never at inference) |
| ungrounded_entity_predictions | diagnostic: non-null entity values not found in the input (amount: numeric token incl. k/lakh); not a score |

**Artifacts** per split in `artifacts/baseline/<split>/`: `raw_predictions.jsonl` (id, raw_response, token counts, finish_reason ∈ eos/max_new_tokens/error), `parsed_predictions.jsonl`, `metrics.json` (headline + strict/normalized/recovered), `per_field_metrics.json`, `confusion_matrices.json`, `failed_predictions.jsonl` (not schema-valid or generation error; includes gold, for post-hoc analysis only), `run_config.json` (config, CLI, prompt version+SHA-256, data SHA-256, git commit, model repo/revision/resolved commit, dtype, device, library versions, chat-template SHA-256).
**Guards.** Dataset SHA-256 is checked against `data/DATASET_MANIFEST.json` before any run (exit 3 on mismatch; `--allow-unfrozen` is recorded). The test split requires `--confirm-test` and every test generation run is appended to `artifacts/test_run_log.jsonl` (§6). Prompt/generation settings may be tuned on **validation only**; once the validation baseline is accepted, they are frozen for baseline and fine-tuned runs. `--limit` runs are flagged `partial_run`.
**Resume safety.** `run_fingerprint.json` pins model/revision/adapter/dtype/device/prompt/split hash/generation settings; resume or `--rescore` under different settings is refused. **Generation diagnostics** (`metrics.json → generation_diagnostics`): EOS vs `max_new_tokens` counts/rates, truncated-but-valid, EOS-but-invalid, new-token mean/max.
**Not yet measured.** No baseline number exists; all values come from the Colab run (task 04.14).

### Colab commands (task 04.12)
```
!git clone https://github.com/AbhiKesarwani/Digital-Darwin-Home-Assignment.git && cd Digital-Darwin-Home-Assignment/section_b
!pip install -q -r requirements.txt            # candidate pins are provisional; record `pip freeze` in the notebook output
!python scripts/evaluate.py --config configs/baseline.yaml --check-only        # dataset hashes + prompt hash
!python scripts/evaluate.py --config configs/baseline.yaml --split validation --limit 16   # tiny smoke run
!python scripts/evaluate.py --config configs/baseline.yaml --split validation              # full validation baseline
!python scripts/evaluate.py --config configs/baseline.yaml --split test --confirm-test     # ONCE, after validation settings are final
!python scripts/evaluate.py --config configs/baseline.yaml --rescore                       # recompute metrics from raw predictions
```
If the repo is not yet pushed (GitHub sync deferred), upload the `section_b` folder to Drive/Colab instead. Interrupted runs resume automatically (raw predictions are appended per batch); delete `artifacts/baseline/<split>/` for a clean run. Then copy `artifacts/baseline/` back to the repo.
