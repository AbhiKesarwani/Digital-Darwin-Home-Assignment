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
