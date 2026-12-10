# Phase 03 human audit report (final)

## 1. What this audit is — and is not
* **AI-assisted human verification of a 121-record stratified sample.** For each record the reviewer saw the message, the original generation-time labels, and AI-suggested annotations (written by Claude Code from the message text before the labels were consulted; `data/audit/ai_suggestions.json`). The reviewer then pressed *Verified* (confirm the suggestion) or edited the six fields (`review_ui.html`, v2).
* It is **not independent human annotation from scratch** (the reviewer was shown candidate labels, which biases toward acceptance), **not a review of all 2,080 records** (1,959 are unaudited), and has a **single reviewer**.
* The acceptance rate below is **label agreement on the sample, not model accuracy**; it says nothing about how a fine-tuned model will score.

## 2. Methodology
Sample: `prepare_manual_audit.py sample --profile final --n 120` → 121 rows (stratified: every split × intent ≥5, both languages, hard-boundary subtypes and edge cases). 40 train / 41 validation / 40 test; 49 English / 72 Hinglish (scenario language). Review: `data/audit/review_ui.html` → exported `data/audit/manual_audit_sheet.csv`. Reviewer metadata: Abhinav Kesarwani, 2026-12-10, on all 121 rows. Integration: `prepare_manual_audit.py summarize` → `overrides.jsonl` → `build_splits.py --overrides … --exclude …`.

## 3. Verification of the exported sheet (automated, by Claude Code)
* Same 121 record ids in the same order as a regenerated blank sample; message, split, language, edge_cases and all `expected_*` columns are byte-identical to the original → the reviewer changed only `reviewed_*`, decision, category, reviewer, date and notes.
* Column set equals the schema; no blank `reviewed_*`; every `accept` row has `reviewed_* == expected_*`; 121/121 rows have reviewer and date.
* `summarize` exit 0, 0 problems, `meets_assignment_100_rows: true`.

## 4. Results (actual)
| | n | rate |
|---|---|---|
| accept (original label confirmed) | 108 | 89.3 % |
| correct | 13 | 10.7 % |
| reject | 0 | 0 % |
| `reviewed_*` obtained by *Verified* on the AI suggestion | 105 | 86.8 % |
| `reviewed_*` obtained by manual edit | 16 | 13.3 % (13 corrections + 3 edits that restored the original label) |

Field-level disagreement between the final reviewed value and the original: sentiment 11/121, city 1, amount 1, intent 0, order_id 0, product_name 0. Error categories on the 13 corrections: `sentiment_wrong` 11, `city_wrong` 1, `amount_wrong` 1. (Two accept rows, A036 and A081, carry category `sentiment_wrong`: there the AI suggestion differed from the original and the reviewer kept the original.)
Reviewer vs AI: of 15 records where the AI suggestion differed from the original, the reviewer sided with the AI on 12 and with the original on 3 (A033, A036, A081); A008 (neutral→positive) was a reviewer-only change.

## 5. The 13 corrections (all applied, labels only; message text untouched)
Log with before/after values: `data/audit/human_corrections_log.json`; provenance in `data/metadata/*.meta.jsonl` (`override` field) and `overrides.jsonl`.
| Audit | Record | Change |
|---|---|---|
| A050 | train-00116 | sentiment negative → neutral |
| A101 | train-00283 | negative → positive |
| A027 | train-00763 | negative → neutral |
| A044 | train-00954 | negative → neutral |
| A064 | train-01465 | negative → neutral |
| A051 | validation-00049 | negative → neutral |
| A114 | validation-00052 | amount 679 → null (missing add-on price, guideline A-5) |
| A002 | validation-00082 | positive → neutral |
| A091 | test-00036 | neutral → negative |
| A104 | test-00047 | city Akola → null (Akola only a tracking location, C-2) |
| A008 | test-00131 | neutral → positive |
| A092 | test-00182 | negative → positive |
| A052 | test-00237 | neutral → negative |

## 6. Recurring patterns
1. **Sentiment is the dominant weakness (11/13).** Labels came from the scenario's intended mood; the LLM-written message sometimes drifted from it. Sub-patterns: polite/factual complaint labelled negative (5, → neutral); appreciative opening + complaint labelled negative (2, → positive); neutral label on a message with negative tone ("!!!", "galat hai") (2, → negative); positive/neutral boundary (2).
   In the sample: 7/70 negative, 3/36 neutral, 1/15 positive labels were changed (≈ 9.1 % overall, Wilson 95 % interval ≈ 5–16 %).
2. **Entity-role slips (2/13):** a transit-hub city taken as delivery city (A104) and an add-on's price taken as the amount (A114) — both previously identified as guideline-edge cases.
Intent and order_id/product_name were never wrong in the sample (0/121 each).

## 7. Similar errors in unaudited records (checked, NOT changed)
Only the 13 human-verified corrections were applied; nothing else was altered.
* **Sentiment:** extrapolating 5–16 % to the 1,959 unaudited records suggests roughly 100–300 disputable sentiment labels. Heuristic candidate counts among unaudited records: 49 negative-labelled messages with praise and no explicit emotion word; 167 negative-labelled with no explicit emotion; 48 neutral-labelled with explicit negative-emotion words (heuristic, includes false positives).
* **Transit-hub city:** two unaudited candidates found by reading the 28 `stuck_in_transit` records with a city: **train-00872** ("stuck at the same hub in Amritsar") and **train-01430** ("not moved from New Delhi hub"). Not verified by the reviewer, so left as is.
* **Add-on/accessory amount:** the F7 rewrite already handled 11 records; 23 missing-item records with accessory-like words and an amount remain unaudited and were not exhaustively re-read.
Consequence: sentiment gold labels carry boundary noise (test-split sentiment especially for neutral vs negative) and should be interpreted as such in Phase 07 error analysis. A second reviewer or a full sentiment re-read would be the remedy; it was out of scope.

## 8. Final automated results (after corrections)
Split sizes 1600/240/240; `validate_dataset.py` exit 0, 0 errors (188 advisory warnings, 0 language disagreements); dedup 0 exact / 0 near / 0 cross-split; 1,655 scenario families, 0 in more than one split (40 product-less keys shared, harmless); entity strings missing from text 0; language from text 960/640, 144/96, 144/96; `pytest` 81 passed; `ruff` clean. Hashes: `data/DATASET_MANIFEST.json`.
