# Phase 03 semantic audit report (2026-12-10)

**Three kinds of evidence are kept apart in this project.**
1. *Automated checks* — deterministic scripts (`validate_dataset.py`, `deduplicate_dataset.py`, `semantic_audit_support.py checks`).
2. *LLM-assisted semantic review* — **this report**: Claude Code (claude-sonnet-5-5) read the flagged records and a stratified sample. It is the same model family that wrote the messages, so it is **not independent** and **not human review**.
3. *Human review* — the 121-record sheet `data/audit/manual_audit_sheet.csv`. **Not done. Every decision cell is blank.**

Reproduce: `python scripts/semantic_audit_support.py --profile final checks` (writes `data/audit/semantic_audit_automated.json`) and `... flagged`.

## 1. What was read
* All 184 records carrying at least one heuristic warning (188 warnings; 26 of them language-marker disagreements), each read in full with its gold labels.
* 35 random unflagged records (7 each from refund_status, payment_issue, cancel_order, other, late_delivery; seed 7), spanning all three splits, both languages and all sentiments.
* Targeted scans over the whole dataset: neutral-labelled records containing explicit negative emotion; English-target records containing Hindi marker words; self-correction / meta text; negative records with no explicit emotion word; positive records without a positive cue.
* **Not read:** the ~1,800 other records. This is a sample-based review, not a full read.

## 2. Findings
| # | Severity | Records | Finding | Verdict | Action |
|---|---|---|---|---|---|
| F1 | **High** | 26 (train 21, val 3, test 2; list in `data/audit/_fixlist.json`) | Message language disagreed with the scenario's target language: 25 English-target records were written in Hinglish, 1 Hinglish-target (train-00966) was written in English. Labels were fine; the 60/40 language split was **not** supported by the text. Includes test-00011, which contained a pasted self-correction ("no sorry, in english:"). | Genuine defect (my generation slip) | Rewrote the message in the target language, same facts/entities; re-ingested |
| F2 | High | train-01473 | Self-correction fragment "ke liye... sorry, in English:" inside an English message | Genuine | Rewritten |
| F3 | Medium | train-01178, train-01255 | Stray Hindi words in English messages ("mera refund of…", "₹ nahi, Rs.600/-") | Genuine | Rewritten |
| F4 | Medium | train-00342, 00368, 00875, 00887, 00961, 01028, 01174, test-00196 | Sentiment label `neutral` but text says "mujhe bura laga", "dukh hai", "I am disappointed" | Genuine label/text conflict | Removed only the negative-emotion phrase; labels unchanged (test-00196 was my own regeneration slip) |
| F5 | Info | 187 cue-word warnings | "no <intent> cue word" etc. Read all: the cue lexicon misses natural wording ("nahi aaya", "box khula", "kaam nahi kar raha", "expiry nikal chuki"). Neutral+neg-cue flags are negations ("pareshan nahi hoon", "not angry") | Heuristic false positives; **no label error found beyond F4** | None |
| F6 | Medium | train-00364, 00369, 00552, 01072, 01393, 00235 | Positive sentiment with a real complaint (appreciative opening + minor problem). Consistent with the design "positive tone, problem still primary intent" but a reviewer may label neutral | Judgement call | Left; flagged for human review |
| F7 | Medium | test-00106, train-00037, 01011, 01028, 01352 | Accessory-missing records: product = the main ordered item, amount is sometimes the accessory price (test-00106, train-00037) and sometimes the whole order value (01028, 01352) | Convention inconsistency risk (RK-33) | Left; flagged for human review; if the human audit finds it systematic, decide a rule in Phase 03 freeze |
| F8 | Low | 137 negative-labelled records | Negative sentiment is implicit (no explicit emotion word), e.g. train-00010, 00022, 00065. Polite-but-unhappy complaints | Judgement call | Left |
| F9 | Low | train | Repetitive phrasing in train (counts of normalised phrases over 1,600): "hello i am" 34, "i am fed up with" 28, "mujhe bahut bura laga kyunki" 24, "mujhe bahut gussa aa raha" 23, "dhanyavaad aapki madad ke liye" 19, "i am politely disappointed" 18, "please check and" 27 | Real but mild (≈1–2% each) | Left; listed as limitation |
| F10 | Low | Hinglish | Hindi vocabulary is limited and code-mixing is formulaic; Devanagari absent by design; spelling is consistently Roman-script | Limitation | Documented |

Not found: entity-grounding failures (0 order_id/product/city strings absent from text), Devanagari (0), label/metadata leakage, wrong amount parse in the records read, unsupported entities.

## 3. Corrections actually made (37 records, 0 labels changed)
Only message text changed, in all cases by re-ingesting a new attempt (append-only log; latest accepted wins). Gold labels are identical to before. Generator label: `claude-code/claude-sonnet-5-5 (direct generation; semantic-audit correction)`. Old text stays in `data/raw/generated.jsonl` and the raw files.
* F1: 26 records · F2+F3: 3 records (train-01178, 01255, 01473) · F4: 8 records. Batches `semfix_train_01`, `semfix_validation_01`, `semfix_test_01`, `semfix_train2_01` (34 + 3 = 37 ingested; train-00966 and test-00196 are Hinglish rewrites, the rest English or neutral-tone edits).
* Justification: each was a violation of the approved spec (language target / mood), not a stylistic preference.

## 4. Re-run results after corrections (automated)
* `build_splits`: 0 problems. `validate_dataset`: exit 0, 0 errors, 188 heuristic warnings (language-marker disagreements 0; cue flags 188, all reviewed as above).
* `deduplicate_dataset`: 0 exact, 0 near-high, 0 near-review, 0 blocklist hits, 0 cross-split.
* Scenario-family isolation re-run on the assembled dataset (family_id and (intent, subtype, product)): 1,655 families, 0 in more than one split. 40 (intent, subtype, product) keys appear in more than one split — all have `product=None` (no product to leak; family ids differ).
* Language supported by text (marker heuristic on the actual messages): train 960 English / 640 Hinglish, validation 144 / 96, test 144 / 96 — **target and text agree for all 2,080**. Every Hinglish record contains ≥8 Hindi marker tokens; English records contain ≤1 (the 12 with one are English words that collide with the marker list, e.g. "se" in an order id, "na"; checked).
* Provenance: log 2,227 entries = 2,118 accepted + 109 rejected. 2,080 scenarios have a latest-accepted entry (1600/240/240); 38 earlier accepted entries are superseded (37 audit corrections + 1 probe-batch regeneration). Dataset text equals the latest accepted log text for 2,080/2,080. No accepted scenario missing from the dataset and vice versa. All 109 rejected attempts were regenerated; 0 scenarios were rejected twice.
* Word counts: 30–120 everywhere (train mean 59.4, validation 58.0, test 55.6).
* `pytest tests -q`: 78 passed (one test added for `semantic_audit_support.flags`). `ruff --select F,E9`: clean.

## 4b. Follow-up decisions (2026-12-10, after provisional acceptance)
* **F7 resolved** by guideline A-5 (missing accessory → amount of the main product/order/bundle). Eleven messages whose text gave the accessory's own price were rewritten (train-00037, 00295, 00384, 00618, 00645, 00970, 01011, 01063, 01273; validation-00110; test-00106); gold labels unchanged; re-ingested via `semfix_f7_*`. Records already stating the order/bundle price were left. Total post-generation text corrections: **48 records, 0 label changes**.
* **F6, F8, F9 retained** by decision (positive complaints, implicit negatives, phrase repetition are acceptable diversity).
* Post-change automated results: validate exit 0 (0 errors), dedup 0, `pytest` and `ruff` clean (see PROGRESS).

## 5. What remains for a human
Use the review page (`data/audit/review_ui.html`, see README) to independently label the 121 audited records. Do not treat this report as a substitute — the labels were produced and reviewed by the same model family.
