# DATASET SPEC (Phase 02 — design finalized, pending user approval; full generation = Phase 03)

Status legend: **[ASG]** assignment requirement · **[DES]** our design decision (see DECISIONS.md) · **[VER-PILOT]** exercised on the 32-record pilot · **[EST]** estimate.

## 1. Record contract [ASG]
JSONL, UTF-8, one object per line, keys exactly `id`, `input`, `output`; `output` keys exactly
`intent, sentiment, order_id, product_name, city, amount_inr`. Labels: 8 intents / 3 sentiments. Absent entity → `null`.
`amount_inr`: finite JSON number ≥ 0 or null (never a string/bool). Enforced by `src/schema.py` (pydantic v2, strict,
`extra="forbid"`). intent/sentiment are never null [DES, ANNOTATION_GUIDELINES G-4]. Internal metadata/provenance lives
in `data/metadata/*.meta.jsonl`, `data/scenarios/`, `data/raw/` — never in the split files.

## 2. Sizes and distribution [DES]
| Split | Records | Hinglish | per intent | Hinglish per intent |
|---|---:|---:|---:|---:|
| train | 1600 | 640 | 200 | 80 |
| validation | 240 | 96 | 30 | 12 |
| test | 240 | 96 | 30 | 12 |
| total | 2080 | 832 | 260 | — |
Exceeds the assignment minimums (1500/200/200). Counts are **exact by construction** (largest-remainder allocation),
verified on generated (not yet realized) scenarios: train 960 EN / 640 HI, 200 per intent; val/test 144/96, 30 per intent.

**Hinglish (AMB-01 resolved operationally):** "about 40% Hinglish" = 40% of records per split *and per intent* are
Roman-script Hindi-English code-mixed; code-mixing degree varies (light 30% / medium 45% / heavy 25%). This is our
interpretation, not an unambiguous assignment definition; the alternative (40% of words in each message) is partly
covered by the medium/heavy levels.

**Sentiment** (overall 60/30/10 negative/neutral/positive; per-intent proportions keep combinations natural):
| intent | neg | neu | pos |
|---|---|---|---|
| late_delivery, missing_item, wrong_item, payment_issue | .70 | .25 | .05 |
| damaged_item | .75 | .20 | .05 |
| refund_status | .625 | .325 | .05 |
| cancel_order | .425 | .50 | .075 |
| other | .20 | .375 | .425 |
Subtypes may restrict moods (e.g. `positive_feedback` only positive) so no contradictory scenario is generated.

**Correlations we avoid:** language is allocated independently of sentiment, length and entities (exact per-intent
quotas, independent shuffles); product category is chosen from the subtype's plausible categories only (natural
dependency, e.g. "leaking" only for liquids/creams); entity presence differs by intent only where natural
(money in refund/payment complaints).

## 3. Diversity design [DES] (configs/data.yaml, configs/scenario_catalog.yaml)
- **Intents → 43 subtypes** with plain-language situations (e.g. stuck tracking, fewer units, leaking, wrong size,
  partial refund, double charge, cannot cancel in app, invoice request).
- **Products:** 11 general e-commerce categories (grocery 22%, electronics 14%, fashion 14%, home & kitchen 12%,
  mobile accessories, beauty, pharmacy, books, toys/baby, sports, appliances), 160 products, brands and generics.
- **Cities:** 104 Indian cities (10 tier-1, 42 tier-2, 52 tier-3), weighted 35/40/25; spelling variants (Bengaluru/Bangalore,
  Gurugram/Gurgaon). City names that are also common Hindi words or first names (Gaya, Sagar, Anand) were removed
  after the pilot exposed false matches.
- **Order-id formats (9):** `O7821`, `OD412983457712`, `ORD-482913`, `#4471920`, `404-7721934-5520187`,
  `7731904562`, `SM3920471`, `ord58213`, `QX7-4821-KP`; globally unique.
- **Amounts:** log-uniform within category price ranges; 15% decimals; Indian comma grouping; rare `k` notation;
  10 surface styles (`Rs. 450`, `₹1,299`, `INR 899`, `450 rupees`, `Rs.209/-`, `rs 989`, …).
- **Entity presence** (default): order_id 70%, product 75%, city 50%, amount 45% (intent-specific overrides).
- **Length buckets:** short 30–55 (30%), medium 56–85 (45%), long 86–120 (25%).
- **Style:** register (formal/neutral/informal), channel (chat/email/support form/social post), typos
  (none 55% / light 35% / heavy 10%), punctuation (standard/minimal/excessive/all lowercase), greeting 50%.
- **Edge cases:** see ANNOTATION_GUIDELINES §8.

## 4. Split isolation and leakage prevention [DES, VER-PILOT]
1. **Scenario family** = (intent, subtype, product). Each family is assigned to exactly one split by a seeded hash
   **before any text exists**; 15% of products and 15% of cities are **held out** (validation/test only) to measure
   unseen-entity generalization. Generated final scenarios (seed 20261210, current catalog): 1,644 families,
   0 shared across splits; validation 128/240 and test 149/240 scenarios use a product never used in train
   (a deliberate, strong generalization test; trade-off recorded in DECISIONS P-27). Validation/test sentiment is
   145/73/22 (60.4/30.4/9.2%) because per-intent counts of 30 are rounded.
2. Each batch prompt contains scenarios of **one split only** and **no example messages** (nothing from any split can
   act as a demonstration); one batch per new chat.
3. Exact duplicates (normalized) → deterministic error, within or across splits.
4. Lexical near-duplicates (Jaccard on word 3-shingles): ≥0.70 across splits = blocking until a human marks the pair
   distinct; 0.50–0.70 = listed for review. **Limitation:** lexical only; semantic paraphrases with different wording
   are not detected automatically — the audit and the family design are the mitigation.
5. **Blocklist:** the Phase 01 diagnostic examples and the prompt's example message may not appear (Jaccard ≥0.5 → error).
6. **Label leakage:** label names, field names, "scenario", record ids inside a message → error.
7. Test set frozen after Phase 03 approval (SHA-256 in `data/audit/`), never used for prompt/hyperparameter tuning.

## 5. Generation workflow [DES, VER-PILOT]
Seeded scenarios (`generate_scenarios.py generate`) → batch prompts (`render`, 30 per batch, single split) →
Claude Web reply per batch (copy-paste, new chat each) → `ingest_generated_batch.py` (raw reply saved verbatim,
parse, deterministic checks, append-only log) → targeted regeneration of rejected/missing ids
(`render --ids-file data/batches/regen_needed.txt --name regen_NN`) → `build_splits.py` → `validate_dataset.py`,
`deduplicate_dataset.py`, `analyze_dataset.py` → human audit (`prepare_manual_audit.py sample` / `summarize`) →
rebuild with overrides/exclusions → freeze (Phase 03).
Gold labels come from the scenario, **not from the LLM**; entity strings in the gold are the spans **as written**
in the generated text (located deterministically).

**Effort [EST]:** 2,080 scenarios / 30 = **70 batches** (54 train, 8 validation, 8 test) + regeneration batches.
≈3–4 min of operator time per batch (paste, wait, copy, save, ingest) ⇒ **≈4–5 h** of manual work, plus Claude Pro
usage limits (≈2.3k words of output per reply; the number of long replies allowed per window is not known and may
force pauses). Pilot rejection rate cannot be extrapolated (pilot texts were written in-session by Claude Code, not
Claude Web; both of its 2 rejections were checker false positives that were then fixed).

## 6. Automated checks — what they do and do not prove
| Check | Type | Where |
|---|---|---|
| keys, label sets, types, finite non-negative amount, non-empty strings, unique ids | deterministic | schema / validate |
| 30–120 words, no Devanagari, no label/metadata leakage | deterministic | ingest / validate |
| entity grounding (spans; amounts after normalization) | deterministic | ingest / validate |
| absent entities really absent (order-like tokens, catalog cities, currency amounts, the latent product) | deterministic pattern | ingest |
| sizes vs minimums/targets, intents present and balanced | deterministic | validate |
| exact duplicates; family isolation; blocklist | deterministic | validate / dedup |
| near-duplicates | lexical heuristic | dedup / validate |
| Hinglish marker score vs intended language | heuristic | ingest / validate / analyze |
| intent/sentiment cue words | heuristic | validate |
| label correctness, role correctness, naturalness, semantic paraphrase | **human judgment** | audit |
Passing all automated checks does **not** prove semantic correctness.

## 7. Manual audit [ASG ≥100 rows; DES 120]
`prepare_manual_audit.py sample --n 120`: reproducible, stratified (5 per split × intent, alternating language),
≥2 of every edge-case type and hard-boundary subtype, shuffled order. Sheet columns: record id, split, language,
edge cases, message, expected 6 fields, reviewed 6 fields, decision (accept/correct/reject), error category,
reviewer, date, notes. `summarize` counts only rows with a decision **and** reviewer + date, writes
`overrides.jsonl` / `rejected_ids.txt`, and reports agreement. The tool never fills decisions; automated checks
never count as manual review.

## 8. Pilot (Phase 02, `data/pilot/`, 32 records, NOT part of the dataset)
16/8/8 records, all 8 intents per split, English + Hinglish (light/medium/heavy), distractors, sarcasm, mixed tone,
hard boundaries. Texts were written by Claude Code (claude-opus-5-5) in-session following the batch prompts, so they
test the pipeline, not Claude Web's output quality. Results: see PROGRESS.md (Phase 02 log).

## 9. Phase 03 outcome (actual, 2026-12-10)
* Generation: direct, by Claude Code (claude-sonnet-5-5), 42 batches of ≤50 (+ probe and correction batches), `NNNNN|message` reply files in `data/raw/replies/`, provenance in `data/raw/generated.jsonl` and `data/batches/generation_manifest.json`. Labels come from seeded scenarios; entity gold strings are the spans as written.
* Counts 1600/240/240; intents 200/30/30 each; sentiment 60/30/10 (val 144/71/25, test 144/72/24); language 960/640 and 144/96 ×2 (verified on the text); unseen-product records 28.5% / 28.3% of product records (18.8% of all); 109 rejected attempts regenerated; 37 post-generation text corrections (SEMANTIC_AUDIT.md), 0 label changes.
* Known limits: lexical dedup only; repetitive phrasing in train (F9); conventions F6/F7 await human audit; LLM-assisted review is not human review.

## 10. Final audit and freeze (2026-12-10)
AI-assisted human verification of 121 stratified records: 108 accepted, 13 corrected (11 sentiment, 1 city, 1 amount), 0 rejected; corrections applied through `data/audit/overrides.jsonl` (labels only, text untouched). Final sizes 1600/240/240; sentiment now train 955/484/161 (neg/neu/pos), validation 143/73/24, test 145/69/26 as printed by `analyze_dataset.py`. Frozen: `data/DATASET_MANIFEST.json` (SHA-256 of splits, metadata and evidence); verify with `python scripts/freeze_dataset.py --profile final --verify`. Report: `docs/HUMAN_AUDIT_REPORT.md`. Acceptance rate ≠ model accuracy; unaudited records may contain label noise (RK-37).
