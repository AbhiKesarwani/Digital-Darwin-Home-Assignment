# DATASET SPEC — PRELIMINARY

**Status: preliminary (Phase 00).** Detailed annotation guidelines, scenario schema and prompts are **PENDING Phase 02**. Nothing below is final unless marked ASG.

## 1. Assignment requirements (ASG)
- Own original dataset; LLM-synthesized text allowed.
- JSONL, one row per line: `{"id": "...", "input": "<text>", "output": {...}}`.
- Output has exactly: intent, sentiment, order_id, product_name, city, amount_inr.
- Labels: intent ∈ {late_delivery, missing_item, damaged_item, wrong_item, refund_status, payment_issue, cancel_order, other}; sentiment ∈ {positive, neutral, negative}; absent → null; amount_inr numeric.
- Input 30–120 words, ~40% Hinglish.
- Minimums: ≥1,500 train, ≥200 val, ≥200 test. ≥100 rows checked by hand; README explains creation. All data on GitHub (`section_b/data/`).

## 2. Proposed targets (P-03..P-07)
| Split | Total | per intent | English | Hinglish |
|---|---|---|---|---|
| train | 1600 | 200 | 960 | 640 |
| validation | 240 | 30 | 144 | 96 |
| test | 240 | 30 | 144 | 96 |
Total 2080 accepted; over-generate (suggest +15–20%) to cover rejections.
Sentiment ≈ 60% negative / 30% neutral / 10% positive (do not force implausible pairs, e.g. positive+damaged_item is rare, but "polite/appreciative while reporting issue" is realistic).

## 3. Diversity dimensions to cover (PRM §10)
Formal/informal register; natural English; Roman-script Hinglish; varied code-mixing patterns; short/medium/long (30–120 words); polite/frustrated/neutral/appreciative tone; direct and indirect intent; varied order-ID formats; diverse grocery products; diverse (incl. smaller) Indian cities; integer and decimal amounts; currency forms (Rs., ₹, INR, "rupees", "rs450"); missing fields incl. several at once; distractor numbers; dates and quantities; multiple products/amounts/IDs/cities; occasional spelling errors; ambiguous complaints; hard intent boundaries (e.g. refund_status vs payment_issue vs cancel_order).

## 4. Leakage prevention (proposed)
Assign scenario families to splits **before** text generation; no paraphrase of a scenario across splits. Checks: exact dup, normalized dup, lexical near-dup (RapidFuzz), cross-split entity-combination overlap, scenario-family isolation, manual review, dataset fingerprints (SHA-256). Test frozen post Phase 03.
Also consider hidden-set shift: the evaluator's data is from a different generator; avoid over-templated style (single LLM = single style is a risk, R03/R04 in risk register). Mitigate with varied generation prompts/personas.

## 5. Annotation rules — **TO BE DEFINED IN PHASE 02** (open topics)
Multiple intents (primary-intent precedence) · multiple amounts (which is "the" amount) · multiple products · multiple order IDs · multiple cities (delivery city vs other mention) · mixed sentiment · implicit sentiment · missing information · entity normalization (case, spelling variants, product name lemma/number, quantity in name) · numeric normalization (₹1,200 → 1200; "1.5k"?; decimals) · order-ID verbatim format · Hinglish word counting and the 40% definition (AMB-01).

## 6. Provisional record validation rules (for Phase 02 to confirm)
Keys exactly the six; labels in sets; `amount_inr` number|null (not bool/str, ≥0); `order_id`/`product_name`/`city` are string|null **and the string must appear (normalized) in the input** (anti-hallucination); unique ids; 30 ≤ words ≤ 120; no ground truth leakage into prompts; no cross-split duplicates.

## 7. Human inspection (≥100 rows, ASG)
Must be performed by the developer, logged in `data/audit/` (id, verdict, correction, reviewer-date). Automated or LLM review does not count and must not be reported as manual. Proposed: stratified sample across splits/intents/language; fix or reject defective rows.
