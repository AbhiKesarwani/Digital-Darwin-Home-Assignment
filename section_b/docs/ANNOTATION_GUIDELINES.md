# ANNOTATION GUIDELINES (Phase 02 — proposed, pending user approval)

These rules define the gold `output` for every record. They are applied (a) by construction, because the scenario
fixes the labels before text is written, and (b) by the human reviewer in the Phase 03 audit, who corrects or rejects
records whose text does not support the gold labels. The assignment fixes only the label sets, the six keys,
"null for any field that is not in the message" and "amount_inr (number)". **Everything else below is our
documented interpretation (not an assignment requirement).** An evaluator may annotate edge cases differently;
generation keeps genuinely ambiguous constructions rare (see §8).

## 0. General principles
- **G-1 Grounding:** an entity value must be written in the message. Never infer, translate, complete or correct it
  (no "Bangalore" from "Koramangala", no order id from a phone number, no amount from "half the price").
- **G-2 Copy as written:** string entities are copied from the message as they appear (original casing and
  spelling; surrounding punctuation and a leading `#` removed; internal spaces/hyphens kept).
- **G-3 One value per field:** each field holds one value; choose by the role rules below. Never output lists.
- **G-4 intent and sentiment are never null:** every message has an intent (fallback `other`) and a sentiment
  (fallback `neutral`). Null applies to the four entity fields only.

## 1. intent — "what does the customer need from support, about which problem?"
Pick the label of the **primary** problem/request.

| label | use when | NOT this label when |
|---|---|---|
| late_delivery | the order (or the whole package) has not arrived by the promised time; stuck tracking; repeated rescheduling; "out for delivery" that never came; whole order marked delivered but never received | an item is missing from a package that did arrive (missing_item) |
| missing_item | a package arrived but an ordered product, unit or included accessory is absent; empty box | the entire order never arrived (late_delivery) |
| damaged_item | the product arrived broken, leaking, spoiled/expired, torn/stained, tampered, or defective (does not work) on arrival | it works but is a different product/size (wrong_item) |
| wrong_item | a different product, variant, brand, size, colour or someone else's order was delivered | the right product is damaged (damaged_item) |
| refund_status | asking where/when a refund **already initiated or promised** will arrive; partial refund received | money was debited for an order that failed to be placed (payment_issue) |
| payment_issue | failed/declined payment, money debited without a placed order, double charge, overcharge, COD/wallet/EMI problems | asking about a refund after a return (refund_status) |
| cancel_order | the customer asks to cancel, cannot cancel, or a cancellation was not processed | the customer only complains about delay without asking to cancel (late_delivery) |
| other | anything else: address change, invoice, product questions, delivery-agent feedback, praise, account/offer queries, return-pickup scheduling | — |

Rules:
- **I-1 Problem over remedy:** a requested remedy (refund, replacement, exchange) does not change the intent:
  "jar arrived broken, please refund" → `damaged_item`. `refund_status` is only for the status of an existing refund.
- **I-2 Explicit cancellation wins:** if the customer explicitly asks to cancel an order, label `cancel_order`
  even when the reason is a delay ("it's 5 days late, cancel it" → `cancel_order`).
  Counterexample: "5 days late, where is it?" → `late_delivery`.
- **I-3 Failed payment wins over refund wording:** "money debited but order not placed, when will I get it back?"
  → `payment_issue` (the failed transaction is the problem; no refund was ever initiated).
- **I-4 Several problems:** choose the problem the message is mainly about (most attention / the explicit request).
  Generation only adds a second problem as a brief, clearly minor remark. If two problems are truly equal the
  record is ambiguous and should be rejected in the audit (not guessed).
- **I-5 Whole order "delivered" but never received** → `late_delivery` (order not received);
  **package arrived but empty** → `missing_item`. (Hard boundaries; kept at ≤10% of their intents.)
- **I-6 Spoiled/expired/defective on arrival** → `damaged_item`.
- **I-7** Praise with no request, or a question unrelated to an order problem → `other`.

## 2. sentiment — the customer's overall stance in this message
- **negative:** clear dissatisfaction: frustration, anger, disappointment, sarcasm, threats to leave, or polite
  but explicit dissatisfaction ("I am disappointed", "this is not acceptable", "bahut pareshan hoon").
- **neutral:** a factual report or request without evaluative/emotional language, even if it describes a problem
  ("the jar arrived cracked, please send a replacement" → neutral).
- **positive:** the message is predominantly appreciative (praise, thanks that go beyond a closing "thanks").
- **S-1 Mixed:** praise + complaint → the stance that dominates; a complaint with clear dissatisfaction → negative
  even if it opens with praise. Positive only when the issue is minor and the message is mainly appreciative.
- **S-2 Sarcasm** ("great service, really") → negative.
- **S-3 Courtesy words** ("please", "thank you" as a sign-off) do not make a message positive.
- **S-4 Negated emotion** ("I'm not angry, just checking") → neutral if nothing else expresses dissatisfaction.

## 3. order_id
- **O-1** The identifier of the order the message is about, copied as written (e.g. `OD529938811221`,
  `ORD-924244`, `ord41908`, `121-0939606-4208088`). A leading `#` is not part of the value (`#4471920` → `4471920`).
- **O-2** Not an order id: phone numbers, UPI/transaction/UTR/refund/ticket ids, tracking/AWB numbers, pin codes,
  prices, dates.
- **O-3** Several order ids: the one the complaint is about; an older/previous order mentioned for context is a
  distractor. Example: "order ORD-924244 is missing the jar set; last month order 33374215 had the same issue" → `ORD-924244`.

## 4. product_name
- **P-1** The product the complaint/request is about, copied as written, with brand/model if contiguous
  (`boAt Airdopes 141`, `Amul butter`, `basmati rice`).
- **P-2** Exclude quantity, size/weight and packaging words: "2 packets of Amul butter" → `Amul butter`;
  "basmati rice ka packet" → `basmati rice`.
- **P-3 wrong_item:** the product that was **ordered** (expected), not the one received:
  "ordered baby wipes, got kitchen sponges" → `baby wipes`. If only the received product is named → null.
- **P-4** Other products in the same order that have no problem are distractors.
- **P-5** Generic references ("my order", "the item", "parcel", "saman") → null.
- **P-6** Whole-order complaints naming several products equally → the first-named product (generation avoids this).

## 5. city
- **C-1** The customer's/delivery city, copied as written (`Bengaluru` and `Bangalore` are both valid as written).
- **C-2** Not the city: warehouse/origin ("shipped from Delhi"), transit hubs, a relative's city, travel mentions.
  If only such a city is mentioned → null. **Correction (Phase 07 follow-up):** this case *does* occur in the frozen data — the
  generator's `only_other_city` edge tag marks 32 records (26 train, 4 validation, 2 test), all labelled `city: null`. It is a
  genuinely ambiguous construction (a city named only as where the customer travelled / a relative lives can also be where the
  parcel was delivered; see test-00175, where the model extracted the city). The labels were kept as frozen; the dataset and its
  SHA-256 manifest were not changed.
- **C-3** Localities, states, pin codes, landmarks are not cities ("Koramangala", "Maharashtra" → null).

## 6. amount_inr
- **A-1** The money amount the complaint is about: the amount paid for the product/order at issue, the pending
  refund amount (`refund_status`), or the amount debited/charged (`payment_issue`); the order value for `other`.
- **A-2 Not the amount:** delivery fees, coupon discounts, cashback, wallet balances, prices of other items — unless
  that charge itself is the complaint (e.g. "charged a ₹40 fee that should be free" → 40, `payment_issue`).
- **A-3 Normalization:** remove currency marks/words (₹, Rs, Rs., INR, rupees, rupaye, /-) and grouping commas
  (Western 125,000 or Indian 1,25,000); keep decimals (`Rs. 1,299.50` → 1299.5); `2.5k` → 2500, `1.2 lakh` → 120000.
  Output a JSON number: an integer when there is no fractional part (450, not 450.0 or "450").
- **A-4** Quantities, dates, times, ratings, percentages, order-id digits are never amounts.
- **A-5 Missing accessory / part (resolved 2026-12-10, SEMANTIC_AUDIT F7):** `product_name` is the main product the
  accessory belongs to, so the amount is the price paid for that product, order or bundle — never the accessory's own
  separately stated price. Records where the text gave the accessory's own price were rewritten (train-00037, 00295,
  00384, 00618, 00645, 00970, 01011, 01063, 01273; validation-00110; test-00106). If a message names only a missing
  *item* of a multi-item order (`multi_item_one_missing`), the missing item's price is the target (that item is the product).

## 7. Missing information
Any entity not written in the message → `null`. Ambiguous spans that fail a rule above → `null` rather than a guess.

## 8. Edge cases deliberately generated (with gold behaviour)
| edge case (`edge` key) | rate | gold behaviour |
|---|---|---|
| distractor_amount | 25% of amount-present | A-2: keep the target amount |
| second_order_id | 6% of id-present | O-3 |
| distractor_city | 10% of city-present | C-2: keep the delivery city |
| extra_product | 15% of product-present | P-4 |
| received_instead (wrong_item) | 70% of eligible | P-3: ordered product |
| secondary_issue | 8% | I-4: main problem |
| mixed_tone / sarcasm | 8% / 6% of negatives | S-1 / S-2 |
| number_noise (dates, quantities) | 35% | A-4 |
| hard-boundary subtypes | ~10–30% within affected intents | I-2, I-3, I-5 |
Constructions we judged too ambiguous to label reliably (two equal problems; several equal products) are **not generated**.
The third such construction (only a non-delivery city) was *not* fully excluded: 32 frozen records (26/4/2) contain it, labelled
`city: null` per C-2 (see section 5).

## 9. Language
- **L-1** Hinglish = Hindi in Roman script mixed with English (light/medium/heavy). Devanagari is not used in our data.
- **L-2** "About 40% Hinglish" is implemented as 40% of records per split and per intent (AMB-01 interpretation).
- **L-3** Word count = whitespace-separated tokens, identical for English and Romanized Hindi; 30 ≤ words ≤ 120.
