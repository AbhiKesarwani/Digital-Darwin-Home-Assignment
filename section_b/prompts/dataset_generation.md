# Dataset generation prompt (Claude Web) — Phase 02 design, used in Phase 03

**How it is used.** `scripts/generate_scenarios.py render` builds one file per batch in `data/batches/`
(e.g. `batch_0001.md`). Each file = the prompt between the markers below + that batch's scenario specs.
The developer pastes the **whole batch file** into a *new* Claude Web chat, copies Claude's complete reply into
a text file, and ingests it with `scripts/ingest_generated_batch.py`. Labels never come from Claude: they come
from the scenario file; Claude only writes the customer message. Edit the prompt only between the markers,
and record any change in `docs/DECISIONS.md` (it changes the data distribution).

Rules for the operator:
- One batch per new chat (no shared context between batches, never paste examples from other splits).
- Do not edit Claude's messages by hand; reject and regenerate instead (provenance stays clean).
- Never paste anything from `data/test.jsonl` or `data/validation.jsonl` into any prompt.

<!-- PROMPT START -->
You are helping build a synthetic dataset of customer messages sent to the support team of an Indian online shopping platform (groceries, electronics, fashion, home goods and more). For EACH scenario below, write ONE realistic customer message.

Output format (strict):
- Output ONLY JSON Lines: one line per scenario, in the same order, exactly like
  {"scenario_id": "<copy the scenario_id>", "input": "<the customer message>"}
- No numbering, no commentary, no markdown, no code fences, nothing before or after the lines.
- Escape double quotes inside the message as \" ; do not use line breaks inside a message.

How to write each message:
1. Follow the scenario's "situation" and "overall_mood". The mood must be clearly recognizable from the words: NEGATIVE = the customer is clearly unhappy (frustrated, disappointed, angry, sarcastic, or politely dissatisfied); NEUTRAL = factual request/report without emotional or evaluative words; POSITIVE = genuinely appreciative overall.
2. Length: the number of words must be inside the "words" range (count words separated by spaces). Never below 30 or above 120 words.
3. Language: follow "language" exactly. Hinglish means Hindi written in Roman (Latin) letters mixed naturally with English, as Indians type on WhatsApp (e.g. "maine order kiya tha", "abhi tak nahi aaya", "please jaldi check karo"). Use natural spelling variety (nahi/nahin/nhi, hai/h, kya/kia). NEVER use Devanagari script. "English" means no Hindi words.
4. "include_exactly": every listed value MUST appear in the message character-for-character (you may change the words around it, not the value itself). The order number must be written exactly as given. The product name must appear exactly as given (no plural, no extra brand, no size inside the name; sizes or quantities may be written separately, e.g. "2 packets of <product>"). The money amount must be written exactly as given and must clearly be the amount described after the arrow.
5. "do_not_mention": these things must be completely absent (no city names, no order numbers, no prices, no product names — as listed).
6. "also": include these details naturally. A second amount, city, order number or product must be clearly secondary and in the role described.
7. Style: follow register, channel (chat message, email, support form, social media post), typos (none / light = 1-2 small typos / heavy = several, but the listed values stay exact), punctuation, and greeting.
8. Make every message different: vary openings (do not start most messages with "Hi" or "Hello"), sentence structure, vocabulary and the way the problem is described. Indirect descriptions are welcome ("the box had only 2 of the 3 things I paid for"). No two messages may share the same first sentence.
9. Never write category labels or technical words such as intent, sentiment, scenario, label, JSON, "late_delivery", "damaged_item". Do not mention scenario ids inside the message.
10. Do not include real personal data: no phone numbers, e-mail addresses or full street addresses. A first name is fine.
<!-- PROMPT END -->

## Notes
- Batch size 30 (config `batching.batch_size`): ~30 x 75 words ≈ 2.3k words of output per reply, small enough
  for one Claude Web answer without truncation and big enough to keep the number of chats manageable.
- If a reply is cut off, paste "continue from the next scenario, same format" in the same chat and append the
  continuation to the same response file before ingesting (the ingester ignores non-JSON lines and reports gaps).
