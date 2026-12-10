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

BATCH: semfix_test_01
SCENARIOS (3):
{"scenario_id": "ddb-test-00011", "situation": "The product was returned/picked up but the refund has not been credited yet.", "overall_mood": "NEGATIVE (annoyed)", "language": "English (no Hindi words)", "words": "30-55", "style": "neutral social media post, typos: heavy, punctuation: standard, no greeting", "include_exactly": {"order number": "DQ9-6135-QA", "product (the one this message is about)": "steel water bottle", "customer's city (delivery location)": "Chennai"}, "do_not_mention": ["any money amount or price"]}
{"scenario_id": "ddb-test-00196", "situation": "The product was returned/picked up but the refund has not been credited yet.", "overall_mood": "NEUTRAL (neutral, just reporting)", "language": "Hinglish, LIGHT code-mixing: mostly English sentences with a few Romanized Hindi words/phrases", "words": "30-55", "style": "neutral support form, typos: light, punctuation: standard, opens with a greeting", "include_exactly": {"order number": "EU4969430", "money amount": "Rs. 1799  <- the refund amount that is pending"}, "do_not_mention": ["the product's name (refer to it vaguely, e.g. 'my order', 'the item', 'parcel', 'saman')", "any city, town or state name"], "also": ["Also mention order LT3140171 as a previous complaint/order mentioned for context."]}
{"scenario_id": "ddb-test-00240", "situation": "Only part of the expected refund amount was credited.", "overall_mood": "NEGATIVE (disappointed)", "language": "English (no Hindi words)", "words": "56-85", "style": "neutral chat message, typos: heavy, punctuation: standard, opens with a greeting", "include_exactly": {"order number": "HN1135749", "money amount": "₹279  <- the refund amount that is pending"}, "do_not_mention": ["the product's name (refer to it vaguely, e.g. 'my order', 'the item', 'parcel', 'saman')", "any city, town or state name"]}
