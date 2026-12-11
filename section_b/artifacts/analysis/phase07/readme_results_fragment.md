| Metric (strict) | Base Qwen3-1.7B | Fine-tuned (LoRA) | Change |
|---|---|---|---|
| Valid JSON | 100.00% | 100.00% | +0.00 pts |
| Schema validity | 99.5833% | 100.00% | +0.42 pts |
| Field micro-F1 | 82.09% | 97.99% | +15.91 pts |
| Exact match | 33.33% | 91.67% | +58.33 pts |
| Intent macro-F1 | 85.24% | 97.06% | +11.82 pts |
| Sentiment macro-F1 | 52.41% | 97.00% | +44.58 pts |

| Language | n | Exact match (base) | Exact match (fine-tuned) | Field F1 (base) | Field F1 (fine-tuned) |
|---|---|---|---|---|---|
| English | 144 | 36.81% | 93.75% | 85.22% | 98.72% |
| Hinglish | 96 | 28.12% | 88.54% | 77.43% | 96.90% |

**ddb-test-00009** (english, subtype `leaking_spilled`, category `amount_distractor_selected`; base model exactly correct: no; gold ambiguity: none)

> Hello, order #38966973 for mustard oil arrived with the bottle leaking inside the carton and the other item, priced at 139.25 rupees, was fine. I paid ₹640 for the oil. The payment page was slow during checkout but that is not my complaint here, the leak is. Please send a replacement bottle in a sealed bag

  - `amount_inr`: gold `640`, predicted `139.25` (wrong value)

*Why (hypothesis from the text, not model internals):* The message states two prices: 139.25 for 'the other item' (explicitly described as fine) and 640 paid for the leaking oil. The prediction is the distractor price, so the model attached the amount to the wrong item. Guideline A-2 (prices of other items are not the amount) decides the gold.

*Gold label:* The text unambiguously ties 640 to the oil that leaked; the gold is correct.

**ddb-test-00094** (hinglish, subtype `different_product`, category `product_name_received_instead_of_ordered_and_sentiment_negated_emotion`; base model exactly correct: no; gold ambiguity: low)

> hello, order OD155470941728 mein mustard oil mangaya tha Rohtak ke liye, lekin cashew nuts aa gaye, 8 December ko mila. mujhe pata hai ki ye galti se hota hai, isliye mai pareshan nahi hu. please sahi tel bhej do aur cashew nuts wapas le jane ka tareeka bata do

  - `sentiment`: gold `"neutral"`, predicted `"negative"` (wrong value)
  - `product_name`: gold `"mustard oil"`, predicted `"cashew nuts"` (wrong value)

*Why (hypothesis from the text, not model internals):* Product: the customer ordered mustard oil and received cashew nuts; rule P-3 requires the ORDERED product, but the prediction is the received one (in test-00105, a similar case, the ordered product was extracted correctly, so the behaviour is not consistent). 'mustard oil' is not a train label. Sentiment: 'mai pareshan nahi hu' (I am not upset) is neutral under S-4; the prediction 'negative' reflects the wrong-item situation rather than the stated tone.

*Gold label:* Product gold is unambiguous. Sentiment gold 'neutral' follows S-4, but a wrong-item delivery being read as negative is understandable.

**ddb-test-00175** (english, subtype `broken_crushed`, category `city_spurious_non_delivery_city`; base model exactly correct: no; gold ambiguity: high)

> Hi, the hoodie in order QL6-5277-YE arrived with the box torn and the hoodie crushed and dirty. I was in Thrissur last week and my brother received the parcel, he told me about the damage. I am frustrated, please send a fresh one

  - `city`: gold `null`, predicted `"Thrissur"` (spurious value)

*Why (hypothesis from the text, not model internals):* Thrissur appears only as where the customer was last week and where 'my brother received the parcel'. The gold is null (guideline C-2: travel / relative's city is not the city); the prediction extracted it. The text can be read as the parcel having been delivered in Thrissur, so the extraction is not unreasonable.

*Gold label:* Gold depends on a subtle rule. Also, docs/ANNOTATION_GUIDELINES.md says such only-a-non-delivery-city cases are 'not generated', yet the generator has an only_other_city edge (26 train / 4 validation / 2 test records): documentation/data inconsistency to fix in the write-up.

**ddb-test-00131** (hinglish, subtype `refund_not_received_after_return`, category `sentiment_positive_vs_neutral_courtesy_closing`; base model exactly correct: no; gold ambiguity: high)

> namaste, aloe vera gel ka return Belagavi se 28 November ko kiya tha aur ₹749 ka refund abhi tak nahi aaya, 12 din ho gaye. bas status jaanna hai ki kab tak aayega, koi jaldi nahi hai. thanks aur dhanyavaad

  - `sentiment`: gold `"positive"`, predicted `"neutral"` (wrong value)

*Why (hypothesis from the text, not model internals):* A status query for a pending refund with 'koi jaldi nahi hai' (no hurry) and a closing 'thanks aur dhanyavaad'. Guideline S-3 says a sign-off 'thank you' does not make a message positive, and the prediction 'neutral' follows that rule. The gold 'positive' was set by the pre-freeze human audit (generator scenario said neutral; audit item A008 changed it to positive), so the model reproduced the original, pre-audit label.

*Gold label:* Gold is a borderline human judgement that conflicts with the literal reading of S-3; this is the most clearly questionable label in the error set.

**ddb-test-00074** (hinglish, subtype `delivery_agent_behaviour`, category `intent_other_vs_late_delivery_minor_remark`; base model exactly correct: no; gold ambiguity: moderate)

> Namaste, aapki taraf se Rs.7,400/- ke cycling helmet ka order mila, delivery wale ne bahut achhe se baat ki aur helmet ko dhyan se diya. Bas ek chhoti si baat thi ki delivery ek din late thi, lekin koi baat nahi, aap logon ki service achhi hai. Thank you

  - `intent`: gold `"other"`, predicted `"late_delivery"` (wrong value)

*Why (hypothesis from the text, not model internals):* The message praises the delivery person and the service and only remarks that delivery was a day late, adding 'lekin koi baat nahi' (but no problem). The gold is 'other' (praise / agent feedback, rules I-4, I-7); the prediction 'late_delivery' follows the minor lateness remark.

*Gold label:* A real lateness is stated, so a late_delivery reading is understandable; the customer explicitly waives it and asks for nothing.
