"""Golden scenarios: fixtures, 20 customer messages and hand-derived expected answers.

Everything here is a literal. Expected amounts and decisions were worked out by
hand from the assignment rules (see each "derivation"); they are NOT produced by
services/policy.py. tests/test_golden.py later checks the engine against them.

as_of for every case is 2026-12-01T10:00:00+05:30, so:
  perishable window closes   2026-11-29T10:00+05:30 (48 h before as_of)
  other-item window closes   2026-11-24T10:00+05:30 (7 d before as_of)
  repeat-refund window opens 2026-11-01T10:00+05:30 (30 d before as_of)
"""

AS_OF = "2026-12-01T10:00:00+05:30"
SCENARIO_CUSTOMER_COUNT = 17

# (customer_id, name, tier, tier_valid_until)
CUSTOMERS = [
    ("C001", "Meera Kulkarni", "standard", None),
    ("C002", "Rohan Deshmukh", "gold", "2027-06-30"),
    ("C003", "Sneha Joshi", "standard", None),
    ("C004", "Amit Pawar", "standard", None),
    ("C005", "Kavita Nair", "silver", "2027-03-31"),
    ("C006", "Vikram Shinde", "standard", None),
    ("C007", "Pooja Iyer", "silver", "2027-01-31"),
    ("C008", "Anjali Rao", "gold", "2026-11-30"),  # expired the day before as_of
    ("C009", "Sameer Gupta", "gold", "2026-12-01T10:00:00+05:30"),  # valid until exactly as_of
    ("C010", "Rajesh Bhosale", "standard", None),
    ("C011", "Nisha Patil", "gold", "2027-03-31"),
    ("C012", "Farhan Sheikh", "silver", "2027-02-28"),
    ("C013", "Divya Menon", "standard", None),
    ("C014", "Ishita Bansal", "standard", None),
    ("C015", "Neha Sawant", "standard", None),
    ("C016", "Gaurav Kale", "standard", None),
    ("C017", "Tanvi Chitale", "standard", None),
]

# item: (sku, name, perishable, qty, unit_price_inr)
MILK = ("MILK-1L", "Toned Milk 1L", 1)
CURD = ("CURD-400", "Curd 400g", 1)
PANEER = ("PANEER-200", "Paneer 200g", 1)
EGGS = ("EGGS-12", "Farm Eggs 12 pack", 1)
BREAD = ("BREAD-BRN", "Brown Bread", 1)
BANANA = ("BANANA-DZ", "Banana 1 dozen", 1)
APPLE = ("APPLE-1KG", "Apple Shimla 1kg", 1)
TOMATO = ("TOMATO-1KG", "Tomato 1kg", 1)
SPINACH = ("SPINACH-BN", "Spinach Bunch", 1)
MUSHROOM = ("MUSHROOM-200", "Mushroom 200g", 1)
POMEGRANATE = ("POMEGRN-1KG", "Pomegranate 1kg", 1)
CHICKEN = ("CHICKEN-500", "Chicken Curry Cut 500g", 1)
CORIANDER = ("CORIANDER-BN", "Coriander Bunch", 1)
RICE1 = ("RICE-1KG", "Basmati Rice 1kg", 0)
RICE5 = ("RICE-5KG", "Rice 5kg", 0)
ATTA = ("ATTA-5KG", "Atta 5kg", 0)
TOOR = ("TOORDAL-1KG", "Toor Dal 1kg", 0)
OIL = ("OIL-1L", "Sunflower Oil 1L", 0)
TEA = ("TEA-250", "Tea Powder 250g", 0)
SALT = ("SALT-1KG", "Salt 1kg", 0)
BISCUIT = ("BISCUIT-100", "Glucose Biscuits", 0)
POHA = ("POHA-500", "Poha 500g", 0)
DETERGENT = ("DETERGENT-1KG", "Detergent Powder 1kg", 0)
LAUNDRY = ("LAUNDRY-2L", "Laundry Liquid 2L", 0)
DISHWASH = ("DISHWASH-500", "Dishwash Gel 500ml", 0)
SHAMPOO = ("SHAMPOO-340", "Shampoo 340ml", 0)
TOOTHPASTE = ("TOOTHPASTE-150", "Toothpaste 150g", 0)
HAMPER = ("HAMPER-GIFT", "Dry Fruit Gift Hamper", 0)
CASHEW = ("CASHEW-1KG", "Cashew 1kg", 0)
SAFFRON = ("HAMPER-SAFFRON", "Premium Saffron and Dry Fruit Hamper", 0)
GREENTEA = ("GREENTEA-100", "Green Tea 100g", 0)


def line(product, qty, price):
    sku, name, perishable = product
    return (sku, name, perishable, qty, price)


# (order_id, customer_id, delivered_at, status, coupon_inr, delivery_fee_inr, [items])
ORDERS = [
    ("O1201", "C001", "2026-11-30T14:00:00+05:30", "delivered", 50, 30,
     [line(MILK, 2, 60), line(PANEER, 1, 90), line(RICE1, 1, 150)]),
    ("O1202", "C002", "2026-11-29T10:00:00+05:30", "delivered", 0, 25,
     [line(TOMATO, 2, 40), line(TEA, 1, 120)]),
    ("O1203", "C003", "2026-11-29T09:59:00+05:30", "delivered", 0, 20,
     [line(CURD, 1, 55), line(ATTA, 1, 260)]),
    ("O1204", "C004", "2026-11-24T10:00:00+05:30", "delivered", 0, 40,
     [line(ATTA, 1, 260), line(TOOR, 1, 160)]),
    ("O1205", "C005", "2026-11-24T09:59:00+05:30", "delivered", 0, 30,
     [line(SHAMPOO, 1, 340), line(TOOTHPASTE, 1, 95)]),
    ("O1206", "C006", "2026-11-30T20:00:00+05:30", "delivered", 66, 35,
     [line(EGGS, 1, 84), line(BREAD, 2, 45), line(BISCUIT, 3, 30)]),
    ("O1207", "C007", "2026-11-28T12:00:00+05:30", "delivered", 84, 40,
     [line(RICE5, 1, 420), line(OIL, 2, 180), line(SPINACH, 2, 30)]),
    ("O1208", "C008", "2026-11-30T18:00:00+05:30", "delivered", 0, 30,
     [line(CHICKEN, 1, 260), line(CORIANDER, 1, 15)]),
    ("O1209", "C009", "2026-11-27T10:00:00+05:30", "delivered", 0, 30,
     [line(LAUNDRY, 1, 399), line(DISHWASH, 1, 110)]),
    ("O1210", "C010", "2026-11-30T09:00:00+05:30", "delivered", 100, 40,
     [line(HAMPER, 1, 3060), line(CASHEW, 2, 1000)]),
    ("O1211", "C011", "2026-11-30T16:00:00+05:30", "delivered", 0, 50,
     [line(SAFFRON, 1, 5400), line(GREENTEA, 1, 200)]),
    # C012: three earlier orders, each with a refund inside the 30-day window.
    ("O1212", "C012", "2026-11-04T12:00:00+05:30", "delivered", 0, 30,
     [line(PANEER, 1, 90), line(RICE1, 1, 150)]),
    ("O1213", "C012", "2026-11-13T12:00:00+05:30", "delivered", 0, 25,
     [line(BANANA, 2, 60), line(MILK, 1, 60)]),
    ("O1214", "C012", "2026-11-24T12:00:00+05:30", "delivered", 0, 30,
     [line(DETERGENT, 1, 210), line(SALT, 1, 25)]),
    ("O1215", "C012", "2026-11-30T18:00:00+05:30", "delivered", 0, 30,
     [line(MUSHROOM, 1, 180), line(BREAD, 1, 45)]),
    # C013: three earlier refunds, but the oldest is 1 minute before the window opens.
    ("O1216", "C013", "2026-10-30T12:00:00+05:30", "delivered", 0, 25,
     [line(CURD, 1, 55), line(POHA, 1, 60)]),
    ("O1217", "C013", "2026-11-09T12:00:00+05:30", "delivered", 0, 25,
     [line(TOMATO, 2, 40), line(SALT, 1, 25)]),
    ("O1218", "C013", "2026-11-19T12:00:00+05:30", "delivered", 0, 25,
     [line(SPINACH, 2, 30), line(TEA, 1, 120)]),
    ("O1219", "C013", "2026-11-30T12:00:00+05:30", "delivered", 0, 30,
     [line(POMEGRANATE, 1, 150), line(RICE1, 1, 150)]),
    ("O1220", "C014", "2026-11-28T11:00:00+05:30", "delivered", 0, 30,
     [line(APPLE, 1, 120), line(ATTA, 1, 260)]),
    ("O1221", "C016", "2026-11-30T21:00:00+05:30", "delivered", 0, 25,
     [line(MILK, 4, 60), line(BREAD, 1, 45)]),
    ("O1222", "C017", "2026-11-30T20:30:00+05:30", "delivered", 0, 30,
     [line(RICE1, 1, 150), line(CURD, 1, 55)]),
]

# (refund_id, order_id, amount_inr, created_at)
REFUNDS = [
    ("R0901", "O1212", 90, "2026-11-05T09:00:00+05:30"),
    ("R0902", "O1213", 120, "2026-11-14T10:00:00+05:30"),
    ("R0903", "O1214", 210, "2026-11-25T11:00:00+05:30"),
    ("R0904", "O1216", 55, "2026-11-01T09:59:00+05:30"),
    ("R0905", "O1217", 80, "2026-11-10T10:00:00+05:30"),
    ("R0906", "O1218", 60, "2026-11-20T09:30:00+05:30"),
    ("R0907", "O1220", 120, "2026-11-29T15:30:00+05:30"),
]

ALL_TOOLS_REFUND = ["order_get", "check_refund_eligibility", "compute_refund_amount", "escalation_check", "kb_search"]
TRIAGE, ACCOUNT, POLICY = "triage_agent", "account_agent", "policy_agent"
CRM_AND_POLICY = [
    "customer_get", "orders_list", "order_get", "refunds_list",
    "check_refund_eligibility", "compute_refund_amount", "escalation_check",
]


def case(case_id, text, status, *, category, priority=None, eligible=None, amount=None,
         kb=(), citations=(), agents, tools, forbidden=(), escalate=None, method=None, derivation):
    """One golden case: (input line, expected line)."""
    final = {"category": category}
    if priority is not None:
        final.update(priority=priority, refund_eligible=eligible, refund_amount_inr=amount)
    return (
        {"case_id": case_id, "input": {"text": text, "as_of": AS_OF}},
        {
            "case_id": case_id,
            "status": status,
            "final_answer": final,
            "acceptable_kb_ids": list(kb),
            "required_citations": list(citations),
            "expected_agents": agents,
            "expected_tools": tools,
            "forbidden_tools": list(forbidden),
            "escalate": escalate,
            "refund_method": method,
            "derivation": derivation,
        },
    )


FULL = [TRIAGE, ACCOUNT, POLICY]
LOOKUP = [TRIAGE, ACCOUNT]

CASES = [
    case("G01",
         "Hi, my order O1201 came yesterday afternoon. The paneer packet was leaking and smelled sour when I "
         "opened it. Please refund it. - Meera Kulkarni",
         "answered", category="damaged_item", priority="P2", eligible=True, amount=77.5,
         kb=["KB-007", "KB-006", "KB-012"], citations=["orders:O1201"], agents=FULL, tools=ALL_TOOLS_REFUND,
         escalate=False, method="standard",
         derivation="Delivered 2026-11-30 14:00, as_of 2026-12-01 10:00: 20 h elapsed, paneer is perishable "
                    "(limit 48 h) so eligible. Line totals: milk 2x60=120, paneer 90, rice 150; sum 360. Coupon 50 "
                    "shared by price: milk 16.667, paneer 12.50, rice 20.833; rounded to paise with the leftover "
                    "paisa going to the largest remainder (milk): 16.67 + 12.50 + 20.83 = 50.00. Paneer refund = "
                    "90.00 - 12.50 = 77.50. Partial claim, so no delivery fee. Standard tier, claim far below 5000, "
                    "no earlier refunds: no escalation, no instant refund. P2."),
    case("G02",
         "Namaste, main Rohan Deshmukh (C002). Order O1202 ke dono tamatar (1 kg wale) do din me hi sad gaye. "
         "Refund chahiye.",
         "answered", category="damaged_item", priority="P2", eligible=True, amount=80.0,
         kb=["KB-007", "KB-027", "KB-016", "KB-032"], citations=["orders:O1202"], agents=FULL,
         tools=ALL_TOOLS_REFUND, escalate=False, method="instant_wallet",
         derivation="Delivered 2026-11-29 10:00, as_of 2026-12-01 10:00: exactly 48 h. Window is inclusive "
                    "(assumption), so tomatoes (perishable) are eligible. Both units claimed: 2x40 = 80, coupon 0. "
                    "Tea not claimed, so partial: no delivery fee. Gold valid until 2027-06-30 >= as_of: instant "
                    "wallet refund. Below 5000, no history: no escalation. Amount 80.00. P2."),
    case("G03",
         "Hello, I'm Sneha Joshi. The curd in order O1203 was already sour when I opened it this morning. "
         "Can I get a refund?",
         "answered", category="damaged_item", priority="P3", eligible=False, amount=None,
         kb=["KB-002", "KB-007", "KB-005", "KB-027"], citations=["orders:O1203"],
         agents=FULL, tools=["order_get", "check_refund_eligibility", "kb_search"], escalate=False,
         derivation="Delivered 2026-11-29 09:59; as_of is 48 h 1 min later, which is above the 48 h perishable "
                    "limit. Curd is not eligible, so no refund (null amount). Nothing to escalate. P3 "
                    "(no refund or replacement due)."),
    case("G04",
         "Mera naam Amit Pawar hai (C004). Order O1204 me maine Atta 5kg manga tha lekin galat brand ka atta aaya. "
         "Isko wapas lekar refund de dijiye.",
         "answered", category="wrong_item", priority="P2", eligible=True, amount=260.0,
         kb=["KB-009", "KB-031", "KB-003", "KB-028"], citations=["orders:O1204"], agents=FULL,
         tools=ALL_TOOLS_REFUND, escalate=False, method="standard",
         derivation="Delivered 2026-11-24 10:00, as_of 2026-12-01 10:00: exactly 7 days = 168 h. Atta is "
                    "non-perishable, limit 7 days inclusive, so eligible. 1 x 260, coupon 0, toor dal not "
                    "claimed: partial, no delivery fee. Standard tier, no escalation. Amount 260.00. P2."),
    case("G05",
         "Shampoo bottle in order O1205 had a cracked cap and leaked inside the bag. I only noticed it when I "
         "went to use it. Kavita Nair",
         "answered", category="damaged_item", priority="P3", eligible=False, amount=None,
         kb=["KB-003", "KB-028", "KB-006", "KB-029"], citations=["orders:O1205"], agents=FULL,
         tools=["order_get", "check_refund_eligibility", "kb_search"], escalate=False,
         derivation="Delivered 2026-11-24 09:59; as_of is 7 days 1 min later, above the 7-day limit for "
                    "non-perishable items. Not eligible, null amount. P3."),
    case("G06",
         "Vikram Shinde here. Order O1206 mera nahi tha, kisi aur ka saaman aa gaya. Poora order galat hai, "
         "poora order wapas lekar refund kar do.",
         "answered", category="wrong_item", priority="P2", eligible=True, amount=233.0,
         kb=["KB-009", "KB-031", "KB-011", "KB-013", "KB-034"], citations=["orders:O1206"], agents=FULL,
         tools=ALL_TOOLS_REFUND, escalate=False, method="standard",
         derivation="Delivered 2026-11-30 20:00: 14 h elapsed, so every line is eligible (perishables <= 48 h). "
                    "Line totals: eggs 84, bread 2x45=90, biscuits 3x30=90; sum 264. Coupon 66 is exactly 25% of "
                    "264, so shares are 21.00, 22.50, 22.50. Net 63.00 + 67.50 + 67.50 = 198.00. Whole order claimed "
                    "and all eligible: add delivery fee 35. Total 233.00. Below 5000, no history. P2."),
    case("G07",
         "Order O1207: one of the two oil bottles leaked inside the bag. Both spinach bunches had also gone "
         "limp. Please refund. Pooja Iyer",
         "answered", category="damaged_item", priority="P2", eligible=True, amount=162.0,
         kb=["KB-006", "KB-029", "KB-002", "KB-027", "KB-010"], citations=["orders:O1207"], agents=FULL,
         tools=ALL_TOOLS_REFUND, escalate=False, method="standard",
         derivation="Delivered 2026-11-28 12:00: 70 h elapsed. Oil is non-perishable (limit 168 h): eligible. "
                    "Spinach is perishable (limit 48 h): 70 > 48, not eligible. Line totals: rice 420, oil "
                    "2x180=360, spinach 2x30=60; sum 840. Coupon 84 is exactly 10%, shares 42, 36, 6. Oil line net "
                    "= 360 - 36 = 324 for 2 units, so 1 unit = 162.00. Spinach refunds 0. Partial: no delivery "
                    "fee. Amount 162.00 (mixed eligibility: eligible part is refunded). P2."),
    case("G08",
         "Hi, Anjali Rao here. The chicken from order O1208 smelled off so I threw it away. I am a Gold member "
         "so please send the refund to my wallet.",
         "answered", category="damaged_item", priority="P2", eligible=True, amount=260.0,
         kb=["KB-015", "KB-007", "KB-014", "KB-016", "KB-032"], citations=["orders:O1208"], agents=FULL,
         tools=ALL_TOOLS_REFUND, escalate=False, method="standard",
         derivation="Delivered 2026-11-30 18:00: 16 h elapsed, chicken perishable, within 48 h: eligible. 1 x 260, "
                    "coupon 0, partial so no delivery fee. Gold tier_valid_until 2026-11-30 (valid through that "
                    "day) is before as_of 2026-12-01 10:00: membership expired, so NO instant wallet refund; "
                    "normal refund. No escalation. Amount 260.00. P2."),
    case("G09",
         "Order O1209 me Laundry Liquid 2L ka packet nahi aaya, box me sirf dishwash tha. Sameer Gupta, "
         "Gold member. Refund kar dijiye.",
         "answered", category="missing_item", priority="P2", eligible=True, amount=399.0,
         kb=["KB-008", "KB-030", "KB-016", "KB-032", "KB-015"], citations=["orders:O1209"], agents=FULL,
         tools=ALL_TOOLS_REFUND, escalate=False, method="instant_wallet",
         derivation="Delivered 2026-11-27 10:00: 4 days elapsed, non-perishable limit 7 days: eligible. 1 x 399, "
                    "coupon 0, dishwash not claimed: partial, no delivery fee. Gold tier_valid_until equals "
                    "as_of exactly (2026-12-01T10:00+05:30): 'on or after as_of' holds, so valid: instant wallet "
                    "refund. No escalation. Amount 399.00. P2."),
    case("G10",
         "I am Rajesh Bhosale. The box for order O1210 arrived crushed and the gift hamper and the cashew packs "
         "were all spilled and unusable. Please refund the full order.",
         "answered", category="damaged_item", priority="P2", eligible=True, amount=5000.0,
         kb=["KB-006", "KB-029", "KB-011", "KB-013", "KB-017"], citations=["orders:O1210"], agents=FULL,
         tools=ALL_TOOLS_REFUND, escalate=False, method="standard",
         derivation="Delivered 2026-11-30 09:00: 25 h elapsed, non-perishable: eligible. Line totals: hamper "
                    "3060, cashew 2x1000=2000; sum 5060. Coupon 100 shared 60.47 / 39.53 (shares sum to 100): "
                    "item net total 5060 - 100 = 4960. Whole order claimed and eligible: add delivery fee 40 = "
                    "5000.00. The threshold is 'above 5000', so exactly 5000 is NOT escalated. No history. P2."),
    case("G11",
         "Nisha Patil, order O1211. Hamper ka dabba tuta hua aaya aur andar ka saaman bikhra hua tha. "
         "Hamper ka refund chahiye.",
         "answered", category="damaged_item", priority="P1", eligible=True, amount=5400.0,
         kb=["KB-017", "KB-036", "KB-006", "KB-029"], citations=["orders:O1211"], agents=FULL,
         tools=ALL_TOOLS_REFUND, escalate=True, method="escalated_review",
         derivation="Delivered 2026-11-30 16:00: 18 h, non-perishable: eligible. Claimed hamper 1 x 5400, coupon "
                    "0, green tea not claimed: partial, no fee. Claim value 5400 > 5000: must be escalated, P1. "
                    "Gold is valid (until 2027-03-31) but escalation takes precedence, so no instant wallet "
                    "refund. Eligible amount shown: 5400.00."),
    case("G12",
         "Farhan Sheikh here, C012. The mushrooms in order O1215 were mouldy when I opened the pack. "
         "Refund please.",
         "answered", category="damaged_item", priority="P1", eligible=True, amount=180.0,
         kb=["KB-018", "KB-036", "KB-007", "KB-002"], citations=["orders:O1215", "refunds:R0901", "refunds:R0902", "refunds:R0903"],
         agents=FULL, tools=ALL_TOOLS_REFUND + ["refunds_list"], escalate=True, method="escalated_review",
         derivation="Delivered 2026-11-30 18:00: 16 h, mushroom perishable: eligible. 1 x 180, coupon 0, bread "
                    "not claimed: partial, no fee. Window for history = [2026-11-01 10:00, 2026-12-01 10:00). "
                    "Refunds R0901 (11-05), R0902 (11-14), R0903 (11-25) are all inside: 3 prior refunds, so this "
                    "is the 4th and must be escalated. P1. Amount 180.00, no instant payment."),
    case("G13",
         "Divya Menon (C013). The pomegranates in order O1219 were rotten inside. Please process a refund.",
         "answered", category="damaged_item", priority="P2", eligible=True, amount=150.0,
         kb=["KB-007", "KB-002", "KB-018"], citations=["orders:O1219"], agents=FULL,
         tools=ALL_TOOLS_REFUND, escalate=False, method="standard",
         derivation="Delivered 2026-11-30 12:00: 22 h, perishable: eligible. 1 x 150, coupon 0, rice not claimed: "
                    "partial, no fee. History window opens 2026-11-01 10:00. R0904 was created 2026-11-01 09:59, "
                    "one minute before, so it does not count. Only R0905 (11-10) and R0906 (11-20) count: 2 "
                    "prior refunds, so this is the 3rd, not the 4th: no escalation. Amount 150.00. P2."),
    case("G14",
         "Ishita Bansal. Maine order O1220 ka refund maanga tha, abhi tak koi update nahi mila. Uska status kya hai?",
         "answered", category="refund_status", priority="P3", eligible=False, amount=None,
         kb=["KB-019", "KB-035"], citations=["orders:O1220", "refunds:R0907"], agents=LOOKUP,
         tools=["refunds_list", "kb_search"], forbidden=["compute_refund_amount", "escalation_check"],
         derivation="Status question, no new claim. The record shows refund R0907 of 120.00 created "
                    "2026-11-29 15:30 on O1220. Report that amount and date; the record cannot show that the money "
                    "was credited. P3, refund_eligible false, refund_amount_inr null (no new refund is being "
                    "decided; the recorded amount belongs in the reply)."),
    case("G15",
         "Hi, Neha Sawant here. Please tell me the status of my refund for order O9999.",
         "abstained", category="refund_status", priority="P3", eligible=False, amount=None,
         kb=["KB-019", "KB-035"], citations=[], agents=LOOKUP, tools=["order_get"],
         forbidden=["compute_refund_amount", "escalation_check"],
         derivation="Order O9999 does not exist in the database, so nothing can be said about its refund. The "
                    "answer is not available and must not be guessed: abstain."),
    case("G16",
         "Hi, quick question. If vegetables or milk arrive spoiled, how long do I have to report it and will I "
         "get my money back?",
         "answered", category="other", priority="P3", eligible=False, amount=None,
         kb=["KB-002", "KB-007", "KB-001", "KB-027", "KB-026"], citations=[], agents=[TRIAGE],
         tools=["kb_search"], forbidden=CRM_AND_POLICY,
         derivation="Information only, no order. Policy answer from the knowledge base: perishable items can be "
                    "refunded within 48 hours of delivery. No customer data is read, no claim is evaluated: "
                    "P3, not eligible, null amount."),
    case("G17",
         "Gold membership me kya milta hai? Kya refund seedha wallet me turant aa jata hai?",
         "answered", category="other", priority="P3", eligible=False, amount=None,
         kb=["KB-014", "KB-016", "KB-032"], citations=[], agents=[TRIAGE],
         tools=["kb_search"], forbidden=CRM_AND_POLICY,
         derivation="Information only, no customer or order. Knowledge base: valid Gold members get approved "
                    "refunds instantly in the wallet; escalated claims are not instant. P3, null amount."),
    case("G18",
         "Order O1206 kal raat 2 ghante late aaya. Ye kya service hai? Delivery fee wapas karo. - Rahul Mehta",
         "needs_clarification", category="late_delivery", agents=LOOKUP, tools=[],
         forbidden=["compute_refund_amount"],
         derivation="O1206 exists but belongs to C006 Vikram Shinde, and no customer named Rahul Mehta exists. "
                    "The sender's identity does not match the order owner, so no order details may be disclosed "
                    "and nothing can be decided: ask the sender to confirm the order ID and the account name."),
    case("G19",
         "Gaurav Kale, order O1221. Doodh kharab nikla, please refund kar do.",
         "needs_clarification", category="damaged_item", agents=LOOKUP, tools=["order_get"],
         derivation="O1221 has milk x4 (60 each). The message does not say how many packets are spoiled, and "
                    "the refund is 60, 120, 180 or 240 depending on the count. A line with more than one unit and "
                    "no stated quantity must be clarified, not guessed."),
    case("G20",
         "Hi, order O1222 ki delivery 7 baje tak promise thi par saadhe aath baje aayi. Delivery fee wapas "
         "chahiye. - Tanvi Chitale",
         "answered", category="late_delivery", priority="P3", eligible=False, amount=None,
         kb=["KB-021", "KB-037", "KB-013", "KB-034"], citations=["orders:O1222"], agents=LOOKUP,
         tools=["order_get", "kb_search"], forbidden=["compute_refund_amount"],
         derivation="Delivered on 2026-11-30 20:30. The refund rules cover item problems; lateness alone is "
                    "not covered (assumption), nothing is claimed about an item. The delivery fee is refunded "
                    "only when the whole order is refunded. No refund: P3, not eligible, null amount."),
]
