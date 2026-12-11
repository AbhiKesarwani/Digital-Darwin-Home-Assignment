"""Check the policy engine against the hand-derived golden answers.

The expected values come from scripts/golden_scenarios.py (worked out by hand);
the engine is the thing under test here, never the source of expectations.
"""

import json
import re
import sqlite3
from datetime import datetime, time, timedelta
from fractions import Fraction

import pytest

from services.db import DEFAULT_DB, PROJECT_ROOT, get_customer, get_order, open_db, refunds_for_customer, refunds_for_order
from services.policy import Claim, ClaimError, assess_claim, parse_timestamp, resolve_claims

DATA = PROJECT_ROOT / "data"

# What the customer claims in each refund case (None = the whole order).
CLAIMS = {
    "G01": [Claim("PANEER-200", 1)],
    "G02": [Claim("TOMATO-1KG", 2)],
    "G03": [Claim("CURD-400", 1)],
    "G04": [Claim("ATTA-5KG", 1)],
    "G05": [Claim("SHAMPOO-340", 1)],
    "G06": None,
    "G07": [Claim("OIL-1L", 1), Claim("SPINACH-BN", 2)],
    "G08": [Claim("CHICKEN-500", 1)],
    "G09": [Claim("LAUNDRY-2L", 1)],
    "G10": None,
    "G11": [Claim("HAMPER-SAFFRON", 1)],
    "G12": [Claim("MUSHROOM-200", 1)],
    "G13": [Claim("POMEGRN-1KG", 1)],
}


def load(name):
    return [json.loads(line) for line in (DATA / name).read_text(encoding="utf-8").splitlines()]


CASES = {c["case_id"]: c for c in load("cases.jsonl")}
EXPECTED = {e["case_id"]: e for e in load("expected.jsonl")}


@pytest.fixture(scope="module")
def conn():
    with open_db(DEFAULT_DB) as connection:
        yield connection


def assess(conn, case_id):
    text = CASES[case_id]["input"]["text"]
    order = get_order(conn, re.search(r"\bO\d{4}\b", text).group())
    return assess_claim(
        order, get_customer(conn, order.customer_id), CLAIMS[case_id],
        parse_timestamp(CASES[case_id]["input"]["as_of"]),
        refunds_for_order(conn, order.order_id), refunds_for_customer(conn, order.customer_id),
    )


@pytest.mark.parametrize("case_id", sorted(CLAIMS))
def test_engine_matches_hand_derived_answer(conn, case_id):
    expected = EXPECTED[case_id]
    final = expected["final_answer"]
    result = assess(conn, case_id)

    assert result.eligible is final["refund_eligible"]
    if final["refund_eligible"]:
        assert float(result.quote.amount) == final["refund_amount_inr"]
    else:
        assert result.quote.amount == 0
    assert result.escalation.escalate is bool(expected["escalate"])
    assert result.method == expected["refund_method"]
    assert (final["priority"] == "P1") == result.escalation.escalate


def test_whole_order_cases_include_the_delivery_fee(conn):
    for case_id, fee in (("G06", "35.00"), ("G10", "40.00")):
        assert str(assess(conn, case_id).quote.delivery_fee_amount) == fee


def test_partial_cases_exclude_the_delivery_fee(conn):
    for case_id in ("G01", "G02", "G07", "G08", "G09", "G11", "G12", "G13"):
        assert assess(conn, case_id).quote.delivery_fee_amount == 0


def test_mixed_eligibility_case_refunds_only_the_eligible_line(conn):
    checks = {c.sku: c.eligible for c in assess(conn, "G07").checks}
    assert checks == {"OIL-1L": True, "SPINACH-BN": False}


def test_repeat_refund_counts_match_the_derivations(conn):
    assert assess(conn, "G12").escalation.recent_refund_count == 3
    assert assess(conn, "G13").escalation.recent_refund_count == 2


def test_clarification_case_needs_a_quantity(conn):
    order = get_order(conn, "O1221")
    assert [i.qty for i in order.items if i.sku == "MILK-1L"] == [4]
    with pytest.raises(ClaimError) as error:
        resolve_claims(order, [Claim("MILK-1L")])
    assert error.value.code == "quantity_required"


def test_unknown_order_is_not_in_the_database(conn):
    assert get_order(conn, "O9999") is None


def test_refund_status_case_reads_the_recorded_refund(conn):
    (record,) = refunds_for_order(conn, "O1220")
    assert (record.refund_id, str(record.amount)) == ("R0907", "120.0")


# --- independent recomputation -----------------------------------------------------
# A second derivation straight from SQL rows with exact fractions. It does not import
# services.policy, so a shared bug cannot make both sides agree.

IST_OFFSET = "+05:30"


def _ts(text):
    value = datetime.fromisoformat(text)
    return value if value.tzinfo else datetime.fromisoformat(text + IST_OFFSET)


def _to_paise(x: Fraction) -> float:
    return float(Fraction(int(x * 100 + Fraction(1, 2)), 100))  # half up, positive values


def independent_answer(raw, case_id):
    as_of = _ts(CASES[case_id]["input"]["as_of"])
    order_id = re.search(r"\bO\d{4}\b", CASES[case_id]["input"]["text"]).group()
    order = raw.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
    items = {r[1]: r for r in raw.execute("SELECT * FROM order_items WHERE order_id = ?", (order_id,))}
    claimed = {c.sku: c.qty for c in CLAIMS[case_id]} if CLAIMS[case_id] else {s: r[4] for s, r in items.items()}

    subtotal = sum(Fraction(str(r[5])) * r[4] for r in items.values())
    discount = Fraction(str(order[4])) / subtotal  # exact proportional coupon rate
    elapsed = as_of - _ts(order[2])
    amount = claim = Fraction(0)
    all_ok = True
    for sku, qty in claimed.items():
        r = items[sku]
        value = Fraction(str(r[5])) * qty * (1 - discount)
        claim += value
        ok = elapsed <= (timedelta(hours=48) if r[3] else timedelta(days=7))
        all_ok &= ok
        amount += value if ok else 0
    whole = claimed == {s: r[4] for s, r in items.items()}
    if whole:
        claim += Fraction(str(order[5]))
        if all_ok:
            amount += Fraction(str(order[5]))

    start = as_of - timedelta(days=30)
    history = sum(
        1 for (created,) in raw.execute(
            "SELECT r.created_at FROM refunds r JOIN orders o USING (order_id) WHERE o.customer_id = ?", (order[1],))
        if start <= _ts(created) < as_of
    )
    escalate = claim > 5000 or history >= 3

    tier, until = raw.execute("SELECT tier, tier_valid_until FROM customers WHERE customer_id = ?", (order[1],)).fetchone()
    if until and len(until) == 10:
        until_at = datetime.combine(datetime.fromisoformat(until).date(), time.max).replace(
            tzinfo=as_of.tzinfo)
    else:
        until_at = _ts(until) if until else None
    eligible = amount > 0
    method = None
    if eligible:
        method = "escalated_review" if escalate else (
            "instant_wallet" if tier == "gold" and until_at and until_at >= as_of else "standard")
    return eligible, (_to_paise(amount) if eligible else None), escalate, method


@pytest.mark.parametrize("case_id", sorted(CLAIMS))
def test_independent_recomputation_matches_expected(case_id):
    raw = sqlite3.connect(DEFAULT_DB)
    try:
        eligible, amount, escalate, method = independent_answer(raw, case_id)
    finally:
        raw.close()
    expected = EXPECTED[case_id]
    final = expected["final_answer"]
    assert (eligible, amount, escalate, method) == (
        final["refund_eligible"], final["refund_amount_inr"], expected["escalate"], expected["refund_method"])
