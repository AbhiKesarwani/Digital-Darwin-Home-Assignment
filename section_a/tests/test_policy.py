"""Boundary and arithmetic tests for services/policy.py.

Every expected value below was calculated by hand, not by running the engine.
"""

from datetime import datetime, timedelta
from decimal import Decimal as D

import pytest

from services.policy import (
    IST, Claim, ClaimError, Customer, Order, OrderItem, PolicyDataError, Refund,
    allocate_coupon, as_aware, assess_claim, check_eligibility, check_escalation, claim_value,
    compute_refund, count_recent_refunds, is_gold_active, parse_timestamp, parse_valid_until,
)

AS_OF = datetime(2026, 12, 1, 10, 0, tzinfo=IST)


def item(sku, qty, price, perishable=False):
    return OrderItem(sku, sku.title(), perishable, qty, D(str(price)))


def make_order(items, delivered_ago=timedelta(hours=1), coupon=0, fee=0, status="delivered", order_id="O1"):
    delivered_at = None if delivered_ago is None else AS_OF - delivered_ago
    return Order(order_id, "C1", delivered_at, status, D(str(coupon)), D(str(fee)), tuple(items))


def customer(tier="standard", valid_until=None):
    return Customer("C1", "Test Customer", tier, valid_until)


def refund(amount, created_at, order_id="O1", refund_id="R1"):
    return Refund(refund_id, order_id, D(str(amount)), created_at)


# --- refund windows --------------------------------------------------------

@pytest.mark.parametrize("ago, perishable, eligible, reason", [
    (timedelta(hours=48), True, True, "within_window"),                       # exactly 48 h
    (timedelta(hours=48, seconds=1), True, False, "window_expired"),          # just beyond
    (timedelta(hours=47, minutes=59), True, True, "within_window"),
    (timedelta(days=7), False, True, "within_window"),                        # exactly 7 d
    (timedelta(days=7, seconds=1), False, False, "window_expired"),
    (timedelta(hours=49), False, True, "within_window"),                      # non-perishable beyond 48 h
    (timedelta(hours=-1), False, False, "delivered_after_as_of"),
])
def test_refund_window_edges(ago, perishable, eligible, reason):
    order = make_order([item("X", 1, 100, perishable)], delivered_ago=ago)
    (check,) = check_eligibility(order, None, AS_OF)
    assert (check.eligible, check.reason) == (eligible, reason)


def test_window_hours_reported():
    order = make_order([item("MILK", 1, 60, True), item("RICE", 1, 150)])
    assert [c.window_hours for c in check_eligibility(order, None, AS_OF)] == [48, 168]


def test_mixed_order_checks_each_line_against_its_own_window():
    order = make_order([item("MILK", 1, 60, True), item("RICE", 1, 150)], delivered_ago=timedelta(hours=70))
    assert [c.eligible for c in check_eligibility(order, None, AS_OF)] == [False, True]


def test_not_delivered_and_cancelled_are_not_eligible():
    pending = make_order([item("X", 1, 10)], delivered_ago=None, status="out_for_delivery")
    cancelled = make_order([item("X", 1, 10)], delivered_ago=None, status="cancelled")
    assert check_eligibility(pending, None, AS_OF)[0].reason == "not_delivered"
    assert check_eligibility(cancelled, None, AS_OF)[0].reason == "cancelled"


def test_inconsistent_delivery_data_is_rejected():
    delivered_without_time = make_order([item("X", 1, 10)], delivered_ago=None, status="delivered")
    cancelled_with_time = make_order([item("X", 1, 10)], status="cancelled")
    for bad in (delivered_without_time, cancelled_with_time):
        with pytest.raises(PolicyDataError):
            check_eligibility(bad, None, AS_OF)


def test_timestamp_without_offset_is_ist():
    naive = datetime(2026, 12, 1, 10, 0)
    assert as_aware(naive) == AS_OF
    assert parse_timestamp("2026-12-01T10:00:00") == AS_OF
    assert parse_timestamp("2026-12-01T04:30:00Z") == AS_OF


# --- coupon allocation and amounts ------------------------------------------

def test_coupon_shared_in_proportion_and_conserved():
    # 120 / 90 / 150 of 360; coupon 50 -> 16.667, 12.50, 20.833 -> 16.67, 12.50, 20.83
    order = make_order([item("MILK", 2, 60), item("PANEER", 1, 90), item("RICE", 1, 150)], coupon=50)
    shares = allocate_coupon(order)
    assert shares == {"MILK": D("16.67"), "PANEER": D("12.50"), "RICE": D("20.83")}
    assert sum(shares.values()) == D("50")


def test_coupon_leftover_paisa_goes_to_first_of_equal_remainders():
    order = make_order([item("A", 1, 100), item("B", 1, 100), item("C", 1, 100)], coupon=100)
    assert allocate_coupon(order) == {"A": D("33.34"), "B": D("33.33"), "C": D("33.33")}


def test_coupon_cannot_exceed_item_total():
    with pytest.raises(PolicyDataError):
        allocate_coupon(make_order([item("A", 1, 10)], coupon=11))


def test_partial_refund_uses_coupon_share_and_excludes_fee():
    # shares: 10 and 20 (30 over 100 and 200). Paying: 90 + 180 + 20 fee.
    order = make_order([item("A", 1, 100), item("B", 1, 200)], coupon=30, fee=20)
    quote = compute_refund(order, [Claim("A", 1)], AS_OF)
    assert (quote.amount, quote.delivery_fee_amount, quote.whole_order) == (D("90.00"), D("0.00"), False)


def test_whole_order_includes_fee():
    order = make_order([item("A", 1, 100), item("B", 1, 200)], coupon=30, fee=20)
    for claims in (None, [Claim("A", 1), Claim("B", 1)]):
        quote = compute_refund(order, claims, AS_OF)
        assert (quote.amount, quote.delivery_fee_amount, quote.whole_order) == (D("290.00"), D("20.00"), True)


def test_partial_quantity_is_proportional():
    # 4 x 60 = 240 for the line; claiming 1 or 3 units
    order = make_order([item("MILK", 4, 60, True), item("BREAD", 1, 45, True)], fee=25)
    assert compute_refund(order, [Claim("MILK", 1)], AS_OF).amount == D("60.00")
    assert compute_refund(order, [Claim("MILK", 3)], AS_OF).amount == D("180.00")
    assert compute_refund(order, [Claim("MILK", 4)], AS_OF).whole_order is False  # bread not claimed


def test_all_units_of_every_line_but_one_ineligible_line_is_not_whole():
    order = make_order([item("MILK", 1, 60, True), item("RICE", 1, 150)], delivered_ago=timedelta(hours=70), fee=30)
    quote = compute_refund(order, None, AS_OF)
    assert (quote.amount, quote.delivery_fee_amount, quote.whole_order) == (D("150.00"), D("0.00"), False)


def test_amount_is_zero_when_nothing_is_eligible():
    order = make_order([item("MILK", 1, 60, True)], delivered_ago=timedelta(hours=49), fee=20)
    assert compute_refund(order, None, AS_OF).amount == D("0.00")


def test_rounding_is_half_up_on_partial_quantity():
    # 2 x 5 + 1 x 5, coupon 1: shares 0.67 / 0.33. Line A net 9.33; one of two units = 4.665 -> 4.67
    order = make_order([item("A", 2, 5), item("B", 1, 5)], coupon=1)
    quote = compute_refund(order, [Claim("A", 1)], AS_OF)
    assert quote.lines[0].net == D("4.67")


def test_earlier_refunds_cap_the_amount_and_block_whole_order():
    order = make_order([item("A", 1, 100), item("B", 1, 200)], coupon=30, fee=20)  # paid 290
    earlier = [refund(90, AS_OF - timedelta(hours=2))]                              # 200 still refundable
    assert compute_refund(order, [Claim("B", 1)], AS_OF, earlier).amount == D("180.00")
    whole_again = compute_refund(order, None, AS_OF, earlier)
    assert (whole_again.whole_order, whole_again.delivery_fee_amount) == (False, D("0.00"))
    assert (whole_again.amount, whole_again.capped) == (D("200.00"), True)  # 90 + 180 = 270 > 200 left


def test_fully_refunded_order_has_nothing_left():
    order = make_order([item("A", 1, 100)], fee=0)
    assert compute_refund(order, None, AS_OF, [refund(100, AS_OF)]).amount == D("0.00")


# --- claim validation --------------------------------------------------------

def test_missing_quantity_on_multi_unit_line_needs_clarification():
    order = make_order([item("MILK", 4, 60, True), item("BREAD", 1, 45, True)])
    with pytest.raises(ClaimError) as error:
        check_eligibility(order, [Claim("MILK")], AS_OF)
    assert (error.value.code, error.value.sku) == ("quantity_required", "MILK")
    assert check_eligibility(order, [Claim("BREAD")], AS_OF)[0].qty == 1  # single unit: unambiguous


@pytest.mark.parametrize("qty", [0, -1, 5, True, 1.5])
def test_invalid_quantities_are_rejected(qty):
    order = make_order([item("MILK", 4, 60, True)])
    with pytest.raises(ClaimError) as error:
        check_eligibility(order, [Claim("MILK", qty)], AS_OF)
    assert error.value.code == "invalid_quantity"


def test_unknown_and_duplicate_skus_are_rejected():
    order = make_order([item("MILK", 4, 60, True)])
    with pytest.raises(ClaimError) as unknown:
        check_eligibility(order, [Claim("NOPE", 1)], AS_OF)
    with pytest.raises(ClaimError) as duplicate:
        check_eligibility(order, [Claim("MILK", 1), Claim("MILK", 1)], AS_OF)
    assert (unknown.value.code, duplicate.value.code) == ("unknown_sku", "duplicate_sku")


# --- Gold membership ----------------------------------------------------------

@pytest.mark.parametrize("tier, valid_until, expected", [
    ("gold", AS_OF + timedelta(days=30), True),
    ("gold", AS_OF, True),                                  # expires exactly at as_of: still valid
    ("gold", AS_OF - timedelta(seconds=1), False),          # expired one second earlier
    ("gold", None, False),
    ("silver", AS_OF + timedelta(days=30), False),
    ("standard", None, False),
])
def test_gold_validity(tier, valid_until, expected):
    assert is_gold_active(customer(tier, valid_until), AS_OF) is expected


def test_date_only_expiry_is_valid_through_that_day():
    until = parse_valid_until("2026-12-01")
    assert is_gold_active(customer("gold", until), AS_OF)                       # same day, 10:00
    assert is_gold_active(customer("gold", until), datetime(2026, 12, 1, 23, 59, tzinfo=IST))
    assert not is_gold_active(customer("gold", until), datetime(2026, 12, 2, 0, 1, tzinfo=IST))


# --- escalation ---------------------------------------------------------------

def test_claim_of_exactly_5000_is_not_escalated_but_above_is():
    exactly = make_order([item("BIG", 1, 5000)])
    above = make_order([item("BIG", 1, "5000.01")])
    assert check_escalation(exactly, None, AS_OF, []).escalate is False
    result = check_escalation(above, None, AS_OF, [])
    assert (result.escalate, result.reasons) == (True, ("claim_value_above_limit",))


def test_claim_value_counts_coupon_and_whole_order_fee():
    # 5060 - 100 coupon + 40 fee = 5000 for the whole order, but the hamper alone is below the limit
    order = make_order([item("HAMPER", 1, 3060), item("CASHEW", 2, 1000)], coupon=100, fee=40)
    assert claim_value(order, None) == D("5000.00")
    # cashew share of the coupon: 100 * 2000 / 5060 = 39.53; partial claim, so no fee
    assert claim_value(order, [Claim("CASHEW", 2)]) == D("1960.47")


def test_claim_value_counts_ineligible_lines():
    order = make_order([item("BIG", 1, 5500, True)], delivered_ago=timedelta(hours=100))
    assert check_escalation(order, None, AS_OF, []).escalate is True


def test_repeat_refund_window_is_thirty_days_half_open():
    order = make_order([item("A", 1, 100)])
    start = AS_OF - timedelta(days=30)

    def refunds(*times):
        return [refund(10, t, f"O{n}", f"R{n}") for n, t in enumerate(times)]

    three = refunds(start, start + timedelta(days=10), AS_OF - timedelta(seconds=1))
    assert count_recent_refunds(three, AS_OF) == 3                       # start edge counts, as_of edge does not
    assert check_escalation(order, None, AS_OF, three).reasons == ("repeat_refunds",)

    too_old = refunds(start - timedelta(minutes=1), start + timedelta(days=5), start + timedelta(days=6))
    assert count_recent_refunds(too_old, AS_OF) == 2
    assert check_escalation(order, None, AS_OF, too_old).escalate is False

    at_as_of = refunds(start + timedelta(days=1), start + timedelta(days=2), AS_OF)
    assert count_recent_refunds(at_as_of, AS_OF) == 2


def test_two_recent_refunds_do_not_escalate():
    order = make_order([item("A", 1, 100)])
    two = [refund(10, AS_OF - timedelta(days=d), f"O{d}", f"R{d}") for d in (2, 9)]
    assert check_escalation(order, None, AS_OF, two).escalate is False


# --- combined assessment --------------------------------------------------------

def test_escalation_takes_precedence_over_instant_wallet():
    gold = customer("gold", AS_OF + timedelta(days=90))
    order = make_order([item("BIG", 1, 5400), item("TEA", 1, 200)], delivered_ago=timedelta(hours=18))
    result = assess_claim(order, gold, [Claim("BIG", 1)], AS_OF)
    assert (result.eligible, result.quote.amount, result.method) == (True, D("5400.00"), "escalated_review")


def test_refund_method_by_membership():
    order = make_order([item("MILK", 1, 60, True), item("TEA", 1, 120)])
    claim = [Claim("MILK", 1)]
    gold = customer("gold", AS_OF + timedelta(days=5))
    expired = customer("gold", AS_OF - timedelta(days=1))
    assert assess_claim(order, gold, claim, AS_OF).method == "instant_wallet"
    assert assess_claim(order, expired, claim, AS_OF).method == "standard"
    assert assess_claim(order, customer(), claim, AS_OF).method == "standard"


def test_ineligible_claim_has_no_method_and_no_amount():
    order = make_order([item("MILK", 1, 60, True)], delivered_ago=timedelta(hours=49))
    result = assess_claim(order, customer(), None, AS_OF)
    assert (result.eligible, result.quote.amount, result.method) == (False, D("0.00"), None)


# --- regressions found in the Phase 1A audit ------------------------------------------

def test_partial_line_breakdown_is_self_consistent():
    # Before the fix: share 0.34 rounded on its own, so 5.00 - 0.34 != 4.67.
    order = make_order([item("A", 2, 5), item("B", 1, 5)], coupon=1)
    (line,) = compute_refund(order, [Claim("A", 1)], AS_OF).lines
    assert (line.gross, line.coupon_share, line.net) == (D("5.00"), D("0.33"), D("4.67"))
    assert line.gross - line.coupon_share == line.net


def test_naive_delivery_time_is_treated_as_ist():
    order = Order("O1", "C1", datetime(2026, 11, 29, 10, 0), "delivered", D(0), D(0), (item("M", 1, 60, True),))
    assert check_eligibility(order, None, AS_OF)[0].eligible  # exactly 48 h in IST


@pytest.mark.parametrize("bad", [
    make_order([item("A", 1, 10)], coupon=-1),
    make_order([item("A", 1, 10)], fee=-5),
    make_order([OrderItem("A", "A", False, 0, D(10))]),
    make_order([OrderItem("A", "A", False, 2.0, D(10))]),
    make_order([item("A", 1, -10)]),
])
def test_invalid_stored_values_are_rejected(bad):
    with pytest.raises(PolicyDataError):
        check_eligibility(bad, None, AS_OF)
    with pytest.raises(PolicyDataError):
        claim_value(bad, None)


def test_coupon_is_rounded_to_paise_not_truncated():
    order = make_order([item("A", 1, 100), item("B", 1, 100)], coupon="10.005")  # rounds to 10.01
    assert sum(allocate_coupon(order).values()) == D("10.01")


def test_tier_comparison_ignores_case():
    assert is_gold_active(customer("Gold", AS_OF + timedelta(days=1)), AS_OF)
