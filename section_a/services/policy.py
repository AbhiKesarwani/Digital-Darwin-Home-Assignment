"""Deterministic refund rules for Saathi Mart.

Pure functions over authoritative, database-derived values; no I/O, no LLM.
All money is Decimal rounded half-up to paise. Assumptions that go beyond the
assignment text are listed in DESIGN.md ("Assumptions").
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal
from typing import Sequence

IST = timezone(timedelta(hours=5, minutes=30), "IST")

PERISHABLE_WINDOW = timedelta(hours=48)
STANDARD_WINDOW = timedelta(days=7)
ESCALATION_AMOUNT = Decimal("5000")  # strictly above escalates
HISTORY_WINDOW = timedelta(days=30)
HISTORY_LIMIT = 3  # a 4th refund in the window escalates

PAISE = Decimal("0.01")


class PolicyDataError(ValueError):
    """Stored data is inconsistent; the caller should abstain, not guess."""


class ClaimError(ValueError):
    """The claim cannot be evaluated as given.

    code: unknown_sku | duplicate_sku | invalid_quantity | quantity_required
    """

    def __init__(self, code: str, sku: str | None = None) -> None:
        super().__init__(f"{code}: {sku}" if sku else code)
        self.code = code
        self.sku = sku


@dataclass(frozen=True)
class OrderItem:
    sku: str
    name: str
    perishable: bool
    qty: int
    unit_price: Decimal


@dataclass(frozen=True)
class Order:
    order_id: str
    customer_id: str
    delivered_at: datetime | None
    status: str
    coupon: Decimal
    delivery_fee: Decimal
    items: tuple[OrderItem, ...]


@dataclass(frozen=True)
class Customer:
    customer_id: str
    name: str
    tier: str
    tier_valid_until: datetime | None


@dataclass(frozen=True)
class Refund:
    refund_id: str
    order_id: str
    amount: Decimal
    created_at: datetime


@dataclass(frozen=True)
class Claim:
    """One claimed line. qty=None means the customer did not say how many."""

    sku: str
    qty: int | None = None


@dataclass(frozen=True)
class ItemCheck:
    sku: str
    qty: int
    eligible: bool
    reason: str  # within_window | window_expired | not_delivered | cancelled | delivered_after_as_of
    window_hours: int
    elapsed_hours: Decimal | None


@dataclass(frozen=True)
class RefundLine:
    sku: str
    qty: int
    gross: Decimal
    coupon_share: Decimal
    net: Decimal
    eligible: bool


@dataclass(frozen=True)
class RefundQuote:
    lines: tuple[RefundLine, ...]
    items_amount: Decimal
    delivery_fee_amount: Decimal
    amount: Decimal
    whole_order: bool
    capped: bool  # reduced to what is still refundable on the order


@dataclass(frozen=True)
class Escalation:
    escalate: bool
    reasons: tuple[str, ...]  # claim_value_above_limit | repeat_refunds
    claim_value: Decimal
    recent_refund_count: int


@dataclass(frozen=True)
class Assessment:
    checks: tuple[ItemCheck, ...]
    quote: RefundQuote
    escalation: Escalation
    eligible: bool
    method: str | None  # instant_wallet | standard | escalated_review | None


# --- time handling ---------------------------------------------------------

def as_aware(moment: datetime) -> datetime:
    """Timestamps without an offset are interpreted as IST."""
    return moment if moment.tzinfo else moment.replace(tzinfo=IST)


def parse_timestamp(value: str) -> datetime:
    return as_aware(datetime.fromisoformat(value.strip().replace("Z", "+00:00")))


def parse_valid_until(value: str) -> datetime:
    """A bare date means valid through the end of that day (IST)."""
    text = value.strip()
    if len(text) == 10:
        return datetime.combine(date.fromisoformat(text), time.max, tzinfo=IST)
    return parse_timestamp(text)


# --- money -----------------------------------------------------------------

def money(value: Decimal) -> Decimal:
    return value.quantize(PAISE, rounding=ROUND_HALF_UP)


def line_total(item: OrderItem) -> Decimal:
    return item.unit_price * item.qty


def paid_total(order: Order) -> Decimal:
    return sum((line_total(i) for i in order.items), Decimal(0)) - order.coupon + order.delivery_fee


def allocate_coupon(order: Order) -> dict[str, Decimal]:
    """Split the coupon over all lines in proportion to qty x unit price.

    Whole paise are allocated by the largest-remainder method, so the shares
    always add up to the coupon exactly.
    """
    weights = {i.sku: line_total(i) for i in order.items}
    total = sum(weights.values(), Decimal(0))
    if order.coupon > total:
        raise PolicyDataError(f"{order.order_id}: coupon exceeds item total")
    if order.coupon == 0 or total == 0:
        return {sku: Decimal("0.00") for sku in weights}

    coupon_paise = int(money(order.coupon) * 100)
    exact = {sku: coupon_paise * w / total for sku, w in weights.items()}
    floors = {sku: int(v.to_integral_value(rounding=ROUND_FLOOR)) for sku, v in exact.items()}
    leftover = coupon_paise - sum(floors.values())
    by_remainder = sorted(exact, key=lambda s: exact[s] - floors[s], reverse=True)  # stable on ties
    for sku in by_remainder[:leftover]:
        floors[sku] += 1
    return {sku: Decimal(p) / 100 for sku, p in floors.items()}


# --- claims ----------------------------------------------------------------

def resolve_claims(order: Order, claims: Sequence[Claim] | None) -> list[tuple[OrderItem, int]]:
    """Match claims to order lines. No claims means the whole order."""
    by_sku: dict[str, OrderItem] = {}
    for item in order.items:
        if item.sku in by_sku:
            raise PolicyDataError(f"{order.order_id}: duplicate sku {item.sku}")
        by_sku[item.sku] = item
    if not claims:
        return [(i, i.qty) for i in order.items]

    resolved: dict[str, int] = {}
    for claim in claims:
        item = by_sku.get(claim.sku)
        if item is None:
            raise ClaimError("unknown_sku", claim.sku)
        if claim.sku in resolved:
            raise ClaimError("duplicate_sku", claim.sku)
        qty = claim.qty
        if qty is None:
            if item.qty > 1:
                raise ClaimError("quantity_required", claim.sku)  # unit count changes the amount
            qty = 1
        if isinstance(qty, bool) or not isinstance(qty, int) or not 1 <= qty <= item.qty:
            raise ClaimError("invalid_quantity", claim.sku)
        resolved[claim.sku] = qty
    return [(by_sku[sku], qty) for sku, qty in resolved.items()]


def covers_whole_order(order: Order, resolved: list[tuple[OrderItem, int]]) -> bool:
    return len(resolved) == len(order.items) and all(q == i.qty for i, q in resolved)


# --- eligibility -----------------------------------------------------------

def _window(item: OrderItem) -> timedelta:
    return PERISHABLE_WINDOW if item.perishable else STANDARD_WINDOW


def _check_item(order: Order, item: OrderItem, qty: int, as_of: datetime) -> ItemCheck:
    window = _window(item)
    hours = int(window.total_seconds() // 3600)
    if order.status == "cancelled":
        return ItemCheck(item.sku, qty, False, "cancelled", hours, None)
    if order.delivered_at is None:
        return ItemCheck(item.sku, qty, False, "not_delivered", hours, None)
    elapsed = as_of - as_aware(order.delivered_at)
    elapsed_hours = Decimal(elapsed.total_seconds()) / 3600
    if elapsed < timedelta(0):
        return ItemCheck(item.sku, qty, False, "delivered_after_as_of", hours, elapsed_hours)
    # Inclusive edge: exactly 48 h / 7 d after delivery is still within the window.
    within = elapsed <= window
    return ItemCheck(item.sku, qty, within, "within_window" if within else "window_expired", hours, elapsed_hours)


def _validate_order(order: Order) -> None:
    if order.coupon < 0 or order.delivery_fee < 0:
        raise PolicyDataError(f"{order.order_id}: negative coupon or delivery fee")
    for item in order.items:
        if isinstance(item.qty, bool) or not isinstance(item.qty, int) or item.qty < 1 or item.unit_price < 0:
            raise PolicyDataError(f"{order.order_id}: invalid quantity or price for {item.sku}")
    if order.status == "delivered" and order.delivered_at is None:
        raise PolicyDataError(f"{order.order_id}: status delivered but delivered_at is missing")
    if order.status == "cancelled" and order.delivered_at is not None:
        raise PolicyDataError(f"{order.order_id}: cancelled order has a delivery time")


def check_eligibility(order: Order, claims: Sequence[Claim] | None, as_of: datetime) -> list[ItemCheck]:
    _validate_order(order)
    as_of = as_aware(as_of)
    return [_check_item(order, item, qty, as_of) for item, qty in resolve_claims(order, claims)]


# --- amount ----------------------------------------------------------------

def _refund_lines(order: Order, resolved: list[tuple[OrderItem, int]], eligible: dict[str, bool]) -> list[RefundLine]:
    shares = allocate_coupon(order)
    lines = []
    for item, qty in resolved:
        gross_full = line_total(item)
        net_full = gross_full - shares[item.sku]
        if qty == item.qty:
            gross, net = gross_full, net_full
        else:
            gross = money(item.unit_price * qty)
            net = money(net_full * qty / item.qty)
        # Derived from net so every breakdown line satisfies gross - share = net.
        share = gross - net
        lines.append(RefundLine(item.sku, qty, gross, share, net, eligible[item.sku]))
    return lines


def compute_refund(
    order: Order,
    claims: Sequence[Claim] | None,
    as_of: datetime,
    order_refunds: Sequence[Refund] = (),
) -> RefundQuote:
    """Refund for the eligible claimed lines.

    The delivery fee is added only when every unit of every line is claimed and
    eligible and nothing on the order was refunded before. The result is capped
    at what is still refundable (amount paid minus earlier refunds).
    """
    checks = check_eligibility(order, claims, as_of)
    resolved = resolve_claims(order, claims)
    lines = _refund_lines(order, resolved, {c.sku: c.eligible for c in checks})

    items_amount = sum((ln.net for ln in lines if ln.eligible), Decimal(0))
    whole = covers_whole_order(order, resolved) and all(c.eligible for c in checks) and not order_refunds
    fee = order.delivery_fee if whole else Decimal(0)

    uncapped = items_amount + fee
    refundable = max(paid_total(order) - sum((r.amount for r in order_refunds), Decimal(0)), Decimal(0))
    amount = min(uncapped, refundable)
    return RefundQuote(tuple(lines), money(items_amount), money(fee), money(amount), whole, amount < uncapped)


# --- escalation and method ---------------------------------------------------

def claim_value(order: Order, claims: Sequence[Claim] | None, order_refunds: Sequence[Refund] = ()) -> Decimal:
    """Claimed value after coupon, plus the delivery fee for a whole-order claim.

    Counted whether or not the lines are eligible: the threshold is about the
    size of the claim being made.
    """
    _validate_order(order)
    resolved = resolve_claims(order, claims)
    lines = _refund_lines(order, resolved, {i.sku: True for i in order.items})
    value = sum((ln.net for ln in lines), Decimal(0))
    if covers_whole_order(order, resolved) and not order_refunds:
        value += order.delivery_fee
    return money(value)


def recent_refunds(refunds: Sequence[Refund], as_of: datetime) -> list[Refund]:
    """Refunds created in [as_of - 30 days, as_of)."""
    as_of = as_aware(as_of)
    start = as_of - HISTORY_WINDOW
    return [r for r in refunds if start <= as_aware(r.created_at) < as_of]


def count_recent_refunds(refunds: Sequence[Refund], as_of: datetime) -> int:
    return len(recent_refunds(refunds, as_of))


def check_escalation(
    order: Order,
    claims: Sequence[Claim] | None,
    as_of: datetime,
    customer_refunds: Sequence[Refund],
    order_refunds: Sequence[Refund] = (),
) -> Escalation:
    value = claim_value(order, claims, order_refunds)
    recent = count_recent_refunds(customer_refunds, as_of)
    reasons = []
    if value > ESCALATION_AMOUNT:
        reasons.append("claim_value_above_limit")
    if recent >= HISTORY_LIMIT:
        reasons.append("repeat_refunds")
    return Escalation(bool(reasons), tuple(reasons), value, recent)


def is_gold_active(customer: Customer, as_of: datetime) -> bool:
    """Gold with tier_valid_until on or after as_of."""
    return (
        customer.tier.strip().lower() == "gold"
        and customer.tier_valid_until is not None
        and customer.tier_valid_until >= as_aware(as_of)
    )


def assess_claim(
    order: Order,
    customer: Customer,
    claims: Sequence[Claim] | None,
    as_of: datetime,
    order_refunds: Sequence[Refund] = (),
    customer_refunds: Sequence[Refund] = (),
) -> Assessment:
    """Eligibility, amount, escalation and refund method for one claim."""
    checks = check_eligibility(order, claims, as_of)
    quote = compute_refund(order, claims, as_of, order_refunds)
    escalation = check_escalation(order, claims, as_of, customer_refunds, order_refunds)
    eligible = any(c.eligible for c in checks) and quote.amount > 0

    method = None
    if eligible:
        if escalation.escalate:
            method = "escalated_review"  # escalation takes precedence over instant refunds
        elif is_gold_active(customer, as_of):
            method = "instant_wallet"
        else:
            method = "standard"
    return Assessment(tuple(checks), quote, escalation, eligible, method)
