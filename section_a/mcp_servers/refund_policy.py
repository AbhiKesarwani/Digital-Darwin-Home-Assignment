"""refund_policy MCP server: refund eligibility, amount and escalation. Run with `python -m mcp_servers.refund_policy`.

A thin adapter over services/policy.py. Prices, quantities, coupon, delivery fee,
membership and refund history are read from DATA_DB; the caller supplies only the
order ID, the claimed SKUs and quantities, and the case timestamp (as_of). Nothing
here issues a refund: every result is a calculation.
"""

from decimal import Decimal
from typing import Any

from mcp.server import MCPServer
from pydantic import BaseModel, StrictInt

from mcp_servers._common import (
    REFUND_RECORDS_NOTE, InputError, amount, announce, clean_id, configure_logging, iso, parse_as_of, require_database, reply, tool,
)
from services.db import get_customer, get_order, open_db, refunds_for_customer, refunds_for_order
from services.policy import (
    ESCALATION_AMOUNT, HISTORY_LIMIT, HISTORY_WINDOW, Claim, Order, Refund,
    assess_claim, is_gold_active, paid_total, recent_refunds,
)

MAX_LISTED_REFUNDS = 20
NOT_EXECUTED = "Calculation only: no refund has been issued and no payment has been made."


class ClaimItem(BaseModel):
    """One claimed order line."""

    sku: str
    qty: StrictInt | None = None  # null when the customer did not say how many


def _claims(items: list[ClaimItem] | None) -> list[Claim] | None:
    """None means the whole order. An empty list is rejected: it is ambiguous."""
    if items is None:
        return None
    if not items:
        raise InputError("empty_items", "items must not be empty; omit items to claim the whole order")
    return [Claim(clean_id(i.sku, "sku"), i.qty) for i in items]


def _context(order_id: str, as_of: str):
    """Load the order, its customer and both refund histories, or return a not_found reply."""
    when = parse_as_of(as_of)
    oid = clean_id(order_id, "order_id")
    with open_db() as conn:
        order = get_order(conn, oid)
        if order is None:
            return None, reply("not_found", order_id=oid, message="no such order")
        customer = get_customer(conn, order.customer_id)
        if customer is None:
            return None, reply("data_error", code="orphan_order", order_id=oid,
                               message="the order's customer record is missing")
        # Refunds created at or after as_of did not exist yet: they must not change the balance, the whole-order
        # test, the delivery fee, the escalation count or the evidence.
        return (when, order, customer, refunds_for_order(conn, oid, when),
                refunds_for_customer(conn, customer.customer_id, when)), None


def _assess(order_id: str, as_of: str, items: list[ClaimItem] | None):
    claims = _claims(items)
    loaded, early = _context(order_id, as_of)
    if early:
        return None, early
    when, order, customer, order_refunds, customer_refunds = loaded
    result = assess_claim(order, customer, claims, when, order_refunds, customer_refunds)
    return (when, order, customer, order_refunds, customer_refunds, claims, result), None


def _header(order: Order, when) -> dict[str, Any]:
    return {"order_id": order.order_id, "customer_id": order.customer_id, "as_of": iso(when),
            "order_status": order.status, "delivered_at": iso(order.delivered_at)}


def _listed(refunds: list[Refund]) -> list[dict[str, Any]]:
    return [{"refund_id": r.refund_id, "order_id": r.order_id, "amount_inr": amount(r.amount),
             "created_at": iso(r.created_at)} for r in refunds[:MAX_LISTED_REFUNDS]]


def create_server() -> MCPServer:
    server = MCPServer(
        "refund_policy",
        instructions=(
            "Deterministic Saathi Mart refund rules. Give the order_id, the time of the request (as_of), and the "
            "claimed items. Prices and history come from the database. Results are calculations, not payments."
        ),
        log_level="WARNING",
    )

    @server.tool()
    @tool
    def check_refund_eligibility(order_id: str, as_of: str, items: list[ClaimItem] | None = None) -> dict[str, Any]:
        """Check whether the claimed items of an order are inside their refund window.

        Perishable items: within 48 hours of delivery; others: within 7 days (counted from the
        delivery time to the time of the request, edges included). items is a list of {sku, qty}; omit it to claim the
        whole order. qty may be null only for a line with a single unit. Each line gets eligible,
        a reason (within_window, window_expired, not_delivered, cancelled, delivered_after_as_of)
        and its window. status 'needs_quantity' means a multi-unit line has no stated count: ask
        the customer. status 'not_found' means no such order.
        """
        loaded, early = _assess(order_id, as_of, items)
        if early:
            return early
        when, order, _customer, _of, _cf, claims, result = loaded
        names = {i.sku: (i.name, i.perishable) for i in order.items}
        return reply(
            **_header(order, when),
            claim_scope="whole_order" if claims is None else "items",
            items=[{"sku": c.sku, "name": names[c.sku][0], "qty": c.qty, "perishable": names[c.sku][1],
                    "eligible": c.eligible, "reason": c.reason, "window_hours": c.window_hours,
                    "elapsed_hours": None if c.elapsed_hours is None else f"{c.elapsed_hours:.2f}"}
                   for c in result.checks],
            any_eligible=any(c.eligible for c in result.checks),
            all_eligible=all(c.eligible for c in result.checks),
            evidence=[f"orders:{order.order_id}"],
        )

    @server.tool()
    @tool
    def compute_refund_amount(order_id: str, as_of: str, items: list[ClaimItem] | None = None) -> dict[str, Any]:
        """Compute the refund for the eligible claimed items, from the stored prices.

        The coupon is shared across all items of the order in proportion to price. The delivery fee
        is included only when the whole order is refunded (every unit, every item eligible, nothing
        refunded before). The amount never exceeds what was paid minus earlier refunds. Returns the
        total, a per-line breakdown and whether the customer's Gold membership is valid at the time of the request
        (gold_active). Amounts are strings in rupees. Same items/qty rules as check_refund_eligibility.
        """
        loaded, early = _assess(order_id, as_of, items)
        if early:
            return early
        when, order, customer, order_refunds, _cf, _claims_used, result = loaded
        quote = result.quote
        return reply(
            **_header(order, when),
            eligible=result.eligible,
            refund_amount_inr=amount(quote.amount),
            items_amount_inr=amount(quote.items_amount),
            delivery_fee_refund_inr=amount(quote.delivery_fee_amount),
            whole_order=quote.whole_order,
            capped_to_refundable=quote.capped,
            paid_total_inr=amount(paid_total(order)),
            already_refunded_inr=amount(sum((r.amount for r in order_refunds), Decimal(0))),
            coupon_inr=amount(order.coupon),
            lines=[{"sku": ln.sku, "qty": ln.qty, "eligible": ln.eligible, "gross_inr": amount(ln.gross),
                    "coupon_share_inr": amount(ln.coupon_share), "net_inr": amount(ln.net)} for ln in quote.lines],
            gold_active=is_gold_active(customer, when),
            note=NOT_EXECUTED,
            evidence=[f"orders:{order.order_id}", *[f"refunds:{r.refund_id}" for r in order_refunds]],
            **({"refund_records_note": REFUND_RECORDS_NOTE} if order_refunds else {}),
        )

    @server.tool()
    @tool
    def escalation_check(order_id: str, as_of: str, items: list[ClaimItem] | None = None) -> dict[str, Any]:
        """Decide whether the claim must be escalated to a senior team.

        Escalate when the claim value (claimed items after coupon, plus the delivery fee for a
        whole-order claim) is above 5000 rupees, or when this would be the 4th refund for the
        customer, counting refunds on any order created in the 30 days before the request. Returns the
        reasons, the claim value, the refunds counted, and refund_method: instant_wallet (valid
        Gold, not escalated), standard, escalated_review (never instant), or null when nothing is
        refundable. Same items/qty rules as check_refund_eligibility.
        """
        loaded, early = _assess(order_id, as_of, items)
        if early:
            return early
        when, order, customer, _of, customer_refunds, _claims_used, result = loaded
        esc = result
        counted = recent_refunds(customer_refunds, when)
        return reply(
            **_header(order, when),
            escalate=esc.escalation.escalate,
            reasons=list(esc.escalation.reasons),
            claim_value_inr=amount(esc.escalation.claim_value),
            amount_threshold_inr=amount(ESCALATION_AMOUNT),
            recent_refund_count=esc.escalation.recent_refund_count,
            repeat_refund_limit=HISTORY_LIMIT,
            history_window={"start": iso(when - HISTORY_WINDOW), "end_exclusive": iso(when)},
            recent_refunds=_listed(counted),
            gold_active=is_gold_active(customer, when),
            eligible=esc.eligible,
            refund_method=esc.method,
            note=NOT_EXECUTED,
            evidence=[f"orders:{order.order_id}", *[f"refunds:{r.refund_id}" for r in counted[:MAX_LISTED_REFUNDS]]],
        )

    return server


def main() -> None:
    configure_logging()
    path = require_database("refund_policy")
    announce("refund_policy", db=path)
    create_server().run("stdio")


if __name__ == "__main__":
    main()
