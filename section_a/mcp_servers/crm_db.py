"""crm_db MCP server: read-only customer, order and refund records. Run with `python -m mcp_servers.crm_db`.

Reads the SQLite file named by DATA_DB. The connection is read-only, so the
server can neither create nor change a database; a missing file stops startup.
A match on name and order ID identifies a customer for support purposes only.
It is not authentication, and order details are returned for the order's owner ID only.
"""

from decimal import Decimal
from typing import Any

from mcp.server import MCPServer

from mcp_servers._common import (
    REFUND_RECORDS_NOTE, InputError, amount, announce, bounded, clean_id, configure_logging, iso, parse_as_of,
    require_database, reply, tool,
)
from services.db import (
    find_customers_by_name, get_customer, get_order, list_orders, open_db, refunds_for_customer, refunds_for_order,
)
from services.policy import Customer, Order, Refund, is_gold_active, line_total, paid_total

MAX_CANDIDATES = 5
MAX_ORDER_LIST = 50
MAX_REFUND_LIST = 200


def _customer(customer: Customer, as_of: Any = None) -> dict[str, Any]:
    data = {
        "customer_id": customer.customer_id,
        "name": customer.name,
        "tier": customer.tier,
        # Effective end of membership: a bare date in the database means the end of that day (IST).
        "tier_valid_until": iso(customer.tier_valid_until),
        "evidence": [f"customers:{customer.customer_id}"],
    }
    if as_of is not None:
        data["gold_active"] = is_gold_active(customer, parse_as_of(as_of))
    return data


def _refund_row(refund: Refund) -> dict[str, Any]:
    return {"refund_id": refund.refund_id, "order_id": refund.order_id, "amount_inr": amount(refund.amount),
            "created_at": iso(refund.created_at), "evidence": f"refunds:{refund.refund_id}"}


def _order_summary(order: Order) -> dict[str, Any]:
    return {
        "order_id": order.order_id,
        "status": order.status,
        "delivered_at": iso(order.delivered_at),
        "item_names": [i.name for i in order.items][:8],
        "item_count": len(order.items),
        "items_total_inr": amount(sum((line_total(i) for i in order.items), Decimal(0))),
        "coupon_inr": amount(order.coupon),
        "delivery_fee_inr": amount(order.delivery_fee),
    }


def create_server() -> MCPServer:
    server = MCPServer(
        "crm_db",
        instructions="Read-only Saathi Mart customer, order and refund records. Amounts are strings in rupees.",
        log_level="WARNING",
    )

    @server.tool()
    @tool
    def customer_get(customer_id: str | None = None, name: str | None = None,
                     as_of: str | None = None) -> dict[str, Any]:
        """Look up a customer by customer_id or by full name (not both required).

        With a name, an exact case-insensitive match is used: status 'ambiguous' lists the
        candidates when several customers share it, 'not_found' when none does. With both
        arguments, the customer_id is looked up and name_matches says whether the name agrees.
        Returns tier and tier_valid_until (the last moment the membership is valid) and, when the
        request time is known, gold_active: whether a gold membership is valid at that time.
        """
        if customer_id is None and name is None:
            raise InputError("missing_argument", "give customer_id or name")
        with open_db() as conn:
            if customer_id is not None:
                found = get_customer(conn, clean_id(customer_id, "customer_id"))
                if found is None:
                    return reply("not_found", customer_id=customer_id.strip(), message="no such customer")
                data = _customer(found, as_of)
                if name is not None:
                    data["name_matches"] = " ".join(name.split()).casefold() == " ".join(found.name.split()).casefold()
                return reply(customer=data)
            wanted = " ".join(clean_id(name, "name").split())
            matches = find_customers_by_name(conn, wanted)
        if not matches:
            return reply("not_found", name=wanted, message="no customer with that name")
        if len(matches) > 1:
            return reply("ambiguous", name=wanted, count=len(matches),
                         candidates=[{"customer_id": c.customer_id, "name": c.name} for c in matches[:MAX_CANDIDATES]],
                         message="several customers share this name; identify one by customer_id or order_id")
        return reply(customer=_customer(matches[0], as_of))

    @server.tool()
    @tool
    def orders_list(customer_id: str, limit: int = 20) -> dict[str, Any]:
        """List a customer's orders, newest first, as short summaries (use order_get for items).

        limit is 1 to 50 (default 20). total_orders is always the full count and truncated says
        whether older orders were left out. status 'not_found' means no such customer.
        """
        cid = clean_id(customer_id, "customer_id")
        cap = bounded(limit, "limit", 20, MAX_ORDER_LIST)
        with open_db() as conn:
            if get_customer(conn, cid) is None:
                return reply("not_found", customer_id=cid, message="no such customer")
            orders = list_orders(conn, cid)
        # Orders still in transit (no delivery time) sort first, then newest delivery.
        orders.sort(key=lambda o: (o.delivered_at is not None, -(o.delivered_at.timestamp() if o.delivered_at else 0),
                                   o.order_id))
        shown = orders[:cap]
        return reply(customer_id=cid, total_orders=len(orders), returned=len(shown), truncated=len(orders) > len(shown),
                     orders=[_order_summary(o) for o in shown], evidence=[f"orders:{o.order_id}" for o in shown])

    @server.tool()
    @tool
    def order_get(order_id: str, as_of: str | None = None) -> dict[str, Any]:
        """Get one order in full: owner customer_id, status, delivered_at, coupon, delivery fee,
        every item (sku, name, perishable, qty, unit price) and the refunds already recorded on it.
        With as_of (the runtime supplies it), refunds created at or after that moment are left out: they
        did not exist when the request was made.

        Compare customer_id with the customer you identified before sharing details.
        status 'not_found' means no such order.
        """
        oid = clean_id(order_id, "order_id")
        when = parse_as_of(as_of) if as_of is not None else None
        with open_db() as conn:
            order = get_order(conn, oid)
            if order is None:
                return reply("not_found", order_id=oid, message="no such order")
            refunds = refunds_for_order(conn, oid, when)
        refunded = sum((r.amount for r in refunds), Decimal(0))
        paid = paid_total(order)
        return reply(
            order={
                **_order_summary(order),
                "customer_id": order.customer_id,
                "items": [{"sku": i.sku, "name": i.name, "perishable": i.perishable, "qty": i.qty,
                           "unit_price_inr": amount(i.unit_price), "line_total_inr": amount(line_total(i))}
                          for i in order.items],
                "paid_total_inr": amount(paid),
                "refunds": [_refund_row(r) for r in refunds],
                "refunded_total_inr": amount(refunded),
                "refundable_remaining_inr": amount(max(paid - refunded, Decimal(0))),
            },
            evidence=[f"orders:{order.order_id}", *[f"refunds:{r.refund_id}" for r in refunds]],
            **({"refund_records_note": REFUND_RECORDS_NOTE} if refunds else {}),
        )

    @server.tool()
    @tool
    def refunds_list(customer_id: str | None = None, order_id: str | None = None,
                     limit: int = 100, as_of: str | None = None) -> dict[str, Any]:
        """List recorded refunds, newest first, for one customer (across all their orders) or one order.

        Give exactly one of customer_id or order_id. limit is 1 to 200 (default 100); total_count and
        total_amount_inr always cover every matching refund, and truncated says whether rows were left
        out. A recorded refund is a record only: it does not prove money was credited.
        With as_of (the runtime supplies it), refunds created at or after that moment are not listed or counted.
        """
        if (customer_id is None) == (order_id is None):
            raise InputError("invalid_argument", "give exactly one of customer_id or order_id")
        cap = bounded(limit, "limit", 100, MAX_REFUND_LIST)
        when = parse_as_of(as_of) if as_of is not None else None
        with open_db() as conn:
            if customer_id is not None:
                scope, key = "customer", clean_id(customer_id, "customer_id")
                if get_customer(conn, key) is None:
                    return reply("not_found", customer_id=key, message="no such customer")
                refunds = refunds_for_customer(conn, key, when)
            else:
                scope, key = "order", clean_id(order_id, "order_id")
                if get_order(conn, key) is None:
                    return reply("not_found", order_id=key, message="no such order")
                refunds = refunds_for_order(conn, key, when)
        refunds.sort(key=lambda r: (-r.created_at.timestamp(), r.refund_id))
        shown = refunds[:cap]
        return reply(scope=scope, id=key, total_count=len(refunds),
                     total_amount_inr=amount(sum((r.amount for r in refunds), Decimal(0))),
                     returned=len(shown), truncated=len(refunds) > len(shown),
                     refunds=[_refund_row(r) for r in shown])

    return server


def main() -> None:
    configure_logging()
    path = require_database("crm_db")
    announce("crm_db", db=path)
    create_server().run("stdio")


if __name__ == "__main__":
    main()
