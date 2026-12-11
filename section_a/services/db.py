"""SQLite access for Saathi Mart. All queries are parameterized."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from services.policy import (
    Customer,
    Order,
    OrderItem,
    Refund,
    parse_timestamp,
    parse_valid_until,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = PROJECT_ROOT / "data" / "saathi_mart.db"
DEFAULT_DOCS = PROJECT_ROOT / "data" / "docs"

# The schema required by the assignment, unchanged.
SCHEMA = """
CREATE TABLE customers (
    customer_id      TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    tier             TEXT NOT NULL CHECK (tier IN ('gold', 'silver', 'standard')),
    tier_valid_until TEXT
);
CREATE TABLE orders (
    order_id         TEXT PRIMARY KEY,
    customer_id      TEXT NOT NULL REFERENCES customers (customer_id),
    delivered_at     TEXT,
    status           TEXT NOT NULL,
    coupon_inr       REAL NOT NULL DEFAULT 0,
    delivery_fee_inr REAL NOT NULL DEFAULT 0
);
CREATE TABLE order_items (
    order_id       TEXT NOT NULL REFERENCES orders (order_id),
    sku            TEXT NOT NULL,
    name           TEXT NOT NULL,
    perishable     INTEGER NOT NULL CHECK (perishable IN (0, 1)),
    qty            INTEGER NOT NULL CHECK (qty > 0),
    unit_price_inr REAL NOT NULL,
    PRIMARY KEY (order_id, sku)
);
CREATE TABLE refunds (
    refund_id  TEXT PRIMARY KEY,
    order_id   TEXT NOT NULL REFERENCES orders (order_id),
    amount_inr REAL NOT NULL,
    created_at TEXT NOT NULL
);
"""


def db_path() -> Path:
    """DATA_DB if set and non-empty, else the bundled database."""
    return Path(os.environ.get("DATA_DB") or DEFAULT_DB)


def docs_dir() -> Path:
    """DOCS_DIR if set and non-empty, else the bundled articles."""
    return Path(os.environ.get("DOCS_DIR") or DEFAULT_DOCS)


def open_db(path: str | Path | None = None):
    """Open a read connection for use in a `with` block; always closed on exit."""
    target = Path(path) if path else db_path()
    if not target.is_file():
        raise FileNotFoundError(f"database not found: {target}")
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return closing(conn)


def _dec(value: float | int | str) -> Decimal:
    return Decimal(str(value))


def _customer(row: sqlite3.Row) -> Customer:
    until = row["tier_valid_until"]
    return Customer(row["customer_id"], row["name"], row["tier"], parse_valid_until(until) if until else None)


def _refund(row: sqlite3.Row) -> Refund:
    return Refund(row["refund_id"], row["order_id"], _dec(row["amount_inr"]), parse_timestamp(row["created_at"]))


def _order(conn: sqlite3.Connection, row: sqlite3.Row) -> Order:
    items = conn.execute(
        "SELECT sku, name, perishable, qty, unit_price_inr FROM order_items WHERE order_id = ? ORDER BY rowid",
        (row["order_id"],),
    ).fetchall()
    delivered = row["delivered_at"]
    return Order(
        order_id=row["order_id"],
        customer_id=row["customer_id"],
        delivered_at=parse_timestamp(delivered) if delivered else None,
        status=row["status"],
        coupon=_dec(row["coupon_inr"]),
        delivery_fee=_dec(row["delivery_fee_inr"]),
        items=tuple(
            OrderItem(i["sku"], i["name"], bool(i["perishable"]), i["qty"], _dec(i["unit_price_inr"])) for i in items
        ),
    )


def get_customer(conn: sqlite3.Connection, customer_id: str) -> Customer | None:
    row = conn.execute("SELECT * FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
    return _customer(row) if row else None


def find_customers_by_name(conn: sqlite3.Connection, name: str) -> list[Customer]:
    rows = conn.execute(
        "SELECT * FROM customers WHERE name = ? COLLATE NOCASE ORDER BY customer_id", (name.strip(),)
    ).fetchall()
    return [_customer(r) for r in rows]


def get_order(conn: sqlite3.Connection, order_id: str) -> Order | None:
    row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
    return _order(conn, row) if row else None


def list_orders(conn: sqlite3.Connection, customer_id: str) -> list[Order]:
    rows = conn.execute("SELECT * FROM orders WHERE customer_id = ? ORDER BY order_id", (customer_id,)).fetchall()
    return [_order(conn, r) for r in rows]


def refunds_for_order(conn: sqlite3.Connection, order_id: str) -> list[Refund]:
    rows = conn.execute(
        "SELECT * FROM refunds WHERE order_id = ? ORDER BY created_at, refund_id", (order_id,)
    ).fetchall()
    return [_refund(r) for r in rows]


def refunds_for_customer(conn: sqlite3.Connection, customer_id: str) -> list[Refund]:
    rows = conn.execute(
        "SELECT r.* FROM refunds r JOIN orders o ON o.order_id = r.order_id "
        "WHERE o.customer_id = ? ORDER BY r.created_at, r.refund_id",
        (customer_id,),
    ).fetchall()
    return [_refund(r) for r in rows]
