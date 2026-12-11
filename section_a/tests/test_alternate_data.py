"""The data and policy layers must work on an evaluator's database and documents.

The fixture uses unfamiliar IDs, paise prices, untyped columns (so values keep
the storage class they were inserted with), a timestamp without an offset and
a bare membership date. Expected values were calculated by hand.
"""

import sqlite3
from datetime import datetime
from decimal import Decimal as D

import pytest

from services.db import db_path, docs_dir, get_customer, get_order, open_db, refunds_for_customer, refunds_for_order
from services.policy import Claim, IST, allocate_coupon, assess_claim, check_eligibility, compute_refund

AS_OF = datetime(2026, 3, 6, 12, 0, tzinfo=IST)

# Assignment column names, but no declared types: nothing is coerced on insert.
UNTYPED_SCHEMA = """
CREATE TABLE customers (customer_id, name, tier, tier_valid_until);
CREATE TABLE orders (order_id, customer_id, delivered_at, status, coupon_inr, delivery_fee_inr);
CREATE TABLE order_items (order_id, sku, name, perishable, qty, unit_price_inr);
CREATE TABLE refunds (refund_id, order_id, amount_inr, created_at);
"""


@pytest.fixture
def alternate_db(tmp_path, monkeypatch):
    path = tmp_path / "evaluator.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(UNTYPED_SCHEMA)
    conn.execute("INSERT INTO customers VALUES ('U-42', 'Leela Varma', 'gold', '2026-04-01')")
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", [
        ("ZX-9001", "U-42", "2026-03-05 18:30:00", "delivered", 55, 19.5),   # no offset: IST
        ("ZX-9002", "U-42", None, "cancelled", 0, 0),
    ])
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?)", [
        ("ZX-9001", "veg-77", "Methi Bunch Large", "1", 3.0, 33.33),         # TEXT flag, REAL qty
        ("ZX-9001", "dry-12", "Kaju 500g", "0", 1, "450.01"),               # TEXT '0' must be False
        ("ZX-9002", "dry-12", "Kaju 500g", 0, 1, 450.01),
    ])
    conn.execute("INSERT INTO refunds VALUES ('RF-1', 'ZX-9001', 20, '2026-03-06T09:00:00+05:30')")
    conn.commit()
    conn.close()

    docs = tmp_path / "kb"
    docs.mkdir()
    (docs / "KB-901.md").write_text("Refunds for fresh items: 48 hours.\n", encoding="utf-8")
    monkeypatch.setenv("DATA_DB", str(path))
    monkeypatch.setenv("DOCS_DIR", str(docs))
    return path


def test_configured_paths_are_used(alternate_db):
    assert db_path() == alternate_db
    assert [p.name for p in docs_dir().glob("*.md")] == ["KB-901.md"]


def test_rows_are_read_with_correct_types(alternate_db):
    with open_db() as conn:
        order = get_order(conn, "ZX-9001")
        customer = get_customer(conn, "U-42")
    veg, dry = order.items
    assert (veg.perishable, veg.qty, veg.unit_price) == (True, 3, D("33.33"))
    assert (dry.perishable, dry.qty, dry.unit_price) == (False, 1, D("450.01"))
    assert order.delivered_at == datetime(2026, 3, 5, 18, 30, tzinfo=IST)
    assert customer.tier_valid_until.date().isoformat() == "2026-04-01"


def test_policy_on_unfamiliar_data(alternate_db):
    with open_db() as conn:
        order = get_order(conn, "ZX-9001")
        customer = get_customer(conn, "U-42")
        order_refunds = refunds_for_order(conn, "ZX-9001")
        customer_refunds = refunds_for_customer(conn, "U-42")

    # Coupon 55 over 99.99 and 450.01 (total 550): 9.999 and 45.001 -> 10.00 and 45.00.
    assert allocate_coupon(order) == {"veg-77": D("10.00"), "dry-12": D("45.00")}

    # 17.5 h after delivery; 2 of 3 units: (99.99 - 10.00) x 2/3 = 59.993 -> 59.99. Gold valid to 1 Apr.
    result = assess_claim(order, customer, [Claim("veg-77", 2)], AS_OF, order_refunds, customer_refunds)
    assert (result.eligible, result.quote.amount, result.method) == (True, D("59.99"), "instant_wallet")
    assert result.escalation.recent_refund_count == 1

    # Whole order after an earlier refund: no fee, and capped at 514.50 paid - 20 refunded = 494.50.
    whole = compute_refund(order, None, AS_OF, order_refunds)
    assert (whole.whole_order, whole.items_amount, whole.amount, whole.capped) == (
        False, D("495.00"), D("494.50"), True)


def test_cancelled_order_on_unfamiliar_data(alternate_db):
    with open_db() as conn:
        order = get_order(conn, "ZX-9002")
    assert check_eligibility(order, None, AS_OF)[0].reason == "cancelled"


def test_invalid_configured_database_does_not_fall_back(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DB", str(tmp_path / "missing.db"))
    with pytest.raises(FileNotFoundError):
        open_db()
    assert not (tmp_path / "missing.db").exists()  # not created as a side effect


def test_database_is_opened_read_only(alternate_db):
    with open_db() as conn, pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM refunds")
