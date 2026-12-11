"""Integrity, volume and reproducibility checks for the generated data."""

import json
import re
import sqlite3
from datetime import datetime
from decimal import Decimal as D
from pathlib import Path

import pytest

import generate_data
from services.db import DEFAULT_DB, DEFAULT_DOCS, PROJECT_ROOT, open_db
from services.policy import parse_timestamp, parse_valid_until

DATA = PROJECT_ROOT / "data"
TABLES = ("customers", "orders", "order_items", "refunds")

REQUIRED_COLUMNS = {
    "customers": ["customer_id", "name", "tier", "tier_valid_until"],
    "orders": ["order_id", "customer_id", "delivered_at", "status", "coupon_inr", "delivery_fee_inr"],
    "order_items": ["order_id", "sku", "name", "perishable", "qty", "unit_price_inr"],
    "refunds": ["refund_id", "order_id", "amount_inr", "created_at"],
}
HINGLISH_MARKERS = re.compile(r"\b(hai|hain|nahi|aap|karein|kar|ke|ka|ki|mein|me|saaman|turant|wapas)\b", re.I)


@pytest.fixture(scope="module")
def conn():
    with open_db(DEFAULT_DB) as connection:
        yield connection


def rows(conn, sql, params=()):
    return conn.execute(sql, params).fetchall()


# --- schema and volume ---------------------------------------------------------

def test_schema_matches_assignment(conn):
    assert sorted(r["name"] for r in rows(conn, "SELECT name FROM sqlite_master WHERE type='table'")) == sorted(TABLES)
    for table, columns in REQUIRED_COLUMNS.items():
        assert [r["name"] for r in rows(conn, f"PRAGMA table_info({table})")] == columns


def test_volume_meets_assignment_minimum(conn):
    counts = {t: rows(conn, f"SELECT COUNT(*) AS n FROM {t}")[0]["n"] for t in TABLES}
    assert sum(counts.values()) >= 500
    # The assignment requires 500+ rows in total; the per-table floors keep every table substantial.
    assert counts["customers"] >= 100 and counts["orders"] >= 200
    assert counts["order_items"] >= 600 and counts["refunds"] >= 100


def test_sqlite_integrity(conn):
    assert rows(conn, "PRAGMA integrity_check")[0][0] == "ok"
    assert rows(conn, "PRAGMA foreign_key_check") == []


# --- value integrity -------------------------------------------------------------

def test_customers_are_valid(conn):
    for r in rows(conn, "SELECT * FROM customers"):
        assert r["tier"] in ("gold", "silver", "standard")
        if r["tier_valid_until"]:
            parse_valid_until(r["tier_valid_until"])
        else:
            assert r["tier"] == "standard"
    names = [r["name"] for r in rows(conn, "SELECT name FROM customers")]
    assert len(names) == len(set(names))


def test_tier_mix_covers_active_and_expired_gold(conn):
    tiers = {r["tier"] for r in rows(conn, "SELECT tier FROM customers")}
    assert tiers == {"gold", "silver", "standard"}
    golds = [parse_valid_until(r["tier_valid_until"]) for r in rows(conn, "SELECT * FROM customers WHERE tier='gold'")]
    cutoff = parse_timestamp("2026-12-01T10:00:00+05:30")
    assert any(g >= cutoff for g in golds) and any(g < cutoff for g in golds)


def test_orders_are_consistent(conn):
    statuses = set()
    for o in rows(conn, "SELECT * FROM orders"):
        statuses.add(o["status"])
        assert (o["delivered_at"] is not None) == (o["status"] == "delivered")
        if o["delivered_at"]:
            parse_timestamp(o["delivered_at"])
        assert o["coupon_inr"] >= 0 and o["delivery_fee_inr"] >= 0
        items = rows(conn, "SELECT * FROM order_items WHERE order_id = ?", (o["order_id"],))
        assert items, f"{o['order_id']} has no items"
        assert D(str(o["coupon_inr"])) <= sum(D(str(i["qty"] * i["unit_price_inr"])) for i in items)
    assert {"delivered", "cancelled"} <= statuses and len(statuses) >= 3
    assert any(o["delivery_fee_inr"] == 0 for o in rows(conn, "SELECT * FROM orders"))
    assert any(o["coupon_inr"] > 0 for o in rows(conn, "SELECT * FROM orders"))


def test_items_are_valid(conn):
    for i in rows(conn, "SELECT * FROM order_items"):
        assert i["perishable"] in (0, 1) and i["qty"] > 0 and i["unit_price_inr"] > 0
    assert {r["perishable"] for r in rows(conn, "SELECT perishable FROM order_items")} == {0, 1}
    # One SKU always means the same product.
    assert rows(conn, "SELECT sku FROM order_items GROUP BY sku HAVING COUNT(DISTINCT name) > 1 "
                      "OR COUNT(DISTINCT perishable) > 1") == []


def test_refund_history_is_possible(conn):
    """Refunds only on delivered orders, after delivery, never more than was paid."""
    for order in rows(conn, "SELECT DISTINCT order_id FROM refunds"):
        o = rows(conn, "SELECT * FROM orders WHERE order_id = ?", (order["order_id"],))[0]
        assert o["status"] == "delivered"
        items = rows(conn, "SELECT qty * unit_price_inr AS t FROM order_items WHERE order_id = ?", (o["order_id"],))
        paid = D(str(sum(i["t"] for i in items))) - D(str(o["coupon_inr"])) + D(str(o["delivery_fee_inr"]))
        refunded = D(str(rows(conn, "SELECT SUM(amount_inr) AS s FROM refunds WHERE order_id = ?",
                              (o["order_id"],))[0]["s"]))
        assert 0 < refunded <= paid
        for r in rows(conn, "SELECT * FROM refunds WHERE order_id = ?", (o["order_id"],)):
            assert r["amount_inr"] > 0
            assert parse_timestamp(r["created_at"]) >= parse_timestamp(o["delivered_at"])


def test_customers_have_varied_refund_histories(conn):
    per_customer = {r["c"]: r["n"] for r in rows(
        conn, "SELECT o.customer_id AS c, COUNT(*) AS n FROM refunds r JOIN orders o USING (order_id) GROUP BY 1")}
    assert max(per_customer.values()) >= 4 and min(per_customer.values()) == 1
    assert len(per_customer) >= 20


def test_history_is_chronological(conn):
    """Nothing happens after the golden as_of, and refunds fall inside the longest window."""
    as_of = parse_timestamp(generate_data.golden.AS_OF)
    for o in rows(conn, "SELECT delivered_at FROM orders WHERE delivered_at IS NOT NULL"):
        assert parse_timestamp(o["delivered_at"]) <= as_of
    for r in rows(conn, "SELECT r.created_at, o.delivered_at FROM refunds r JOIN orders o USING (order_id)"):
        created, delivered = parse_timestamp(r["created_at"]), parse_timestamp(r["delivered_at"])
        assert delivered <= created < as_of
        assert (created - delivered).total_seconds() <= 7 * 24 * 3600


def test_no_hidden_free_delivery_threshold(conn):
    """Fees appear with and without large baskets, so the data implies no unstated rule."""
    fees = rows(conn, "SELECT o.delivery_fee_inr AS fee, SUM(i.qty * i.unit_price_inr) AS subtotal "
                      "FROM orders o JOIN order_items i USING (order_id) GROUP BY o.order_id")
    assert any(f["fee"] > 0 and f["subtotal"] >= 499 for f in fees)
    assert any(f["fee"] == 0 and f["subtotal"] < 499 for f in fees)


# --- knowledge base ---------------------------------------------------------------

def articles():
    return sorted(DEFAULT_DOCS.glob("KB-*.md"))


def test_article_count_and_naming():
    files = articles()
    assert len(files) >= 30
    assert [f.name for f in files] == [f"KB-{n:03d}.md" for n in range(1, len(files) + 1)]


def test_articles_are_well_formed_and_distinct():
    titles = []
    for f in articles():
        text = f.read_text(encoding="utf-8")
        assert text.startswith("# ") and len(text.split()) >= 40, f.name
        assert not text.startswith("---"), f"{f.name} uses front matter"
        titles.append(text.splitlines()[0])
    assert len(titles) == len(set(titles))


def test_hinglish_articles_exist():
    hinglish = [f for f in articles() if len(HINGLISH_MARKERS.findall(f.read_text(encoding="utf-8"))) >= 8]
    assert 8 <= len(hinglish) < len(articles())


def test_policy_numbers_are_consistent_across_articles():
    text = {f.name: f.read_text(encoding="utf-8") for f in articles()}
    assert "48 hours" in text["KB-002.md"] and "7 days" in text["KB-003.md"]
    assert "48 ghante" in text["KB-027.md"] and "7 din" in text["KB-028.md"]
    for name, body in text.items():
        for amount in re.findall(r"₹\s?(\d[\d,]*\d|\d)", body):
            assert amount in {"5,000", "50", "25"}, f"{name}: unexpected amount ₹{amount}"
        # No refund windows other than 48 hours / 7 days (and the 30-day repeat check) may appear.
        for days in re.findall(r"(\d+)\s*(?:days|din)\b", body):
            assert days in {"7", "30"}, f"{name}: unexpected {days}-day period"
        for hours in re.findall(r"(\d+)\s*(?:hours|ghante)\b", body):
            assert hours in {"48"}, f"{name}: unexpected {hours}-hour period"


# --- golden cases -----------------------------------------------------------------

def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_golden_files_are_complete():
    cases, expected = load_jsonl(DATA / "cases.jsonl"), load_jsonl(DATA / "expected.jsonl")
    assert len(cases) == len(expected) == 20
    assert [c["case_id"] for c in cases] == [e["case_id"] for e in expected]
    assert len({c["case_id"] for c in cases}) == 20
    for c in cases:
        assert set(c) == {"case_id", "input"} and set(c["input"]) == {"text", "as_of"}
        datetime.fromisoformat(c["input"]["as_of"])
    statuses = {e["status"] for e in expected}
    assert statuses == {"answered", "abstained", "needs_clarification"}
    for e in expected:
        assert e["derivation"] and e["expected_agents"] is not None


def test_expected_answers_are_internally_consistent():
    for e in load_jsonl(DATA / "expected.jsonl"):
        final = e["final_answer"]
        if "priority" not in final:
            continue
        assert (final["priority"] == "P1") == bool(e["escalate"])
        assert (final["refund_amount_inr"] is not None) == final["refund_eligible"]
        if final["refund_eligible"] and final["priority"] != "P1":
            assert final["priority"] == "P2"
        assert (e["refund_method"] is not None) == final["refund_eligible"]


def test_golden_cases_cover_required_scenarios():
    expected = load_jsonl(DATA / "expected.jsonl")
    categories = {e["final_answer"]["category"] for e in expected}
    assert {"late_delivery", "damaged_item", "missing_item", "wrong_item", "refund_status", "other"} <= categories
    assert {e["refund_method"] for e in expected} >= {"instant_wallet", "standard", "escalated_review", None}
    assert sum(e["status"] == "abstained" for e in expected) >= 1
    assert sum(e["status"] == "needs_clarification" for e in expected) >= 2


def test_golden_cases_reference_real_records(conn):
    cases = load_jsonl(DATA / "cases.jsonl")
    expected = {e["case_id"]: e for e in load_jsonl(DATA / "expected.jsonl")}
    missing_on_purpose = {"G15"}   # order does not exist
    identity_mismatch = {"G18"}    # order exists, sender is not its owner
    for c in cases:
        text = c["input"]["text"]
        for order_id in re.findall(r"\bO\d{4}\b", text):
            row = rows(conn, "SELECT c.name FROM orders o JOIN customers c USING (customer_id) WHERE order_id = ?",
                       (order_id,))
            if c["case_id"] in missing_on_purpose:
                assert row == []
            elif c["case_id"] in identity_mismatch:
                assert row and row[0]["name"] not in text
                sender = text.rsplit("- ", 1)[1].strip()
                assert rows(conn, "SELECT 1 FROM customers WHERE name = ?", (sender,)) == []
            else:
                assert row, f"{c['case_id']}: {order_id} not in database"
                assert row[0]["name"] in text, f"{c['case_id']}: owner name not in message"
        for customer_id in re.findall(r"\bC\d{3}\b", text):
            assert rows(conn, "SELECT 1 FROM customers WHERE customer_id = ?", (customer_id,))
        for ref in expected[c["case_id"]]["required_citations"]:
            kind, ident = ref.split(":")
            table, column = {"orders": ("orders", "order_id"), "refunds": ("refunds", "refund_id")}[kind]
            assert rows(conn, f"SELECT 1 FROM {table} WHERE {column} = ?", (ident,))
        for kb in expected[c["case_id"]]["acceptable_kb_ids"]:
            assert (DEFAULT_DOCS / f"{kb}.md").is_file()


# --- reproducibility ----------------------------------------------------------------

def dump(path: Path):
    connection = sqlite3.connect(path)
    try:
        return {t: connection.execute(f"SELECT * FROM {t} ORDER BY 1, 2").fetchall() for t in TABLES}
    finally:
        connection.close()


def test_same_seed_gives_identical_data_and_matches_committed_database(tmp_path):
    first, second = tmp_path / "a.db", tmp_path / "b.db"
    generate_data.build_database(first, generate_data.DEFAULT_SEED)
    generate_data.build_database(second, generate_data.DEFAULT_SEED)
    assert dump(first) == dump(second) == dump(DEFAULT_DB)


def test_different_seed_changes_background_data(tmp_path):
    other = tmp_path / "other.db"
    generate_data.build_database(other, 7)
    assert dump(other) != dump(DEFAULT_DB)
    # Scenario fixtures do not depend on the seed.
    scenario_orders = [o for o in dump(DEFAULT_DB)["orders"] if o[0] in {f"O12{n:02d}" for n in range(1, 23)}]
    assert scenario_orders and all(o in dump(other)["orders"] for o in scenario_orders)
