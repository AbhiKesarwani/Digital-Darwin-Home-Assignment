"""Point-in-time refund history: a refund created at or after as_of did not exist when the customer wrote.

Regression tests for a defect found in manual acceptance testing: refund_policy (and the crm_db order and
refund reads) loaded an order's refunds with no time filter, so a refund recorded AFTER the request lowered
the refundable balance, cancelled the whole-order delivery fee and was cited as evidence.

The fixtures use IDs, SKUs, prices and dates that appear nowhere in the bundled dataset or in the golden
cases. Boundary rule under test (same half-open rule the 30-day escalation window already used): a refund
counts only if created strictly before as_of, compared as instants (a timestamp without an offset is IST).

Fixture arithmetic (every order below has the same items; delivered 24 h before as_of, so both perishable
lines are inside their 48 h window):
  a-1 perishable 2 x 100 = 200, b-2 perishable 1 x 50; items 250.00; coupon 25.00; delivery fee 30.00
  paid = 250 - 25 + 30 = 255.00. Coupon shares by price: a-1 20.00, b-2 5.00.
  whole order, nothing refunded earlier: 225.00 + 30.00 fee = 255.00
  one a-1 unit: (200 - 20) / 2 = 90.00
  an earlier refund of 40: not "whole" any more, no fee, 225.00 capped at 255 - 40 = 215.00
  an earlier refund of 60: 225.00 capped at 255 - 60 = 195.00
"""

import sqlite3
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest
import pytest_asyncio

from core.mcp_client import McpClientManager
from llm_script import Script, call, final, findings, plan, reply, run_case
from services.db import DEFAULT_DOCS, open_db, refunds_for_customer, refunds_for_order

AS_OF = "2026-05-10T12:00:00+05:30"
SCHEMA = """
CREATE TABLE customers (customer_id, name, tier, tier_valid_until);
CREATE TABLE orders (order_id, customer_id, delivered_at, status, coupon_inr, delivery_fee_inr);
CREATE TABLE order_items (order_id, sku, name, perishable, qty, unit_price_inr);
CREATE TABLE refunds (refund_id, order_id, amount_inr, created_at);
"""
DELIVERED = "2026-05-09T12:00:00+05:30"

# (order_id, [(refund_id, amount, created_at), ...])
ORDERS = {
    "PX-501": [("FUT-1", 200, "2026-05-10T18:00:00+05:30")],                       # future only, large
    "PX-502": [("OLD-1", 40, "2026-05-09T20:00:00+05:30")],                        # before as_of
    "PX-503": [("OLD-2", 40, "2026-05-09T20:00:00+05:30"), ("FUT-2", 100, "2026-05-11T09:00:00+05:30")],  # mixed
    "PX-504": [("EDGE-1", 60, "2026-05-10T12:00:00+05:30")],                       # exactly as_of
    "PX-505": [("EDGE-2", 60, "2026-05-10T06:30:00+00:00")],                       # exactly as_of, UTC offset
    "PX-506": [("EDGE-3", 60, "2026-05-10T06:29:59+00:00")],                       # 1 s before as_of, UTC offset
    "PX-507": [("TRAP-1", 60, "2026-05-10T10:00:00-05:00")],                       # 20:30 IST: future, yet "10:00" < "12:00" as text
    "PX-508": [("NAIVE-1", 60, "2026-05-10 13:00:00")],                            # no offset = IST, future
    "PX-509": [("NAIVE-2", 60, "2026-05-10 11:00:00")],                            # no offset = IST, before
    "PX-510": [],                                                                  # no refunds at all
}
FUTURE_IDS = {"FUT-1", "FUT-2", "EDGE-1", "EDGE-2", "TRAP-1", "NAIVE-1"}
PAST_IDS = {"OLD-1", "OLD-2", "EDGE-3", "NAIVE-2"}


def build_db(path: Path) -> Path:
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.execute("INSERT INTO customers VALUES ('Q-7', 'Ishaan Rao', 'standard', NULL)")
    for order_id, refunds in ORDERS.items():
        conn.execute("INSERT INTO orders VALUES (?, 'Q-7', ?, 'delivered', 25, 30)", (order_id, DELIVERED))
        conn.execute("INSERT INTO order_items VALUES (?, 'a-1', 'Tomato Box', 1, 2, 100)", (order_id,))
        conn.execute("INSERT INTO order_items VALUES (?, 'b-2', 'Coriander', 1, 1, 50)", (order_id,))
        for refund_id, value, created in refunds:
            conn.execute("INSERT INTO refunds VALUES (?, ?, ?, ?)", (refund_id, order_id, value, created))
    conn.commit()
    conn.close()
    return path


@pytest.fixture(scope="module")
def db(tmp_path_factory) -> Path:
    return build_db(tmp_path_factory.mktemp("pit") / "evaluator.sqlite")


@pytest_asyncio.fixture(scope="module")
async def mcp(db):
    async with McpClientManager(db, DEFAULT_DOCS) as manager:
        yield manager


async def policy(mcp, tool, order_id, items=None, as_of=AS_OF):
    args = {"order_id": order_id, **({"items": items} if items else {})}
    outcome = await mcp.call_tool(tool, args, inject={"as_of": as_of})
    assert outcome.ok, outcome
    return outcome.data


def refund_ids(evidence):
    return {e.split(":", 1)[1] for e in evidence if e.startswith("refunds:")}


# --- 1-3: a future refund changes nothing ----------------------------------------------------------

async def test_future_refund_does_not_reduce_a_whole_order_refund(mcp):
    data = await policy(mcp, "compute_refund_amount", "PX-501")
    assert data["refund_amount_inr"] == "255.00" and data["whole_order"] is True
    assert data["already_refunded_inr"] == "0.00" and data["capped_to_refundable"] is False
    assert "refunds:FUT-1" not in data["evidence"] and data["evidence"] == ["orders:PX-501"]


async def test_future_refund_does_not_suppress_the_delivery_fee(mcp):
    data = await policy(mcp, "compute_refund_amount", "PX-501")
    assert data["delivery_fee_refund_inr"] == "30.00"


async def test_future_refund_does_not_reduce_a_partial_item_refund(mcp):
    data = await policy(mcp, "compute_refund_amount", "PX-501", [{"sku": "a-1", "qty": 1}])
    assert data["refund_amount_inr"] == "90.00" and data["delivery_fee_refund_inr"] == "0.00"
    assert data["capped_to_refundable"] is False  # unfixed: capped to 255 - 200 = 55.00


# --- 4-5: earlier refunds still count -------------------------------------------------------------

async def test_a_refund_before_as_of_still_reduces_the_balance(mcp):
    data = await policy(mcp, "compute_refund_amount", "PX-502")
    assert data["already_refunded_inr"] == "40.00" and data["whole_order"] is False
    assert data["delivery_fee_refund_inr"] == "0.00" and data["refund_amount_inr"] == "215.00"
    assert data["capped_to_refundable"] is True and "refunds:OLD-1" in data["evidence"]


async def test_mixed_history_counts_only_the_earlier_refund(mcp):
    data = await policy(mcp, "compute_refund_amount", "PX-503")
    assert data["already_refunded_inr"] == "40.00" and data["refund_amount_inr"] == "215.00"
    assert refund_ids(data["evidence"]) == {"OLD-2"}


# --- 6-7: boundary and offsets ------------------------------------------------------------------

@pytest.mark.parametrize("order_id, counted", [
    ("PX-504", False),  # created exactly at as_of: not before it
    ("PX-505", False),  # the same instant written with a +00:00 offset
    ("PX-506", True),   # one second earlier, +00:00 offset
    ("PX-507", False),  # smaller as text, but 20:30 IST
    ("PX-508", False),  # naive timestamp, IST, later
    ("PX-509", True),   # naive timestamp, IST, earlier
])
async def test_boundary_and_offsets_compare_instants(mcp, order_id, counted):
    data = await policy(mcp, "compute_refund_amount", order_id)
    assert (data["already_refunded_inr"] == "60.00") is counted
    assert data["refund_amount_inr"] == ("195.00" if counted else "255.00")
    assert data["whole_order"] is (not counted)


async def test_as_of_given_with_another_offset_is_the_same_instant(mcp):
    same_instant = "2026-05-10T06:30:00+00:00"  # == AS_OF
    for order_id, amount in (("PX-504", "255.00"), ("PX-506", "195.00")):
        assert (await policy(mcp, "compute_refund_amount", order_id, as_of=same_instant))["refund_amount_inr"] == amount


# --- 8: evidence and citations seen by agents -------------------------------------------------------

async def test_order_get_and_refunds_list_hide_future_refunds(mcp):
    order = (await mcp.call_tool("order_get", {"order_id": "PX-503"}, inject={"as_of": AS_OF})).data
    assert [r["refund_id"] for r in order["order"]["refunds"]] == ["OLD-2"]
    assert order["order"]["refunded_total_inr"] == "40.00" and order["order"]["refundable_remaining_inr"] == "215.00"
    assert refund_ids(order["evidence"]) == {"OLD-2"}
    assert "which items were refunded" in order["refund_records_note"]

    listed = (await mcp.call_tool("refunds_list", {"customer_id": "Q-7", "limit": 200}, inject={"as_of": AS_OF})).data
    ids = {r["refund_id"] for r in listed["refunds"]}
    assert ids == PAST_IDS and listed["total_count"] == len(PAST_IDS) and not (ids & FUTURE_IDS)
    assert listed["total_amount_inr"] == "200.00"  # 40 + 40 + 60 + 60

    by_order = (await mcp.call_tool("refunds_list", {"order_id": "PX-501"}, inject={"as_of": AS_OF})).data
    assert by_order["total_count"] == 0 and by_order["refunds"] == []


async def test_without_as_of_the_crm_reads_are_unchanged(mcp):
    """Direct MCP use (no case time) keeps the previous behaviour: every recorded refund."""
    order = (await mcp.call_tool("order_get", {"order_id": "PX-503"})).data
    assert {r["refund_id"] for r in order["order"]["refunds"]} == {"OLD-2", "FUT-2"}
    listed = (await mcp.call_tool("refunds_list", {"customer_id": "Q-7", "limit": 200})).data
    assert listed["total_count"] == sum(len(r) for r in ORDERS.values())


async def test_the_model_never_sees_or_sets_as_of_on_the_new_parameters(mcp):
    specs = {s["function"]["name"]: s["function"]["parameters"]["properties"] for s in mcp.llm_tool_specs()}
    assert "as_of" not in specs["order_get"] and "as_of" not in specs["refunds_list"]
    # a model-supplied as_of is overwritten by the runtime's
    outcome = await mcp.call_tool("order_get", {"order_id": "PX-503", "as_of": "2030-01-01T00:00:00+05:30"},
                                  inject={"as_of": AS_OF})
    assert [r["refund_id"] for r in outcome.data["order"]["refunds"]] == ["OLD-2"]


# --- 9: escalation window behaviour is unchanged ----------------------------------------------------

async def test_escalation_counts_only_refunds_in_the_30_days_before_as_of(mcp):
    data = await policy(mcp, "escalation_check", "PX-510")
    counted = refund_ids(data["evidence"])
    # EDGE-1/2, TRAP-1, NAIVE-1, FUT-* are at or after as_of; the others are inside [as_of - 30 d, as_of)
    assert counted == PAST_IDS and data["recent_refund_count"] == len(PAST_IDS)
    assert data["escalate"] is True and "repeat_refunds" in data["reasons"]  # a 4th refund in the window
    # a whole-order claim value is also unaffected by a future refund (PX-501): 255.00, below the 5000 limit
    assert (await policy(mcp, "escalation_check", "PX-501"))["claim_value_inr"] == "255.00"


@pytest.mark.parametrize("created, counted", [
    ("2026-04-10T12:00:00+05:30", True),   # exactly 30 days before as_of: inclusive start
    ("2026-04-10T11:59:59+05:30", False),  # one second outside the window
])
async def test_the_30_day_window_edges_are_unchanged(tmp_path, created, counted):
    path = build_db(tmp_path / "w.sqlite")
    conn = sqlite3.connect(path)
    conn.execute("INSERT INTO refunds VALUES ('W-1', 'PX-510', 10, ?)", (created,))
    conn.commit()
    conn.close()
    async with McpClientManager(path, DEFAULT_DOCS) as manager:
        data = (await manager.call_tool("escalation_check", {"order_id": "PX-510"}, inject={"as_of": AS_OF})).data
    assert ("W-1" in refund_ids(data["evidence"])) is counted


# --- data layer ---------------------------------------------------------------------------------

def test_db_layer_filters_by_instant_and_none_means_all(db):
    cutoff = datetime(2026, 5, 10, 12, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    with open_db(db) as conn:
        assert [r.refund_id for r in refunds_for_order(conn, "PX-503")] == ["OLD-2", "FUT-2"]
        assert [r.refund_id for r in refunds_for_order(conn, "PX-503", cutoff)] == ["OLD-2"]
        assert {r.refund_id for r in refunds_for_customer(conn, "Q-7", cutoff)} == PAST_IDS
        assert len(refunds_for_customer(conn, "Q-7", cutoff.replace(tzinfo=None))) == len(PAST_IDS)  # naive = IST
        assert refunds_for_order(conn, "PX-510", cutoff) == []


# --- 10: the actual finalizer, through real MCP tools -----------------------------------------------

async def test_final_answer_amount_and_citations_ignore_a_future_refund(mcp):
    text = "Hi, I am Ishaan Rao (Q-7). The whole order PX-501 arrived spoiled. Please refund it. - Ishaan Rao"
    whole = {"order_id": "PX-501"}
    script = Script([
        plan(("triage_agent", "classify and find the article", {}),
             ("account_agent", "verify order PX-501 for Ishaan Rao", {"order_id": "PX-501"}),
             ("policy_agent", "decide the refund", {"order_id": "PX-501"})),
        reply(call("kb_search", {"query": "spoiled perishable refund"})),
        findings(category="damaged_item", request_type="refund_claim", language="english",
                 supporting_article_ids=["KB-007"]),
        reply(call("order_get", whole), call("customer_get", {"name": "Ishaan Rao"})),
        findings(identity="verified", order_id="PX-501", claimed_name="Ishaan Rao", claim_items=[]),
        reply(call("check_refund_eligibility", whole), call("compute_refund_amount", whole),
              call("escalation_check", whole)),
        findings(decision="eligible", order_id="PX-501"),
        final("answered", "damaged_item", "refund_claim", "Your whole order is eligible for a refund of 255.00 INR.", ["KB-007"]),
    ])
    result, trace, _budget, _state = await run_case(mcp, script, text, as_of=AS_OF)
    answer = result["final_answer"]
    assert result["status"] == "answered" and answer["refund_eligible"] is True
    assert answer["refund_amount_inr"] == 255.0
    assert "refunds:FUT-1" not in result["citations"] and "orders:PX-501" in result["citations"]
    assert not any("FUT-1" in str(e) for e in trace.events if e["event"] == "tool_result")
    assert "255.00" in answer["reply_draft"]


async def test_a_refund_made_before_the_request_still_changes_the_final_amount(mcp):
    text = "Hi, Ishaan Rao (Q-7). Order PX-502: please refund the whole order, everything was spoiled. - Ishaan Rao"
    whole = {"order_id": "PX-502"}
    script = Script([
        plan(("triage_agent", "classify", {}), ("account_agent", "verify", {"order_id": "PX-502"}),
             ("policy_agent", "decide", {"order_id": "PX-502"})),
        reply(call("kb_search", {"query": "spoiled perishable refund"})),
        findings(category="damaged_item", request_type="refund_claim", language="english",
                 supporting_article_ids=["KB-007"]),
        reply(call("order_get", whole), call("customer_get", {"name": "Ishaan Rao"})),
        findings(identity="verified", order_id="PX-502", claimed_name="Ishaan Rao", claim_items=[]),
        reply(call("check_refund_eligibility", whole), call("compute_refund_amount", whole),
              call("escalation_check", whole)),
        findings(decision="eligible", order_id="PX-502"),
        final("answered", "damaged_item", "refund_claim", "You can get 215.00 INR back.", ["KB-007"]),
    ])
    result, _t, _b, _s = await run_case(mcp, script, text, as_of=AS_OF)
    assert result["final_answer"]["refund_amount_inr"] == 215.0 and "refunds:OLD-1" in result["citations"]


# --- plan validation: missing_info must stay a list of notes (found in the same manual run) ---------------

@pytest.mark.parametrize("given, expected", [
    ("order ID", ["order ID"]),                       # a bare string used to become ['o', 'r', 'd', ...]
    (["order ID", " ", "quantity"], ["order ID", "quantity"]),
    (None, []), ("", []), (7, []), ({"a": 1}, []),
    (["a", "b", "c", "d", "e", "f"], ["a", "b", "c", "d", "e"]),
])
def test_plan_missing_info_is_always_a_list_of_notes(given, expected):
    from agents.graph import validate_plan
    plan_, problem = validate_plan({"language": "english", "missing_info": given,
                                    "delegations": [{"to": "triage_agent", "goal": "classify"}]})
    assert problem == "" and plan_["missing_info"] == expected
