"""Real MCP integration: every call here goes through stdio subprocess servers.

Nothing in this file mocks the protocol. Tools are discovered and called through
core.mcp_client.McpClientManager against the bundled data, against an alternate
evaluator-style database and document folders, and against purpose-built
misbehaving servers (tests/fake_servers.py) for retry and recovery.
"""

import asyncio
import hashlib
import json
import os
import subprocess
import sys

import pytest
import pytest_asyncio

from alt_data import AS_OF as ALT_AS_OF, DOCS_A, DOCS_B, build_alternate_db, build_docs
from core.mcp_client import McpClientManager, ServerStartError
from golden_support import CLAIMS
from services.db import DEFAULT_DB, DEFAULT_DOCS, PROJECT_ROOT

AS_OF = "2026-12-01T10:00:00+05:30"
NINE_TOOLS = {
    "helpdesk_kb": {"kb_search", "kb_get_article"},
    "crm_db": {"customer_get", "orders_list", "order_get", "refunds_list"},
    "refund_policy": {"check_refund_eligibility", "compute_refund_amount", "escalation_check"},
}
BUNDLED_DB_SHA = hashlib.sha256(DEFAULT_DB.read_bytes()).hexdigest()
DOCS_A_IDS = ("KB-901", "KB-902", "KB-A07")
FAKES = {"flaky": "tests.fake_flaky", "healthy": "tests.fake_healthy"}


def pid_alive(pid: int) -> bool:
    """Liveness without os.kill: on Windows os.kill(pid, 0) would terminate the process."""
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


async def assert_all_dead(pids: dict[str, list[int]], timeout: float = 10.0) -> None:
    flat = [pid for ids in pids.values() for pid in ids]
    assert flat, "no process ids were recorded"
    deadline = asyncio.get_running_loop().time() + timeout
    while any(pid_alive(p) for p in flat) and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.1)
    assert not [p for p in flat if pid_alive(p)], f"processes still running: {pids}"


def claim_args(claims):
    return None if claims is None else [{"sku": c.sku, "qty": c.qty} for c in claims]


async def ok(mgr, tool, _as_of=AS_OF, **args):
    outcome = await mgr.call_tool(tool, args, inject={"as_of": _as_of})
    assert outcome.ok and outcome.status == "ok", (tool, args, outcome.status, outcome.error, outcome.data)
    return outcome.data


# --- fixtures --------------------------------------------------------------------------

@pytest_asyncio.fixture(scope="module")
async def bundled():
    async with McpClientManager() as manager:
        yield manager


@pytest_asyncio.fixture(scope="module")
async def alt(tmp_path_factory):
    root = tmp_path_factory.mktemp("alt")
    db = build_alternate_db(root / "evaluator.sqlite")
    docs = build_docs(root / "docs_a", DOCS_A)
    async with McpClientManager(db, docs) as manager:
        yield manager


def fake_manager(tmp_path, **kwargs):
    return McpClientManager(tmp_path / "unused.db", tmp_path, modules=FAKES, **kwargs)


# --- discovery -------------------------------------------------------------------------

async def test_exactly_the_nine_required_tools_are_discovered(bundled):
    by_server = {}
    for name, info in bundled.tools.items():
        by_server.setdefault(info.server, set()).add(name)
    assert by_server == NINE_TOOLS
    assert len(bundled.tools) == 9
    assert all(bundled.tool_server(t) == s for s, names in NINE_TOOLS.items() for t in names)


async def test_tool_schemas_are_typed_and_described(bundled):
    for info in bundled.tools.values():
        assert len(info.description) > 40, info.name
        assert info.input_schema["type"] == "object"
    refund = bundled.tools["compute_refund_amount"].input_schema
    assert set(refund["required"]) == {"order_id", "as_of"}
    assert "items" in refund["properties"]


async def test_llm_specs_hide_as_of_and_are_flat(bundled):
    specs = bundled.llm_tool_specs()
    assert len(specs) == 9
    text = json.dumps(specs)
    assert "$ref" not in text and "$defs" not in text
    for spec in specs:  # the argument is hidden from the model, whatever the prose says
        params = spec["function"]["parameters"]
        assert "as_of" not in params["properties"] and "as_of" not in params.get("required", [])
    policy = next(s for s in specs if s["function"]["name"] == "check_refund_eligibility")["function"]
    assert policy["parameters"]["required"] == ["order_id"]
    assert set(policy["parameters"]["properties"]["items"]["anyOf"][0]["items"]["properties"]) == {"sku", "qty"}
    unhidden = {s["function"]["name"]: s["function"]["parameters"]["properties"] for s in bundled.llm_tool_specs(hide=())}
    assert "as_of" in unhidden["compute_refund_amount"]


async def test_servers_started_with_current_interpreter_and_log_to_stderr(bundled):
    for name in NINE_TOOLS:
        assert f"[{name}] ready pid=" in bundled.stderr_tail(name)
    assert all(pid_alive(p) for p in bundled.server_pids().values())


# --- all nine tools, bundled data -------------------------------------------------------

async def test_kb_search_and_get_article(bundled):
    found = await ok(bundled, "kb_search", query="paneer packet was leaking", top_k=3)
    assert found["results"][0]["article_id"] in {"KB-007", "KB-006", "KB-027"}
    assert all({"article_id", "title", "score", "snippet"} <= set(r) for r in found["results"])
    article = await ok(bundled, "kb_get_article", article_id=found["results"][0]["article_id"])
    assert article["text"].startswith("# ") and article["truncated"] is False


async def test_customer_get_by_id_and_name(bundled):
    by_id = (await ok(bundled, "customer_get", customer_id="C002", name="rohan  deshmukh"))["customer"]
    assert (by_id["tier"], by_id["name_matches"]) == ("gold", True)
    by_name = (await ok(bundled, "customer_get", name="Anjali Rao", as_of=AS_OF))["customer"]
    assert (by_name["customer_id"], by_name["gold_active"]) == ("C008", False)  # expired the day before
    boundary = (await ok(bundled, "customer_get", customer_id="C009", as_of=AS_OF))["customer"]
    assert boundary["gold_active"] is True  # valid until exactly as_of


async def test_orders_list_order_get_refunds_list(bundled):
    orders = await ok(bundled, "orders_list", customer_id="C012")
    assert orders["total_orders"] == 4 and not orders["truncated"]
    assert {o["order_id"] for o in orders["orders"]} == {"O1212", "O1213", "O1214", "O1215"}
    order = (await ok(bundled, "order_get", order_id="O1201"))["order"]
    assert (order["customer_id"], order["paid_total_inr"], order["refundable_remaining_inr"]) == ("C001", "340.00", "340.00")
    assert [i["sku"] for i in order["items"]] == ["MILK-1L", "PANEER-200", "RICE-1KG"]
    customer_refunds = await ok(bundled, "refunds_list", customer_id="C012")
    assert (customer_refunds["total_count"], customer_refunds["total_amount_inr"]) == (3, "420.00")
    assert [r["refund_id"] for r in customer_refunds["refunds"]] == ["R0903", "R0902", "R0901"]  # newest first
    on_order = await ok(bundled, "refunds_list", order_id="O1213")
    assert on_order["total_count"] == 1 and on_order["refunds"][0]["amount_inr"] == "120.00"


async def test_limits_report_truncation_without_hiding_totals(bundled):
    refunds = await ok(bundled, "refunds_list", customer_id="C012", limit=1)
    assert (refunds["returned"], refunds["total_count"], refunds["truncated"]) == (1, 3, True)
    assert refunds["total_amount_inr"] == "420.00"
    orders = await ok(bundled, "orders_list", customer_id="C012", limit=2)
    assert (orders["returned"], orders["total_orders"], orders["truncated"]) == (2, 4, True)


EXPECTED = {json.loads(l)["case_id"]: json.loads(l) for l in (PROJECT_ROOT / "data" / "expected.jsonl").read_text(encoding="utf-8").splitlines()}
CASES = {json.loads(l)["case_id"]: json.loads(l) for l in (PROJECT_ROOT / "data" / "cases.jsonl").read_text(encoding="utf-8").splitlines()}


@pytest.mark.parametrize("case_id", sorted(CLAIMS))
async def test_golden_refund_cases_through_the_three_policy_tools(bundled, case_id):
    """The MCP tools reproduce every hand-derived golden refund answer."""
    import re

    expected = EXPECTED[case_id]
    final = expected["final_answer"]
    order_id = re.search(r"\bO\d{4}\b", CASES[case_id]["input"]["text"]).group()
    args = {"order_id": order_id, "items": claim_args(CLAIMS[case_id])}

    eligibility = await ok(bundled, "check_refund_eligibility", **args)
    amount = await ok(bundled, "compute_refund_amount", **args)
    escalation = await ok(bundled, "escalation_check", **args)

    assert eligibility["any_eligible"] is final["refund_eligible"]
    assert amount["eligible"] is final["refund_eligible"]
    assert float(amount["refund_amount_inr"]) == (final["refund_amount_inr"] or 0.0)
    assert escalation["escalate"] is bool(expected["escalate"])
    assert escalation["refund_method"] == expected["refund_method"]
    assert order_id in " ".join(amount["evidence"])


async def test_whole_order_and_repeat_refund_evidence(bundled):
    whole = await ok(bundled, "compute_refund_amount", order_id="O1206")
    assert (whole["whole_order"], whole["delivery_fee_refund_inr"], whole["refund_amount_inr"]) == (True, "35.00", "233.00")
    # lines come back in SKU order: biscuits, bread, eggs
    assert {ln["sku"]: ln["coupon_share_inr"] for ln in whole["lines"]} == {
        "EGGS-12": "21.00", "BREAD-BRN": "22.50", "BISCUIT-100": "22.50"}
    repeat = await ok(bundled, "escalation_check", order_id="O1215", items=[{"sku": "MUSHROOM-200", "qty": 1}])
    assert repeat["reasons"] == ["repeat_refunds"] and repeat["recent_refund_count"] == 3
    assert {r["refund_id"] for r in repeat["recent_refunds"]} == {"R0901", "R0902", "R0903"}
    assert {"refunds:R0901", "refunds:R0902", "refunds:R0903"} <= set(repeat["evidence"])
    assert repeat["history_window"]["start"] == "2026-11-01T10:00:00+05:30"


async def test_exact_boundaries_and_limits_through_tools(bundled):
    at_48h = await ok(bundled, "check_refund_eligibility", order_id="O1202", items=[{"sku": "TOMATO-1KG", "qty": 2}])
    assert at_48h["items"][0]["eligible"] and at_48h["items"][0]["elapsed_hours"] == "48.00"
    past_48h = await ok(bundled, "check_refund_eligibility", order_id="O1203", items=[{"sku": "CURD-400"}])
    assert past_48h["items"][0]["reason"] == "window_expired"
    exactly_5000 = await ok(bundled, "escalation_check", order_id="O1210")
    assert (exactly_5000["escalate"], exactly_5000["claim_value_inr"]) == (False, "5000.00")
    above = await ok(bundled, "escalation_check", order_id="O1211", items=[{"sku": "HAMPER-SAFFRON", "qty": 1}])
    assert above["escalate"] and above["refund_method"] == "escalated_review"  # Gold is valid but does not win


async def test_as_of_is_required_and_never_replaced_by_the_clock(bundled):
    absent = await bundled.call_tool("compute_refund_amount", {"order_id": "O1201"})  # no injection
    assert not absent.ok and absent.status == "invalid_arguments" and len(absent.attempts) == 1  # required by the schema
    blank = await bundled.call_tool("compute_refund_amount", {"order_id": "O1201", "as_of": "  "})
    assert blank.ok and blank.status == "invalid_input" and blank.data["code"] == "missing_as_of"
    bad = await bundled.call_tool("compute_refund_amount", {"order_id": "O1201", "as_of": "next tuesday"})
    assert bad.data["code"] == "invalid_as_of"
    later = await bundled.call_tool("check_refund_eligibility", {"order_id": "O1201", "as_of": "2026-12-20T10:00:00+05:30"})
    assert later.data["items"][0]["reason"] == "window_expired"  # different as_of, different answer


# --- result statuses and errors -----------------------------------------------------------

@pytest.mark.parametrize("tool, args, status", [
    ("customer_get", {"customer_id": "C999"}, "not_found"),
    ("customer_get", {"name": "Nobody Atall"}, "not_found"),
    ("customer_get", {}, "invalid_input"),
    ("orders_list", {"customer_id": "C999"}, "not_found"),
    ("order_get", {"order_id": "O0"}, "not_found"),
    ("order_get", {"order_id": "   "}, "invalid_input"),
    ("order_get", {"order_id": "x" * 100}, "invalid_input"),
    ("refunds_list", {}, "invalid_input"),
    ("refunds_list", {"customer_id": "C001", "order_id": "O1201"}, "invalid_input"),
    ("refunds_list", {"order_id": "O0"}, "not_found"),
    ("kb_search", {"query": ""}, "invalid_input"),
    ("kb_search", {"query": "the of and"}, "invalid_input"),
    ("kb_search", {"query": "weather forecast pune"}, "not_found"),
    ("kb_search", {"query": "refund", "top_k": 0}, "invalid_input"),
    ("kb_get_article", {"article_id": "KB-999"}, "not_found"),
    ("check_refund_eligibility", {"order_id": "O0"}, "not_found"),
    ("check_refund_eligibility", {"order_id": "O1201", "items": []}, "invalid_input"),
    ("check_refund_eligibility", {"order_id": "O1201", "items": [{"sku": "NOPE", "qty": 1}]}, "invalid_input"),
    ("check_refund_eligibility", {"order_id": "O1201", "items": [{"sku": "MILK-1L", "qty": 5}]}, "invalid_input"),
    ("check_refund_eligibility", {"order_id": "O1201", "items": [{"sku": "MILK-1L", "qty": 1}, {"sku": "MILK-1L", "qty": 1}]}, "invalid_input"),
    ("compute_refund_amount", {"order_id": "O1221", "items": [{"sku": "MILK-1L"}]}, "needs_quantity"),
])
async def test_expected_failures_are_successful_responses_with_a_status(bundled, tool, args, status):
    outcome = await bundled.call_tool(tool, args, inject={"as_of": AS_OF})
    assert outcome.ok and outcome.status == status, (outcome.status, outcome.data, outcome.error)
    assert len(outcome.attempts) == 1  # a normal result is never retried


async def test_schema_violations_are_reported_to_the_model_and_not_retried(bundled):
    for tool, args in [("order_get", {"order_id": 5}), ("order_get", {}),
                       ("check_refund_eligibility", {"order_id": "O1201", "items": [{"sku": "A", "qty": "2"}]})]:
        outcome = await bundled.call_tool(tool, args, inject={"as_of": AS_OF})
        assert not outcome.ok and outcome.status == "invalid_arguments" and len(outcome.attempts) == 1


async def test_unknown_tool_is_reported_without_a_call(bundled):
    outcome = await bundled.call_tool("delete_everything", {})
    assert (outcome.ok, outcome.status, outcome.attempts) == (False, "unknown_tool", [])


async def test_article_ids_cannot_reach_the_filesystem(bundled):
    for hostile in ["../../data/saathi_mart.db", "..\\..\\data\\saathi_mart.db", "/etc/passwd", "C:\\Windows\\win.ini",
                    "KB-001.md", "KB-001/../KB-002", "KB-001\x00.md", "..", "docs/KB-001"]:
        outcome = await bundled.call_tool("kb_get_article", {"article_id": hostile})
        assert outcome.ok and outcome.status in {"invalid_input", "not_found"}, (hostile, outcome.data)
        assert "text" not in outcome.data


async def test_stdout_is_reserved_for_the_protocol():
    """A server prints nothing on stdout by itself; diagnostics go to stderr."""
    proc = subprocess.Popen([sys.executable, "-m", "mcp_servers.helpdesk_kb"], cwd=PROJECT_ROOT, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**os.environ, "DOCS_DIR": str(DEFAULT_DOCS)})
    out, err = proc.communicate(input=b"", timeout=30)
    assert out == b""
    assert b"ready pid=" in err


# --- alternate data: the portability acceptance test ------------------------------------------

async def test_alternate_database_is_what_the_tools_read(alt):
    customer = (await ok(alt, "customer_get", ALT_AS_OF, name="Leela Varma"))["customer"]
    assert (customer["customer_id"], customer["tier"], customer["gold_active"]) == ("U-42", "gold", True)
    orders = await ok(alt, "orders_list", ALT_AS_OF, customer_id="U-42")
    assert {o["order_id"] for o in orders["orders"]} == {"ZX-9001", "ZX-9002"}
    order = (await ok(alt, "order_get", ALT_AS_OF, order_id="ZX-9001"))["order"]
    assert (order["paid_total_inr"], order["refunded_total_inr"], order["refundable_remaining_inr"]) == ("514.50", "20.00", "494.50")
    veg = order["items"][0]
    assert (veg["sku"], veg["perishable"], veg["qty"], veg["unit_price_inr"]) == ("veg-77", True, 3, "33.33")
    assert order["items"][1]["perishable"] is False  # TEXT '0' stored in the database
    refunds = await ok(alt, "refunds_list", ALT_AS_OF, customer_id="U-42")
    assert (refunds["total_count"], refunds["refunds"][0]["refund_id"]) == (1, "RF-1")


async def test_ambiguous_customer_name_lists_candidates(alt):
    outcome = await alt.call_tool("customer_get", {"name": "sunil rao"})
    assert outcome.ok and outcome.status == "ambiguous" and outcome.data["count"] == 2
    assert {c["customer_id"] for c in outcome.data["candidates"]} == {"U-77", "U-78"}


async def test_alternate_eligibility_uses_its_timestamps_and_products(alt):
    result = await alt.call_tool("check_refund_eligibility",
                                 {"order_id": "ZX-9001", "items": [{"sku": "veg-77", "qty": 2}], "as_of": ALT_AS_OF})
    line = result.data["items"][0]
    assert (line["eligible"], line["elapsed_hours"], line["window_hours"], line["name"]) == (True, "17.50", 48, "Methi Bunch Large")
    late = await alt.call_tool("check_refund_eligibility",
                               {"order_id": "ZX-9001", "items": [{"sku": "veg-77", "qty": 2}], "as_of": "2026-03-07T19:00:00+05:30"})
    assert late.data["items"][0]["reason"] == "window_expired"  # 48.5 h


async def test_alternate_amounts_use_its_prices_coupons_and_earlier_refunds(alt):
    part = await alt.call_tool("compute_refund_amount",
                               {"order_id": "ZX-9001", "items": [{"sku": "veg-77", "qty": 2}], "as_of": ALT_AS_OF})
    assert (part.data["refund_amount_inr"], part.data["gold_active"], part.data["delivery_fee_refund_inr"]) == ("59.99", True, "0.00")
    assert part.data["lines"][0]["coupon_share_inr"] == "6.67"  # 10.00 x 2/3
    whole = await alt.call_tool("compute_refund_amount", {"order_id": "ZX-9001", "as_of": ALT_AS_OF})
    assert (whole.data["whole_order"], whole.data["refund_amount_inr"], whole.data["capped_to_refundable"]) == (False, "494.50", True)
    assert "refunds:RF-1" in whole.data["evidence"]


async def test_alternate_escalation_uses_its_claim_amounts_and_refund_history(alt):
    big = await alt.call_tool("escalation_check",
                              {"order_id": "ZX-9100", "items": [{"sku": "gift-box", "qty": 1}], "as_of": ALT_AS_OF})
    assert (big.data["escalate"], big.data["reasons"], big.data["claim_value_inr"]) == (True, ["claim_value_above_limit"], "5200.00")
    repeat = await alt.call_tool("escalation_check", {"order_id": "ZX-9200", "as_of": ALT_AS_OF})
    assert repeat.data["reasons"] == ["repeat_refunds"] and repeat.data["recent_refund_count"] == 3
    assert {r["refund_id"] for r in repeat.data["recent_refunds"]} == {"RF-21", "RF-22", "RF-23"}  # RF-20 is a minute outside
    calm = await alt.call_tool("escalation_check",
                               {"order_id": "ZX-9001", "items": [{"sku": "veg-77", "qty": 2}], "as_of": ALT_AS_OF})
    assert (calm.data["escalate"], calm.data["refund_method"], calm.data["recent_refund_count"]) == (False, "instant_wallet", 1)


async def test_alternate_inconsistent_data_is_a_data_error_not_a_crash(alt):
    delivered_without_time = await alt.call_tool("check_refund_eligibility", {"order_id": "ZX-9400", "as_of": ALT_AS_OF})
    coupon_too_big = await alt.call_tool("compute_refund_amount", {"order_id": "ZX-9401", "as_of": ALT_AS_OF})
    for outcome in (delivered_without_time, coupon_too_big):
        assert outcome.ok and outcome.status == "data_error" and outcome.data["code"] == "inconsistent_data"
    assert (await alt.call_tool("order_get", {"order_id": "ZX-9001"})).ok  # server still healthy


async def test_alternate_documents_are_searched_and_bundled_ones_are_absent(alt):
    greens = await ok(alt, "kb_search", query="spoiled methi greens")
    assert {r["article_id"] for r in greens["results"]} <= {"KB-901", "KB-A07"} and greens["results"]
    assert (await ok(alt, "kb_search", query="quasar voucher"))["results"][0]["article_id"] == "KB-902"
    assert "48 hours" in (await ok(alt, "kb_get_article", article_id="KB-901"))["text"]
    hinglish = await ok(alt, "kb_get_article", article_id="KB-A07")
    assert hinglish["title"] == "Methi kharab ho gayi"  # no heading, no metadata: title from the first line


async def test_bundled_only_identifiers_are_not_returned(alt):
    for tool, args in [("customer_get", {"customer_id": "C001"}), ("order_get", {"order_id": "O1201"}),
                       ("orders_list", {"customer_id": "C012"}), ("kb_get_article", {"article_id": "KB-007"}),
                       ("check_refund_eligibility", {"order_id": "O1201"})]:
        outcome = await alt.call_tool(tool, args, inject={"as_of": ALT_AS_OF})
        assert outcome.ok and outcome.status == "not_found", (tool, outcome.data)


async def test_alternate_search_never_surfaces_bundled_articles(alt):
    for query in ("paneer leaking", "gold membership wallet refund", "refund window perishable items 48 hours"):
        outcome = await alt.call_tool("kb_search", {"query": query, "top_k": 10})
        assert outcome.ok
        found = {r["article_id"] for r in (outcome.data.get("results") or [])}
        assert found <= set(DOCS_A_IDS), (query, found)
        assert "Saathi Gold" not in json.dumps(outcome.data)


async def test_restart_with_another_document_folder_rebuilds_the_index(tmp_path):
    db = build_alternate_db(tmp_path / "evaluator.sqlite")
    docs_a = build_docs(tmp_path / "a", DOCS_A)
    docs_b = build_docs(tmp_path / "b", DOCS_B)
    async with McpClientManager(db, docs_a) as first:
        assert (await ok(first, "kb_search", query="quasar"))["results"][0]["article_id"] == "KB-902"
        assert (await first.call_tool("kb_search", {"query": "nebula"})).status == "not_found"
        old_pids = first.all_pids()
    await assert_all_dead(old_pids)
    async with McpClientManager(db, docs_b) as second:
        assert (await ok(second, "kb_search", query="nebula returns"))["results"][0]["article_id"] == "KB-777"
        assert (await second.call_tool("kb_search", {"query": "quasar"})).status == "not_found"
        assert (await second.call_tool("kb_get_article", {"article_id": "KB-901"})).status == "not_found"
        assert (await ok(second, "kb_get_article", article_id="KB-778"))["title"] == "Parcel lockers"
    assert sorted(p.name for p in docs_a.iterdir()) == sorted(DOCS_A)  # nothing was written into the folders


async def test_documents_added_before_startup_are_picked_up_without_any_index_file(tmp_path):
    docs = build_docs(tmp_path / "docs", {"KB-001.md": "Alpha rules for zephyr parcels.\n"})
    db = build_alternate_db(tmp_path / "evaluator.sqlite")
    (docs / "KB-002.md").write_text("Beta rules for zephyr crates and boxes.\n", encoding="utf-8")
    async with McpClientManager(db, docs) as manager:
        found = await ok(manager, "kb_search", query="zephyr crates")
        assert found["results"][0]["article_id"] == "KB-002"
    assert sorted(p.name for p in docs.iterdir()) == ["KB-001.md", "KB-002.md"]


# --- invalid configured paths never fall back -----------------------------------------------------

async def test_missing_database_stops_startup_with_a_clear_error(tmp_path):
    missing = tmp_path / "nope.db"
    with pytest.raises(ServerStartError) as error:
        async with McpClientManager(missing, DEFAULT_DOCS):
            pass
    assert error.value.server == "crm_db" and "DATA_DB does not exist" in str(error.value)
    assert not missing.exists()  # a read-only server never creates one


@pytest.mark.parametrize("kind", ["missing", "empty", "no_articles", "is_file"])
async def test_unusable_document_folder_stops_startup_with_a_clear_error(tmp_path, kind):
    target = tmp_path / "docs"
    if kind in {"empty", "no_articles"}:
        target.mkdir()
    if kind == "no_articles":
        (target / "notes.txt").write_text("x")
    if kind == "is_file":
        target.write_text("x")
    db = build_alternate_db(tmp_path / "evaluator.sqlite")
    with pytest.raises(ServerStartError) as error:
        async with McpClientManager(db, target):
            pass
    assert error.value.server == "helpdesk_kb"
    assert "DOCS_DIR" in str(error.value) or "KB-*.md" in str(error.value)


async def test_environment_paths_are_honoured_and_invalid_ones_do_not_fall_back(tmp_path, monkeypatch):
    db = build_alternate_db(tmp_path / "evaluator.sqlite")
    docs = build_docs(tmp_path / "docs", DOCS_A)
    monkeypatch.setenv("DATA_DB", str(db))
    monkeypatch.setenv("DOCS_DIR", str(docs))
    async with McpClientManager() as manager:  # no arguments: configuration comes from the environment
        assert (await ok(manager, "customer_get", customer_id="U-42"))["customer"]["name"] == "Leela Varma"
        assert (await ok(manager, "kb_get_article", article_id="KB-902"))["title"] == "Quasar voucher scheme"
    monkeypatch.setenv("DATA_DB", str(tmp_path / "typo.db"))
    with pytest.raises(ServerStartError):
        async with McpClientManager():
            pass
    monkeypatch.setenv("DATA_DB", str(db))
    monkeypatch.setenv("DOCS_DIR", str(tmp_path / "typo_docs"))
    with pytest.raises(ServerStartError):
        async with McpClientManager():
            pass


# --- failure handling ------------------------------------------------------------------------------

async def test_infrastructure_failure_is_retried_once_then_succeeds(tmp_path):
    async with fake_manager(tmp_path) as manager:
        outcome = await manager.call_tool("fail_n", {"key": "a", "times": 1})
        assert outcome.ok and outcome.data["calls"] == 2
        assert [a.status for a in outcome.attempts] == ["tool_error", "ok"] and outcome.retried


async def test_retries_are_bounded_to_one(tmp_path):
    async with fake_manager(tmp_path) as manager:
        outcome = await manager.call_tool("fail_n", {"key": "b", "times": 50})
        assert not outcome.ok and outcome.status == "tool_error"
        assert [a.status for a in outcome.attempts] == ["tool_error", "tool_error"]
        assert (tmp_path / "b.count").read_text() == "2"  # the server saw exactly two calls
        unexpected = await manager.call_tool("explode", {})
        assert unexpected.status == "tool_error" and len(unexpected.attempts) == 2 and "[infrastructure]" in unexpected.error
    async with fake_manager(tmp_path, max_attempts=1) as manager:
        single = await manager.call_tool("fail_n", {"key": "c", "times": 50})
        assert len(single.attempts) == 1


async def test_normal_results_and_bad_arguments_are_not_retried(tmp_path):
    async with fake_manager(tmp_path) as manager:
        missing = await manager.call_tool("missing", {})
        assert missing.ok and missing.status == "not_found" and len(missing.attempts) == 1
        bad = await manager.call_tool("echo", {"text": 5})
        assert bad.status == "invalid_arguments" and len(bad.attempts) == 1
        fine = await manager.call_tool("echo", {"text": "hi"}, inject={"as_of": AS_OF})
        assert fine.data["text"] == "hi" and "as_of" not in fine.arguments  # injected only where declared


async def test_timeout_is_retried_after_a_restart_and_bounded(tmp_path):
    async with fake_manager(tmp_path, call_timeout=1.0) as manager:
        before = manager.server_pids()["flaky"]
        recovered = await manager.call_tool("hang_once", {"key": "h", "seconds": 20})
        assert recovered.ok and [a.status for a in recovered.attempts] == ["timeout", "ok"]
        assert manager.server_pids()["flaky"] != before  # the stuck process was replaced
        stuck = await manager.call_tool("always_hang", {"seconds": 20})
        assert not stuck.ok and [a.status for a in stuck.attempts] == ["timeout", "timeout"]
        assert stuck.latency_ms < 30_000
        assert (await manager.call_tool("echo", {"text": "alive"})).data["text"] == "alive"
        assert (await manager.call_tool("ping", {})).ok  # the other server was never affected


async def test_dead_server_is_restarted_and_healthy_server_is_untouched(tmp_path):
    async with fake_manager(tmp_path) as manager:
        healthy_before = (await manager.call_tool("ping", {})).data["pid"]
        outcome = await manager.call_tool("die_once", {"key": "d"})
        assert outcome.ok and outcome.data["survived"] is True
        assert [a.status for a in outcome.attempts] == ["transport_error", "ok"]
        pids = manager.all_pids()
        assert len(pids["flaky"]) == 2 and pids["flaky"][0] != pids["flaky"][1]
        assert (await manager.call_tool("ping", {})).data["pid"] == healthy_before
        assert len(pids["healthy"]) == 1
    await assert_all_dead(pids)


async def test_failed_restart_marks_only_that_server_unavailable(tmp_path):
    async with fake_manager(tmp_path) as manager:
        outcome = await manager.call_tool("die_and_break", {})
        assert not outcome.ok and outcome.status == "server_unavailable" and "simulated start failure" in outcome.error
        assert len(outcome.attempts) <= 3  # bounded: no restart loop
        again = await manager.call_tool("echo", {"text": "x"})
        assert again.status == "server_unavailable"
        assert (await manager.call_tool("ping", {})).ok
        pids = manager.all_pids()
    await assert_all_dead(pids)


# --- environment and cleanup -------------------------------------------------------------------------

async def test_llm_credentials_are_not_forwarded_to_servers(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-not-a-real-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-also-not-real")
    monkeypatch.setenv("SOME_SERVICE_TOKEN", "t")
    async with fake_manager(tmp_path) as manager:
        report = (await manager.call_tool("env_report", {})).data
    assert report["has_llm_key"] is False and report["has_any_secret"] is False
    assert os.path.isabs(report["data_db"]) and os.path.isabs(report["docs_dir"])
    assert report["has_path"] is True
    assert "sk-not-a-real-key" not in json.dumps(report)


async def test_every_server_process_is_gone_after_exit_normal_or_failed(tmp_path):
    async with McpClientManager() as manager:
        pids = manager.all_pids()
        assert all(len(v) == 1 and pid_alive(v[0]) for v in pids.values())
    await assert_all_dead(pids)
    with pytest.raises(RuntimeError, match="boom"):
        async with fake_manager(tmp_path) as manager:
            pids = manager.all_pids()
            raise RuntimeError("boom")
    await assert_all_dead(pids)
    await manager.close()  # closing twice is harmless
    assert (await manager.call_tool("echo", {"text": "x"})).status == "unknown_tool"


async def test_failed_startup_leaves_no_processes_behind(tmp_path):
    manager = McpClientManager(tmp_path / "nope.db", DEFAULT_DOCS)
    with pytest.raises(ServerStartError):
        await manager.start()
    await assert_all_dead(manager.all_pids())  # helpdesk_kb had started before crm_db failed


async def test_bundled_database_was_never_modified():
    assert hashlib.sha256(DEFAULT_DB.read_bytes()).hexdigest() == BUNDLED_DB_SHA
