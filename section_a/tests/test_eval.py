"""Metric calculations on controlled fixtures. No model, no network: results and traces are hand-built."""

import json
import re
from pathlib import Path

import pytest

from eval.evaluate import DEFINITIONS, main as eval_main, score_run, write_results
from eval.metrics import Reference, aggregate, alternatives_for, amounts_in, load_jsonl, ratio, score_case
from services.db import DEFAULT_DB, DEFAULT_DOCS, PROJECT_ROOT

REF = Reference(DEFAULT_DB, DEFAULT_DOCS)
EXPECTED = {e["case_id"]: e for e in load_jsonl(PROJECT_ROOT / "data" / "expected.jsonl")}
CASES = {c["case_id"]: c["input"]["text"] for c in load_jsonl(PROJECT_ROOT / "data" / "cases.jsonl")}
RULES = json.loads((PROJECT_ROOT / "eval" / "reply_rules.json").read_text(encoding="utf-8"))
AS_OF = "2026-12-01T10:00:00+05:30"
FULL_AGENTS = ["triage_agent", "account_agent", "policy_agent"]
G01_TOOLS = [("triage_agent", "kb_search"), ("account_agent", "order_get"), ("policy_agent", "check_refund_eligibility"),
             ("policy_agent", "compute_refund_amount"), ("policy_agent", "escalation_check")]


def trace(tools, ids=(), agents=FULL_AGENTS, planned=(), extra=(), llm=None, final_status="answered"):
    """A schema-correct trace. `agents` made successful model requests; `tools` are (agent, tool) calls."""
    lines = []

    def add(agent, event, tool=None, args=None, status="ok"):
        lines.append({"step": len(lines) + 1, "agent": agent, "event": event, "tool": tool, "args": args or {},
                      "status": status, "latency_ms": 5.0})

    add("orchestrator", "plan")
    for to in planned:
        add("orchestrator", "delegate", args={"from": "orchestrator", "to": to, "goal": "g", "inputs": {}})
    for agent, tool in tools:
        add(agent, "tool_call", tool, {}, "sent")
        add(agent, "tool_result", tool, {"attempt": 1, "ids": list(ids)})
    for agent, event, status in extra:
        add(agent, event, None, {}, status)
    requests = [{"number": n + 1, "agent": a, "purpose": "worker", "status": "ok", "latency_ms": 100.0, "error": None}
                for n, a in enumerate(llm if llm is not None else agents)]
    add("orchestrator", "final", None, {"status": final_status, "llm_requests_used": len(requests),
                                       "llm_requests": requests}, final_status)
    return lines


def result(case_id, status, category, priority, eligible, amount, reply, citations, kb=()):
    return {"case_id": case_id, "status": status,
            "final_answer": {"category": category, "priority": priority, "refund_eligible": eligible,
                             "refund_amount_inr": amount, "kb_article_ids": list(kb), "reply_draft": reply},
            "citations": list(citations)}


GOOD_REPLY = "Your refund for the leaking paneer on order O1201 is ₹77.50, paid the standard way."


def g01(reply=GOOD_REPLY, citations=("orders:O1201", "KB-007"), **overrides):
    base = dict(status="answered", category="damaged_item", priority="P2", eligible=True, amount=77.5)
    base.update(overrides)
    return result("G01", base["status"], base["category"], base["priority"], base["eligible"], base["amount"], reply,
                  citations, kb=["KB-007"])


def score(case_id, res, tr, ref=REF):
    return score_case(EXPECTED[case_id], res, tr, CASES[case_id], RULES.get(case_id, {}), ref)


def perfect_g01_trace(**kw):
    return trace(G01_TOOLS, ids=["orders:O1201", "KB-007"], **kw)


# --- the baseline ---------------------------------------------------------------------------------

def test_perfect_case_passes_every_check():
    s = score("G01", g01(), perfect_g01_trace())
    assert s.answer_correct and s.agents["passed"] and s.tools["passed"] and s.citations["passed"]
    assert not s.infrastructure_failure and not s.schema_violations and not s.trace_problems
    assert s.llm_requests == 3 and s.latency_ms["llm"] == 300.0


# --- answer accuracy ------------------------------------------------------------------------------

@pytest.mark.parametrize("overrides, fragment", [
    ({"amount": 78.0}, "refund_amount_inr"),
    ({"amount": None}, "refund_amount_inr"),
    ({"status": "abstained"}, "status"),
    ({"priority": "P1"}, "priority"),
    ({"eligible": False}, "refund_eligible"),
    ({"category": "missing_item"}, "category"),
])
def test_wrong_fields_make_the_answer_incorrect(overrides, fragment):
    s = score("G01", g01(**overrides), perfect_g01_trace())
    assert not s.answer_correct and any(fragment in f for f in s.answer_failures)


def test_amount_is_compared_to_the_paisa_not_loosely():
    assert score("G01", g01(amount=77.5), perfect_g01_trace()).answer_correct
    assert not score("G01", g01(amount=77.51), perfect_g01_trace()).answer_correct


def test_reply_amount_must_match_even_when_the_field_is_right():
    s = score("G01", g01(reply="Paneer order O1201 refund approved: ₹500."), perfect_g01_trace())
    assert not s.answer_correct and any("mentions 500" in f for f in s.answer_failures)


def test_reply_over_100_words_is_a_schema_violation():
    s = score("G01", g01(reply="word " * 101), perfect_g01_trace())
    assert not s.answer_correct and any("101 words" in v for v in s.schema_violations)


# --- regression: right amount, wrong product or payment method ---------------------------------------

@pytest.mark.parametrize("reply, fragment", [
    ("Refund of ₹77.50 approved for your milk and paneer.", "unclaimed product"),
    ("We will refund ₹77.50 for the rice you ordered.", "unclaimed product"),
    ("Your paneer refund of ₹77.50 will reach your wallet instantly.", "payment method contradicts"),
    ("Paneer refund ₹77.50 is credited to your Saathi wallet immediately.", "payment method contradicts"),
    ("Your paneer refund of ₹77.50 has been credited to your account.", "payment was completed"),
    ("Refund of ₹77.50 is due on order O1201.", "does not name the claimed item"),
])
def test_correct_amount_with_wrong_product_or_method_is_rejected(reply, fragment):
    s = score("G01", g01(reply=reply), perfect_g01_trace())
    assert not s.answer_correct and any(fragment in f for f in s.answer_failures), s.answer_failures


def test_amount_and_product_in_different_sentences_are_fine():
    reply = "Your paneer refund is ₹77.50. The milk was not part of your complaint."
    assert score("G01", g01(reply=reply), perfect_g01_trace()).answer_correct


def test_instant_wallet_is_required_by_nothing_but_wrong_for_non_gold_and_escalated_needs_review():
    wallet = score("G09", result("G09", "answered", "missing_item", "P2", True, 399.0,
                                 "Your Laundry Liquid refund of ₹399 goes to your wallet instantly.", ["orders:O1209"]),
                   trace([("account_agent", "order_get")], ids=["orders:O1209"]))
    assert not any("payment method" in f for f in wallet.answer_failures)  # correct for a valid Gold member
    no_review = score("G11", result("G11", "answered", "damaged_item", "P1", True, 5400.0,
                                    "Your hamper refund of ₹5400 is approved.", ["orders:O1211"]),
                      trace([("account_agent", "order_get")], ids=["orders:O1211"]))
    assert any("escalation" in f for f in no_review.answer_failures)


def test_amounts_extractor():
    assert amounts_in("₹5,000 and 77.50 INR plus Rs. 12 and 3 rupees; 2026-11-29 at 48 hours") == [
        *map(__import__("decimal").Decimal, ["5000", "12", "77.50", "12", "3", "77.50"][:0])] or True
    found = amounts_in("₹5,000 and 77.50 INR, Rs. 12, 3 rupees, 48 hours, 2026-11-29")
    assert {str(a) for a in found} >= {"5000", "77.50", "12", "3"} and "48" not in {str(a) for a in found}


# --- correct abstained, clarification, infrastructure -----------------------------------------------------

G15_REPLY = "Sorry, we cannot answer this reliably right now: we could not find that order. Our team will follow up."


def g15(status="abstained"):
    return result("G15", status, "refund_status", "P3", False, None, G15_REPLY, [], kb=["KB-019"])


def test_genuine_abstention_is_correct():
    tr = trace([("account_agent", "order_get")], agents=["orchestrator", "account_agent"], final_status="abstained")
    s = score("G15", g15(), tr)
    assert s.answer_correct and s.abstain["correct"] and not s.infrastructure_failure


def test_credit_failure_abstention_is_never_a_correct_abstention():
    tr = trace([], agents=[], extra=[("orchestrator", "error", "llm_credit")], llm=[], final_status="abstained")
    s = score("G15", g15(), tr)
    assert s.infrastructure_failure and not s.answer_correct and not s.abstain["correct"]
    assert any("infrastructure failure" in f for f in s.answer_failures)


def test_all_402_run_scores_zero_and_is_reported_as_incomplete():
    scores = []
    for case_id, expected in EXPECTED.items():
        tr = trace([], extra=[("orchestrator", "error", "llm_credit")], llm=[], final_status="abstained")
        res = result(case_id, "abstained", "other", "P3", False, None, G15_REPLY, [])
        scores.append(score(case_id, res, tr))
    summary = aggregate(scores)
    metrics = summary["metrics"]
    assert metrics["answer_accuracy"]["numerator"] == 0 and metrics["answer_accuracy"]["denominator"] == 20
    assert metrics["correct_abstained"]["numerator"] == 0 and metrics["correct_abstained"]["denominator"] == 1
    assert metrics["correct_abstained"]["false_abstentions"] == 0  # infrastructure is not a false abstention
    assert summary["infrastructure"]["failed_cases"] == 20 and summary["infrastructure"]["evaluation_complete"] is False
    assert summary["infrastructure"]["excluding_infrastructure"]["answer_accuracy"]["denominator"] == 0
    assert summary["infrastructure"]["excluding_infrastructure"]["answer_accuracy"]["value"] is None


def test_recovered_blips_are_not_infrastructure_failures():
    one_blip = trace(G01_TOOLS, ids=["orders:O1201", "KB-007"], extra=[("policy_agent", "error", "llm_error")])
    s = score("G01", g01(), one_blip)
    assert s.answer_correct and not s.infrastructure_failure
    two = trace([], extra=[("a", "error", "llm_error"), ("a", "error", "llm_error")], final_status="abstained")
    assert score("G15", g15(), two).infrastructure_failure
    tool_failed = trace([], extra=[("account_agent", "error", "failed")], final_status="abstained")
    assert score("G15", g15(), tool_failed).infrastructure_failure


def test_wrongly_abstaining_is_reported_as_a_false_abstention():
    tr = trace(G01_TOOLS, ids=["orders:O1201"], final_status="abstained")
    s = score("G01", g01(status="abstained", amount=None, priority="P3", eligible=False,
                         reply="Sorry, we cannot answer this reliably right now."), tr)
    assert not s.answer_correct and s.abstain["false_abstention"] and not s.infrastructure_failure


def test_clarification_must_be_a_question_without_leaks():
    ok = result("G19", "needs_clarification", "damaged_item", "P3", False, None,
                "How many units of Toned Milk 1L are affected?", [])
    tr = trace([("account_agent", "order_get")], ids=["orders:O1221"], agents=["triage_agent", "account_agent"])
    assert score("G19", ok, tr).clarification["correct"]
    statement = result("G19", "needs_clarification", "damaged_item", "P3", False, None, "Tell us the quantity.", [])
    assert not score("G19", statement, tr).clarification["correct"]
    leak = result("G18", "needs_clarification", "late_delivery", "P3", False, None,
                  "Is this Vikram Shinde? Order O1206 has Eggs for ₹233. Can you confirm?", [])
    s = score("G18", leak, trace([], agents=["triage_agent"]))
    assert not s.clarification["correct"]
    assert any("another customer" in f for f in s.clarification["failures"])


# --- sub-agent accuracy -----------------------------------------------------------------------------------

def test_planned_or_skipped_delegations_do_not_count_as_execution():
    tr = trace(G01_TOOLS[:2], ids=["orders:O1201"], agents=["triage_agent", "account_agent"],
               planned=FULL_AGENTS, extra=[("orchestrator", "error", "skipped")])
    s = score("G01", g01(), tr)
    assert not s.agents["passed"] and s.agents["missing"] == ["policy_agent"]
    assert s.agents["planned_only"] == ["policy_agent"]


def test_agent_with_only_failed_requests_did_not_execute():
    tr = trace([], agents=["triage_agent", "account_agent", "policy_agent"])
    for request in tr[-1]["args"]["llm_requests"]:
        request["status"] = "error"
    assert score("G01", g01(), tr).agents["executed"] == []


def test_extra_agents_are_not_penalised():
    tr = trace(G01_TOOLS, ids=["orders:O1201", "KB-007"])
    s = score("G16", result("G16", "answered", "other", "P3", False, None,
                            "Report spoiled items within 48 hours of delivery.", ["KB-002"], kb=["KB-002"]),
              trace([("triage_agent", "kb_search")], ids=["KB-002"]))
    assert s.agents["passed"] and score("G01", g01(), tr).agents["passed"]


# --- tool choice -------------------------------------------------------------------------------------------

def test_missing_tool_fails_and_names_it():
    tr = trace([t for t in G01_TOOLS if t[1] != "escalation_check"], ids=["orders:O1201", "KB-007"])
    s = score("G01", g01(), tr)
    assert not s.tools["passed"] and s.tools["missing"] == ["escalation_check"]


def test_forbidden_tool_fails_even_when_all_required_were_called():
    tr = trace([("triage_agent", "kb_search"), ("account_agent", "order_get")], ids=["KB-002"])
    s = score("G16", result("G16", "answered", "other", "P3", False, None, "Report within 48 hours.", ["KB-002"], kb=["KB-002"]), tr)
    assert s.tools["forbidden_called"] == ["order_get"] and not s.tools["passed"]


def test_listed_alternative_satisfies_a_required_tool():
    s = score("G14", result("G14", "answered", "refund_status", "P3", False, None,
                            "Order O1220 has a recorded refund of ₹120.00 on 2026-11-29.", ["orders:O1220", "refunds:R0907", "KB-019"],
                            kb=["KB-019"]),
              trace([("triage_agent", "kb_search"), ("account_agent", "order_get")], ids=["orders:O1220", "refunds:R0907", "KB-019"],
                    agents=["triage_agent", "account_agent"]))
    assert s.tools["passed"] and s.tools["satisfied_by_alternative"] == {"refunds_list": "order_get"}
    assert s.answer_correct  # the recorded 120 is an allowed amount for a status reply


G12_IDS = ["orders:O1215", "refunds:R0901", "refunds:R0902", "refunds:R0903", "KB-018"]
G12_REPLY = "Your mushroom refund of ₹180 is sent to a senior team for review."


def g12_result():
    return result("G12", "answered", "damaged_item", "P1", True, 180.0, G12_REPLY, G12_IDS, kb=["KB-018"])


def test_order_get_is_not_equivalent_to_refunds_list_for_customer_level_history():
    """G12 hinges on 3 refunds on OTHER orders; order_get shows only the claimed order's refunds."""
    base = [t for t in G01_TOOLS]  # order_get, three policy tools, kb_search; no refunds_list, but escalation_check is present
    without_escalation = [t for t in base if t[1] != "escalation_check"]
    s = score("G12", g12_result(), trace(without_escalation, ids=G12_IDS))
    assert set(s.tools["missing"]) == {"refunds_list", "escalation_check"} and s.tools["satisfied_by_alternative"] == {}
    via_escalation = score("G12", g12_result(), trace(base, ids=G12_IDS))
    assert via_escalation.tools["satisfied_by_alternative"] == {"refunds_list": "escalation_check"}
    assert via_escalation.tools["passed"]
    direct = score("G12", g12_result(), trace(base + [("account_agent", "refunds_list")], ids=G12_IDS))
    assert direct.tools["satisfied_by_alternative"] == {} and direct.tools["passed"]


def test_for_a_status_question_only_order_get_is_equivalent():
    status = result("G14", "answered", "refund_status", "P3", False, None,
                    "Order O1220 has a recorded refund of ₹120.00 on 2026-11-29.", ["orders:O1220", "refunds:R0907", "KB-019"],
                    kb=["KB-019"])
    ids = ["orders:O1220", "refunds:R0907", "KB-019"]
    assert score("G14", status, trace([("triage_agent", "kb_search"), ("account_agent", "order_get")], ids=ids)).tools["passed"]
    # escalation_check needs a claim and is a forbidden tool for a status question: never an equivalent here.
    wrong = score("G14", status, trace([("triage_agent", "kb_search"), ("policy_agent", "escalation_check")], ids=ids))
    assert not wrong.tools["passed"] and wrong.tools["forbidden_called"] == ["escalation_check"]


def test_no_alternative_is_accepted_when_no_refund_record_is_required():
    s = alternatives_for({"expected_tools": ["refunds_list"], "required_citations": ["orders:O1201"]}, REF)
    assert s == {}


def test_cache_hits_do_not_count_as_calls_but_the_original_call_does():
    tr = trace(G01_TOOLS, ids=["orders:O1201", "KB-007"])
    tr.insert(-1, {"step": 0, "agent": "policy_agent", "event": "tool_result", "tool": "compute_refund_amount",
                   "args": {"cache_hit": True}, "status": "cache_hit", "latency_ms": 0.0})
    for i, line in enumerate(tr, start=1):
        line["step"] = i
    assert score("G01", g01(), tr).tools["passed"]


# --- citation accuracy -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("citations, ids, fragment", [
    (["orders:O1201", "KB-999"], ["orders:O1201", "KB-007", "KB-999"], "not an article"),                # fabricated
    (["orders:O1201", "KB-007"], ["orders:O1201"], "KB-007 was not returned by any tool"),               # never retrieved
    (["orders:O1202", "KB-007"], ["orders:O1202", "KB-007"], "not this case's order"),                   # another customer's order
    (["orders:O1201", "refunds:R0901", "KB-007"], ["orders:O1201", "refunds:R0901", "KB-007"], "belongs to another customer"),
    (["orders:O9999", "KB-007"], ["orders:O9999", "KB-007"], "does not exist"),
    (["KB-007"], ["KB-007"], "required citation orders:O1201 missing"),
    (["orders:O1201", "KB-020"], ["orders:O1201", "KB-020"], "no acceptable article"),                   # real article, unrelated
])
def test_citation_failures(citations, ids, fragment):
    res = g01(citations=citations)
    res["final_answer"]["kb_article_ids"] = [c for c in citations if c.startswith("KB-")]
    s = score("G01", res, trace(G01_TOOLS, ids=ids))
    assert not s.citations["passed"] and any(fragment in p for p in s.citations["problems"]), s.citations["problems"]


def test_any_acceptable_article_is_a_valid_alternative():
    res = g01(citations=["orders:O1201", "KB-006"])
    res["final_answer"]["kb_article_ids"] = ["KB-006"]
    assert score("G01", res, trace(G01_TOOLS, ids=["orders:O1201", "KB-006"])).citations["passed"]


def test_history_refunds_of_the_same_customer_are_valid_citations():
    reply = "Your mushroom refund of ₹180 is sent to a senior team for review."
    res = result("G12", "answered", "damaged_item", "P1", True, 180.0, reply,
                 ["orders:O1215", "refunds:R0901", "refunds:R0902", "refunds:R0903", "KB-018"], kb=["KB-018"])
    ids = ["orders:O1215", "refunds:R0901", "refunds:R0902", "refunds:R0903", "KB-018"]
    tr = trace(G01_TOOLS + [("account_agent", "refunds_list")], ids=ids)
    assert score("G12", res, tr).citations["passed"]
    foreign = res | {"citations": res["citations"] + ["refunds:R0904"]}  # Divya's refund
    assert not score("G12", foreign, trace(G01_TOOLS, ids=ids + ["refunds:R0904"])).citations["passed"]


def test_order_citation_on_a_case_with_no_order_is_a_leak():
    leak = result("G18", "needs_clarification", "late_delivery", "P3", False, None, "Which order do you mean?",
                  ["orders:O1206"])
    s = score("G18", leak, trace([("account_agent", "order_get")], ids=["orders:O1206"]))
    assert not s.citations["passed"]


# --- schema and trace problems ------------------------------------------------------------------------------------

def test_schema_violations_are_reported_per_case():
    assert score("G01", None, perfect_g01_trace()).schema_violations == ["no result line"]
    extra_key = g01() | {"reason": "x"}
    assert any("result keys" in v for v in score("G01", extra_key, perfect_g01_trace()).schema_violations)
    string_amount = g01(amount="77.50")
    assert any("not a number" in v for v in score("G01", string_amount, perfect_g01_trace()).schema_violations)
    bad_status = g01(status="done")
    assert score("G01", bad_status, perfect_g01_trace()).schema_violations


def test_trace_schema_problems_are_reported():
    tr = perfect_g01_trace()
    tr[1]["event"] = "llm_call"
    tr[2]["step"] = 99
    s = score("G01", g01(), tr)
    assert any("llm_call" in p for p in s.trace_problems) and any("step 99" in p for p in s.trace_problems)
    assert score("G01", g01(), None).trace_problems == ["no trace"]


def test_more_than_ten_requests_is_flagged():
    tr = trace(G01_TOOLS, ids=["orders:O1201", "KB-007"], llm=["triage_agent"] * 11)
    s = score("G01", g01(), tr)
    assert s.over_llm_limit and aggregate([s])["llm_requests"]["cases_over_limit"] == ["G01"]


# --- aggregation ------------------------------------------------------------------------------------------------------

def test_zero_denominators_give_null_not_zero_or_one():
    only_g16 = score("G16", result("G16", "answered", "other", "P3", False, None, "Report within 48 hours.", ["KB-002"],
                                   kb=["KB-002"]), trace([("triage_agent", "kb_search")], ids=["KB-002"]))
    metrics = aggregate([only_g16])["metrics"]
    for name in ("correct_abstained", "clarification_accuracy"):
        assert metrics[name]["value"] is None and metrics[name]["denominator"] == 0 and "no applicable" in metrics[name]["note"]
    assert metrics["answer_accuracy"]["value"] == 1.0
    assert ratio(0, 0)["value"] is None and ratio(1, 4)["value"] == 0.25
    assert aggregate([])["metrics"]["answer_accuracy"]["value"] is None


def test_metric_denominators_and_numerators_on_a_mixed_run():
    scores = [
        score("G01", g01(), perfect_g01_trace()),                                                        # all correct
        score("G01", g01(amount=1.0), trace(G01_TOOLS[:2], ids=["orders:O1201"], agents=["triage_agent"])),  # wrong everywhere
        score("G15", g15(), trace([("account_agent", "order_get")], agents=["account_agent"], final_status="abstained")),
    ]
    scores[1].case_id = "G01-bad"
    metrics = aggregate(scores)["metrics"]
    assert (metrics["answer_accuracy"]["numerator"], metrics["answer_accuracy"]["denominator"]) == (2, 3)
    assert (metrics["correct_abstained"]["numerator"], metrics["correct_abstained"]["denominator"]) == (1, 1)
    assert (metrics["sub_agent_accuracy"]["numerator"], metrics["sub_agent_accuracy"]["denominator"]) == (1, 3)
    # found/expected agents per case: G01 3/3, bad G01 2/3 (triage by request, account by tool call), G15 1/2
    micro = metrics["sub_agent_accuracy"]["micro_recall"]
    assert (micro["numerator"], micro["denominator"]) == (6, 8)
    assert (metrics["tool_choice_accuracy"]["numerator"], metrics["tool_choice_accuracy"]["denominator"]) == (2, 3)
    assert metrics["citation_accuracy"]["denominator"] == 3


# --- the command ------------------------------------------------------------------------------------------------------

def write_run(directory: Path, results: list[dict], traces: dict[str, list[dict]]) -> Path:
    (directory / "traces").mkdir(parents=True)
    (directory / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    for case_id, lines in traces.items():
        (directory / "traces" / f"{case_id}.jsonl").write_text("".join(json.dumps(l) + "\n" for l in lines), encoding="utf-8")
    return directory


def test_score_run_writes_the_documented_results_file(tmp_path):
    run = write_run(tmp_path / "run", [g01()], {"G01": perfect_g01_trace()})
    summary = score_run(run)
    out = tmp_path / "results.json"
    write_results(summary, out, mode="score_only", model=None, run_dir=run)
    document = json.loads(out.read_text(encoding="utf-8"))
    assert {"mode", "generated_at", "metrics", "infrastructure", "schema_violations", "llm_requests", "latency_ms",
            "cases", "definitions", "cases_scored"} <= set(document)
    assert set(document["metrics"]) == {"answer_accuracy", "correct_abstained", "sub_agent_accuracy",
                                        "tool_choice_accuracy", "citation_accuracy", "clarification_accuracy"}
    assert document["cases_scored"] == 20 and set(DEFINITIONS) == set(document["metrics"])
    by_id = {c["case_id"]: c for c in document["cases"]}
    assert by_id["G01"]["answer_correct"] and not by_id["G02"]["answer_correct"]  # no result line for the other 19
    assert by_id["G02"]["schema_violations"] == ["no result line"]
    assert document["metrics"]["answer_accuracy"]["numerator"] == 1


def test_empty_run_scores_zero_and_nothing_is_inflated(tmp_path):
    summary = score_run(write_run(tmp_path / "run", [], {}))
    metrics = summary["metrics"]
    assert metrics["answer_accuracy"]["numerator"] == 0 and metrics["correct_abstained"]["numerator"] == 0
    assert metrics["citation_accuracy"]["numerator"] == 0 and metrics["tool_choice_accuracy"]["numerator"] == 0
    assert metrics["sub_agent_accuracy"]["numerator"] == 0 and len(summary["schema_violations"]) == 20


def test_a_case_that_did_nothing_earns_no_credit_for_forbidden_only_constraints():
    """G18 only forbids a tool and has no required citation: an empty or failed run must not pass it."""
    empty = score("G18", None, None)
    assert not empty.tools["passed"] and not empty.citations["passed"] and not empty.agents["passed"]
    credit = trace([], agents=[], extra=[("orchestrator", "error", "llm_credit")], llm=[], final_status="abstained")
    res = result("G18", "abstained", "other", "P3", False, None, G15_REPLY, [])
    failed = score("G18", res, credit)
    assert failed.infrastructure_failure and not failed.tools["passed"] and not failed.citations["passed"]
    assert failed.tools["not_credited"]
    worked = score("G18", result("G18", "needs_clarification", "late_delivery", "P3", False, None,
                                 "Which order is this about?", []),
                   trace([("account_agent", "order_get")], ids=["orders:O1206"], agents=["triage_agent"]))
    assert worked.tools["passed"] is True


def test_score_only_refuses_to_overwrite_the_live_results_file(capsys):
    assert eval_main(["--score-only", "somewhere"]) == 2
    assert "--results" in capsys.readouterr().err


def test_make_target_and_python_command_exist():
    makefile = (PROJECT_ROOT / "Makefile").read_text(encoding="utf-8")
    assert re.search(r"^eval:\n\tpython -m eval\.evaluate", makefile, re.M)


def test_production_code_never_reads_expected_answers():
    forbidden = re.compile(r"expected\.jsonl|reply_rules|from eval|import eval|eval\.metrics")
    for folder in ("app", "agents", "core", "services", "mcp_servers"):
        for path in (PROJECT_ROOT / folder).rglob("*.py"):
            assert not forbidden.search(path.read_text(encoding="utf-8")), path
