"""Deterministic scoring of one evaluation run. No model calls, no network.

Inputs: expected records (data/expected.jsonl), the application's results and traces,
the case messages, and (read-only) the database and article folder for citation checks.
The application never sees any of this: scoring happens after the run.

METRICS (cases are never dropped; every denominator is stated in the output)

answer_accuracy      correct cases / all cases. A case is correct only if ALL hold:
                     schema valid; status equals expected; every field present in the
                     expected final_answer (category, priority, refund_eligible,
                     refund_amount_inr to the paisa) equals the actual one; the reply is
                     at most 100 words; every rupee amount in the reply is the expected
                     refund (or a listed allowed amount, or the 5000 threshold); no
                     amount shares a sentence with an unclaimed product; no payment
                     method claim contradicts the expected method; no claim that a
                     payment was completed; for a refund with named items the reply names
                     a claimed item; escalation is conveyed when expected; clarification
                     and abstention replies contain no amount.
correct_abstained    cases that expect abstained and were correctly abstained (status
                     abstained, no infrastructure failure, answer checks pass) / cases
                     that expect abstained. Companions: false_abstentions (abstained where
                     an answer or clarification was expected, no infrastructure failure)
                     and abstention_precision.
sub_agent_accuracy   cases where every expected sub-agent actually EXECUTED / cases with
                     expected sub-agents. Executed = at least one successful model request
                     attributed to it in the trace, or a tool call by it. A delegation that
                     was only planned or skipped does not count. Extra agents are not penalised
                     (the expected list is the minimum). micro_recall is reported too.
tool_choice_accuracy cases where every expected tool was called (a listed alternative
                     counts) and no forbidden tool was called / cases with expected or
                     forbidden tools. "Called" = an actual tool_call event in the trace.
citation_accuracy    cases where: every cited ID was returned by a tool in this case (trace
                     provenance) and exists in the data; no orders:/refunds: ID belongs to
                     another order or customer than the case's; all required citations are
                     present; and, for an expected answered case, at least one cited article
                     is in the acceptable list / all cases.
clarification_accuracy  expected needs_clarification cases handled correctly (status,
                     category, a question, no amount, no other customer's name or unknown
                     record ID in the reply) / expected needs_clarification cases.

Infrastructure failures (model account/credit, model or tool failure after retry, MCP or
configuration startup failure) are detected from the trace. They are NEVER credited:
an infrastructure abstention is not a correct abstention and not a correct answer, and
the case stays in every denominator. They are also reported separately, with an
informational set of scores computed without them.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

SUB_AGENTS = ("triage_agent", "account_agent", "policy_agent")
EVENTS = ("plan", "delegate", "tool_call", "tool_result", "final", "error")
TRACE_FIELDS = ("step", "agent", "event", "tool", "args", "status", "latency_ms")
RESULT_KEYS = ("case_id", "status", "final_answer", "citations")
ANSWER_KEYS = ("category", "priority", "refund_eligible", "refund_amount_inr", "kb_article_ids", "reply_draft")
CATEGORIES = ("late_delivery", "damaged_item", "missing_item", "wrong_item", "refund_status", "other")
STATUSES = ("answered", "abstained", "needs_clarification")
INFRA_STATUSES = {"llm_error", "llm_credit", "failed", "tool_error", "timeout", "transport_error", "server_unavailable"}
LLM_LIMIT = 10
THRESHOLD = Decimal("5000")

# A required tool may be satisfied by an alternative only if its result carries the same evidence for the case.
# refunds_list returns refund records. The case decides which alternative is equivalent:
#   * the required refund citations are all on the case's own order (a status question): order_get lists exactly
#     those records, so it is equivalent;
#   * some required refund is on another order of the customer (repeat-refund history): order_get shows only
#     this order's refunds, so it is NOT equivalent; escalation_check lists the customer's refunds counted in
#     the 30-day window, so it is.
ORDER_LEVEL_ALTERNATIVES = {"refunds_list": ("order_get",)}
CUSTOMER_LEVEL_ALTERNATIVES = {"refunds_list": ("escalation_check",)}

_CURRENCY = re.compile(r"(?:₹|\brs\.?\s*|\binr\s*)\s*(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*(?:rupees?|rupaye|inr|rs\b)", re.I)
_DECIMAL2 = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)\.\d{2}(?!\d)")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_INSTANT = re.compile(r"\b(instant(ly)?|turant|wallet|immediately|right away)\b", re.I)
_NEGATED = re.compile(r"\b(not|no|nahi|nahin|isn't|cannot|can't|expired|without|instead|bajaye)\b", re.I)
_ESCALATED = re.compile(r"\b(review|escalat\w*|senior|check karegi|jaanch)\b", re.I)
_PAID = re.compile(r"\b(has|have|was|were|is) been (credited|refunded|paid|transferred|processed)\b|\bcredited to your\b|"
                   r"\brefund (is|was) (done|complete|completed|processed)\b|\b(paisa|paise|refund) (aa gaya|aa gaye|bhej diya|ho gaya)\b|"
                   r"\bprocess kar diya\b|\bhave processed\b", re.I)
_ID = re.compile(r"\b[A-Z]{1,3}-?\d{3,}\b")


# --- text helpers -----------------------------------------------------------------------

def amounts_in(text: str) -> list[Decimal]:
    """Rupee amounts: currency-marked numbers and any number with exactly two decimals."""
    found: list[Decimal] = []
    for match in _CURRENCY.finditer(text):
        raw = (match.group(1) or match.group(2) or "").replace(",", "")
        found.append(Decimal(raw)) if raw else None
    for match in _DECIMAL2.finditer(text):
        found.append(Decimal(match.group(0).replace(",", "")))
    return found


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


def words(text: str) -> int:
    return len(text.split())


def _has(text: str, group: list[str]) -> bool:
    low = text.lower()
    return any(re.search(rf"\b{re.escape(w.lower())}", low) for w in group)


def _num(value: Any) -> Decimal | None:
    try:
        return None if value is None or isinstance(value, bool) else Decimal(str(value))
    except InvalidOperation:
        return None


# --- trace facts --------------------------------------------------------------------------

@dataclass
class TraceFacts:
    valid: bool
    problems: list[str]
    final: dict[str, Any] | None
    llm_requests: list[dict[str, Any]]
    llm_used: int
    called_tools: list[str]
    retrieved_ids: set[str]
    executed_agents: set[str]
    planned_agents: list[str]
    infra_reasons: list[str]
    fatal_infra: bool  # an unrecoverable infrastructure signal, not a recovered blip
    llm_latency_ms: float
    tool_latency_ms: float


def read_trace(lines: list[dict[str, Any]] | None) -> TraceFacts:
    problems: list[str] = []
    if not lines:
        return TraceFacts(False, ["no trace"], None, [], 0, [], set(), set(), [], [], False, 0.0, 0.0)
    for index, line in enumerate(lines, start=1):
        if tuple(line) != TRACE_FIELDS:
            problems.append(f"line {index}: fields {tuple(line)}")
        elif line["event"] not in EVENTS:
            problems.append(f"line {index}: event {line['event']!r}")
        elif line["step"] != index:
            problems.append(f"line {index}: step {line['step']}")
    if lines[-1].get("event") != "final":
        problems.append("last event is not final")
    final = lines[-1]["args"] if lines[-1].get("event") == "final" and isinstance(lines[-1].get("args"), dict) else None
    requests = list((final or {}).get("llm_requests") or [])
    called = [l["tool"] for l in lines if l.get("event") == "tool_call" and l.get("tool")]
    retrieved: set[str] = set()
    tool_ms = 0.0
    infra: list[str] = []
    for line in lines:
        args = line.get("args") if isinstance(line.get("args"), dict) else {}
        if line.get("event") == "tool_result":
            retrieved.update(i for i in args.get("ids") or [] if isinstance(i, str))
            tool_ms += float(line.get("latency_ms") or 0)
        if line.get("status") in INFRA_STATUSES:
            infra.append(f"{line.get('event')}:{line.get('status')}" + (f" {line['tool']}" if line.get("tool") else ""))
    executed = {r["agent"] for r in requests if r.get("agent") in SUB_AGENTS and r.get("status") == "ok"}
    executed |= {l["agent"] for l in lines if l.get("event") == "tool_call" and l.get("agent") in SUB_AGENTS}
    planned = [l["args"]["to"] for l in lines if l.get("event") == "delegate" and l.get("agent") == "orchestrator"
               and isinstance(l.get("args"), dict) and l["args"].get("to") in SUB_AGENTS]
    statuses = [l.get("status") for l in lines]
    # Unrecoverable: credit failure, a failed terminal step (tool after retry, startup, internal error),
    # or two model failures. One failed attempt followed by success is a recovered blip, not a failure.
    fatal = "llm_credit" in statuses or "failed" in statuses or statuses.count("llm_error") >= 2
    return TraceFacts(not problems, problems, final, requests, int((final or {}).get("llm_requests_used", len(requests))),
                      called, retrieved, executed, planned, infra, fatal,
                      sum(float(r.get("latency_ms") or 0) for r in requests), tool_ms)


# --- reference data (read-only) ---------------------------------------------------------------

@dataclass
class Reference:
    """What exists in the data under test, for citation and leak checks."""

    db_path: Path
    docs_dir: Path
    _names: list[str] = field(default_factory=list)

    def _query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        conn = sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            return conn.execute(sql, params).fetchall()
        finally:
            conn.close()

    def order_owner(self, order_id: str) -> str | None:
        rows = self._query("SELECT customer_id FROM orders WHERE order_id = ?", (order_id,))
        return rows[0][0] if rows else None

    def refund_owner(self, refund_id: str) -> tuple[str | None, str | None]:
        rows = self._query("SELECT r.order_id, o.customer_id FROM refunds r JOIN orders o USING (order_id) "
                           "WHERE r.refund_id = ?", (refund_id,))
        return (rows[0][0], rows[0][1]) if rows else (None, None)

    def article_exists(self, article_id: str) -> bool:
        return (self.docs_dir / f"{article_id}.md").is_file()

    def customer_names(self) -> list[str]:
        if not self._names:
            self._names = [r[0] for r in self._query("SELECT name FROM customers")]
        return self._names


# --- per-case scoring ----------------------------------------------------------------------------

def check_schema(result: dict[str, Any] | None) -> list[str]:
    if result is None:
        return ["no result line"]
    out: list[str] = []
    if tuple(result) != RESULT_KEYS:
        return [f"result keys {tuple(result)}"]
    answer = result["final_answer"]
    if not isinstance(answer, dict) or tuple(answer) != ANSWER_KEYS:
        return ["final_answer keys are wrong"]
    if result["status"] not in STATUSES:
        out.append(f"status {result['status']!r}")
    if answer["category"] not in CATEGORIES:
        out.append(f"category {answer['category']!r}")
    if answer["priority"] not in ("P1", "P2", "P3"):
        out.append(f"priority {answer['priority']!r}")
    if not isinstance(answer["refund_eligible"], bool):
        out.append("refund_eligible is not a boolean")
    amount = answer["refund_amount_inr"]
    if amount is not None and (isinstance(amount, bool) or not isinstance(amount, (int, float))):
        out.append("refund_amount_inr is not a number or null")
    if not isinstance(answer["kb_article_ids"], list) or not isinstance(result["citations"], list):
        out.append("kb_article_ids or citations is not a list")
    reply = answer["reply_draft"]
    if not isinstance(reply, str) or not reply.strip():
        out.append("reply_draft is empty")
    elif words(reply) > 100:
        out.append(f"reply_draft has {words(reply)} words")
    return out


def reply_failures(expected: dict[str, Any], rules: dict[str, Any], reply: str) -> list[str]:
    """Checks on the wording of the reply against the expected decision."""
    failures: list[str] = []
    final = expected.get("final_answer", {})
    expected_amount = _num(final.get("refund_amount_inr"))
    allowed = {THRESHOLD} | {Decimal(a) for a in rules.get("allowed_amounts", [])}
    if expected_amount is not None:
        allowed.add(expected_amount)
    status = expected["status"]
    method = expected.get("refund_method")
    mentioned = amounts_in(reply)
    if status != "answered" and mentioned:
        failures.append(f"a {status} reply must not state amounts: {sorted(map(str, mentioned))}")
    for amount in mentioned:
        if amount not in allowed:
            failures.append(f"reply mentions {amount}, expected only {sorted(map(str, allowed))}")
    if _PAID.search(reply):
        failures.append("reply claims a payment was completed")
    other = rules.get("other", [])
    claimed = rules.get("claimed", [])
    for sentence in sentences(reply):
        if not amounts_in(sentence):
            continue
        for group in other:
            if _has(sentence, group):
                failures.append(f"amount shown next to an unclaimed product ({group[0]}): {sentence[:80]!r}")
        if _INSTANT.search(sentence) and not _NEGATED.search(sentence) and method != "instant_wallet":
            failures.append(f"payment method contradicts expected {method!r}: {sentence[:80]!r}")
    if expected_amount is not None and claimed and not any(_has(reply, group) for group in claimed):
        failures.append("reply does not name the claimed item")
    if method == "escalated_review" and not _ESCALATED.search(reply):
        failures.append("reply does not convey the escalation")
    return failures


def answer_failures(expected: dict[str, Any], result: dict[str, Any] | None, rules: dict[str, Any]) -> list[str]:
    schema = check_schema(result)
    if schema:
        return [f"schema: {s}" for s in schema]
    failures: list[str] = []
    if result["status"] != expected["status"]:
        failures.append(f"status {result['status']!r} != expected {expected['status']!r}")
    answer = result["final_answer"]
    for key, wanted in expected.get("final_answer", {}).items():
        actual = answer.get(key)
        if key == "refund_amount_inr":
            same = (wanted is None and actual is None) or (
                wanted is not None and actual is not None and abs(_num(actual) - _num(wanted)) < Decimal("0.005"))
        else:
            same = actual == wanted
        if not same:
            failures.append(f"{key} {actual!r} != expected {wanted!r}")
    failures += reply_failures(expected, rules, answer["reply_draft"])
    return failures


def agent_check(expected: dict[str, Any], facts: TraceFacts) -> dict[str, Any]:
    wanted = list(expected.get("expected_agents") or [])
    missing = [a for a in wanted if a not in facts.executed_agents]
    return {"applicable": bool(wanted), "expected": wanted, "executed": sorted(facts.executed_agents),
            "planned_only": [a for a in dict.fromkeys(facts.planned_agents) if a not in facts.executed_agents],
            "missing": missing, "passed": bool(wanted) and not missing,
            "found": len(wanted) - len(missing)}


def alternatives_for(expected: dict[str, Any], ref: Reference | None) -> dict[str, tuple[str, ...]]:
    """Which tools may stand in for a required one in this case (see the note above)."""
    cited = [r.split(":", 1)[1] for r in expected.get("required_citations") or [] if r.startswith("refunds:")]
    orders = {r.split(":", 1)[1] for r in expected.get("required_citations") or [] if r.startswith("orders:")}
    if not cited or ref is None:
        return {}  # no refund record is required as evidence: nothing is known to be equivalent
    on_other_orders = any(ref.refund_owner(r)[0] not in orders for r in cited)
    return CUSTOMER_LEVEL_ALTERNATIVES if on_other_orders else ORDER_LEVEL_ALTERNATIVES


def tool_check(expected: dict[str, Any], facts: TraceFacts, ref: Reference | None = None) -> dict[str, Any]:
    alternatives = alternatives_for(expected, ref)
    required = list(expected.get("expected_tools") or [])
    forbidden = list(expected.get("forbidden_tools") or [])
    called = set(facts.called_tools)
    missing, via_alternative = [], {}
    for tool in required:
        if tool in called:
            continue
        substitute = next((a for a in alternatives.get(tool, ()) if a in called), None)
        if substitute:
            via_alternative[tool] = substitute
        else:
            missing.append(tool)
    forbidden_called = [t for t in forbidden if t in called]
    return {"applicable": bool(required or forbidden), "required": required, "forbidden": forbidden,
            "called": sorted(called), "missing": missing, "forbidden_called": forbidden_called,
            "satisfied_by_alternative": via_alternative, "passed": bool(required or forbidden) and not missing and not forbidden_called}


def citation_check(expected: dict[str, Any], result: dict[str, Any] | None, facts: TraceFacts, ref: Reference) -> dict[str, Any]:
    problems: list[str] = []
    if result is None or check_schema(result):
        return {"passed": False, "problems": ["no valid result"], "cited": [], "missing_required": []}
    cited = [c for c in result["citations"] if isinstance(c, str)]
    cited += [k for k in result["final_answer"]["kb_article_ids"] if isinstance(k, str) and k not in cited]
    required = list(expected.get("required_citations") or [])
    case_orders = {r.split(":", 1)[1] for r in required if r.startswith("orders:")}
    owners = {ref.order_owner(o) for o in case_orders} - {None}
    for citation in cited:
        if citation not in facts.retrieved_ids:
            problems.append(f"{citation} was not returned by any tool in this case")
        if citation.startswith("orders:"):
            order_id = citation.split(":", 1)[1]
            if ref.order_owner(order_id) is None:
                problems.append(f"{citation} does not exist")
            elif order_id not in case_orders:
                problems.append(f"{citation} is not this case's order")
        elif citation.startswith("refunds:"):
            order_id, owner = ref.refund_owner(citation.split(":", 1)[1])
            if owner is None:
                problems.append(f"{citation} does not exist")
            elif owner not in owners:
                problems.append(f"{citation} belongs to another customer")
        elif not ref.article_exists(citation):
            problems.append(f"{citation} is not an article")
    missing = [r for r in required if r not in cited]
    problems += [f"required citation {r} missing" for r in missing]
    acceptable = set(expected.get("acceptable_kb_ids") or [])
    if expected["status"] == "answered" and acceptable and not acceptable & set(cited):
        problems.append(f"no acceptable article cited (any of {sorted(acceptable)})")
    return {"passed": not problems, "problems": problems, "cited": cited, "missing_required": missing}


def clarification_failures(expected: dict[str, Any], result: dict[str, Any] | None, message: str, ref: Reference) -> list[str]:
    if result is None or check_schema(result):
        return ["no valid result"]
    reply = result["final_answer"]["reply_draft"]
    out: list[str] = []
    if "?" not in reply:
        out.append("reply is not a question")
    if amounts_in(reply):
        out.append("reply states an amount")
    leaked_names = [n for n in ref.customer_names() if n.lower() in reply.lower() and n.lower() not in message.lower()]
    if leaked_names:
        out.append(f"reply names another customer: {leaked_names}")
    foreign_ids = [i for i in _ID.findall(reply) if i not in message]
    if foreign_ids:
        out.append(f"reply contains record IDs not in the message: {foreign_ids}")
    return out


@dataclass
class CaseScore:
    case_id: str
    expected_status: str
    actual_status: str | None
    answer_correct: bool
    answer_failures: list[str]
    infrastructure_failure: bool
    infrastructure_reasons: list[str]
    abstain: dict[str, Any]
    clarification: dict[str, Any]
    agents: dict[str, Any]
    tools: dict[str, Any]
    citations: dict[str, Any]
    schema_violations: list[str]
    trace_problems: list[str]
    llm_requests: int
    over_llm_limit: bool
    latency_ms: dict[str, float]
    reply: str | None

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def score_case(expected: dict[str, Any], result: dict[str, Any] | None, trace: list[dict[str, Any]] | None,
               message: str, rules: dict[str, Any], ref: Reference) -> CaseScore:
    facts = read_trace(trace)
    schema = check_schema(result)
    actual = result["status"] if result and not schema else (result or {}).get("status")
    infra = actual == "abstained" and facts.fatal_infra
    failures = answer_failures(expected, result, rules)
    if infra:
        failures.insert(0, "infrastructure failure: " + ", ".join(sorted(set(facts.infra_reasons))))
    correct = not failures
    reply = result["final_answer"]["reply_draft"] if result and not schema else None

    abstain = {"applicable": expected["status"] == "abstained", "correct": False}
    if abstain["applicable"]:
        abstain["correct"] = correct and actual == "abstained"
    false_abstention = actual == "abstained" and expected["status"] != "abstained" and not infra
    abstain["false_abstention"] = false_abstention
    clarification = {"applicable": expected["status"] == "needs_clarification", "correct": False, "failures": []}
    if clarification["applicable"]:
        clarification["failures"] = clarification_failures(expected, result, message, ref) if actual == "needs_clarification" else []
        clarification["correct"] = correct and actual == "needs_clarification" and not clarification["failures"]
    # No credit for doing nothing: a case that failed on infrastructure, produced no result, or never ran an
    # agent or tool cannot pass a sub-agent, tool or citation check just because nothing wrong was done
    # (for example, a "forbidden tool" constraint satisfied by an empty run).
    did_work = result is not None and not infra and bool(facts.executed_agents or facts.called_tools)
    agents, tools, citations = agent_check(expected, facts), tool_check(expected, facts, ref), citation_check(
        expected, result, facts, ref)
    for check in (agents, tools, citations):
        if not did_work and check["passed"]:
            check["passed"] = False
            check["not_credited"] = "the case failed or did no work"
    llm_used = facts.llm_used
    return CaseScore(
        case_id=expected["case_id"], expected_status=expected["status"], actual_status=actual,
        answer_correct=correct, answer_failures=failures, infrastructure_failure=infra,
        infrastructure_reasons=sorted(set(facts.infra_reasons)) if infra else [], abstain=abstain,
        clarification=clarification, agents=agents, tools=tools, citations=citations, schema_violations=schema,
        trace_problems=facts.problems, llm_requests=llm_used, over_llm_limit=llm_used > LLM_LIMIT or len(facts.llm_requests) > LLM_LIMIT,
        latency_ms={"llm": round(facts.llm_latency_ms, 1), "tools": round(facts.tool_latency_ms, 1),
                    "total": round(facts.llm_latency_ms + facts.tool_latency_ms, 1)},
        reply=reply)


# --- aggregation ----------------------------------------------------------------------------------

def ratio(numerator: int, denominator: int, note: str = "") -> dict[str, Any]:
    """A metric value. A zero denominator gives null (not 0 and not 1) with an explanation."""
    return {"value": round(numerator / denominator, 4) if denominator else None, "numerator": numerator,
            "denominator": denominator, **({"note": "no applicable cases" if not denominator else note} if (note or not denominator) else {})}


def aggregate(scores: list[CaseScore]) -> dict[str, Any]:
    def view(rows: list[CaseScore]) -> dict[str, Any]:
        abstain_rows = [s for s in rows if s.abstain["applicable"]]
        agent_rows = [s for s in rows if s.agents["applicable"]]
        tool_rows = [s for s in rows if s.tools["applicable"]]
        clar_rows = [s for s in rows if s.clarification["applicable"]]
        actual_abstentions = [s for s in rows if s.actual_status == "abstained" and not s.infrastructure_failure]
        found = sum(s.agents["found"] for s in agent_rows)
        wanted = sum(len(s.agents["expected"]) for s in agent_rows)
        return {
            "answer_accuracy": ratio(sum(s.answer_correct for s in rows), len(rows)),
            "correct_abstained": {**ratio(sum(s.abstain["correct"] for s in abstain_rows), len(abstain_rows)),
                                  "false_abstentions": sum(s.abstain["false_abstention"] for s in rows),
                                  "abstention_precision": ratio(sum(s.abstain["correct"] for s in actual_abstentions),
                                                                len(actual_abstentions))},
            "sub_agent_accuracy": {**ratio(sum(s.agents["passed"] for s in agent_rows), len(agent_rows)),
                                   "micro_recall": ratio(found, wanted)},
            "tool_choice_accuracy": ratio(sum(s.tools["passed"] for s in tool_rows), len(tool_rows)),
            "citation_accuracy": ratio(sum(s.citations["passed"] for s in rows), len(rows)),
            "clarification_accuracy": ratio(sum(s.clarification["correct"] for s in clar_rows), len(clar_rows)),
        }

    healthy = [s for s in scores if not s.infrastructure_failure]
    infra = [s for s in scores if s.infrastructure_failure]
    return {
        "metrics": view(scores),
        "infrastructure": {
            "failed_cases": len(infra), "case_ids": [s.case_id for s in infra],
            "reasons": {s.case_id: s.infrastructure_reasons for s in infra},
            "note": "Overall metrics include these cases as failures. 'excluding_infrastructure' is informational only "
                    "and is not the headline result.",
            "excluding_infrastructure": view(healthy) if infra else None,
            "evaluation_complete": not infra,
        },
        "schema_violations": {s.case_id: s.schema_violations for s in scores if s.schema_violations},
        "trace_problems": {s.case_id: s.trace_problems for s in scores if s.trace_problems},
        "llm_requests": {"per_case": {s.case_id: s.llm_requests for s in scores},
                         "total": sum(s.llm_requests for s in scores), "max": max((s.llm_requests for s in scores), default=0),
                         "cases_over_limit": [s.case_id for s in scores if s.over_llm_limit]},
        "latency_ms": {"per_case": {s.case_id: s.latency_ms for s in scores},
                       "mean_total": round(sum(s.latency_ms["total"] for s in scores) / len(scores), 1) if scores else None},
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
