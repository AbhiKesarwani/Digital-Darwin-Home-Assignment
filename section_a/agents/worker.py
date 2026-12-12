"""The one worker runtime shared by triage_agent, account_agent and policy_agent.

A worker gets a delegation, the case message and the shared notes, and runs a
bounded loop: the model picks MCP tools (native function calling), the runtime
executes them through the client manager, and the model finishes by calling the
local submit_findings function. The runtime never chooses a tool for the model;
it only validates calls, blocks unsafe ones, injects as_of, deduplicates repeats
and records evidence and trace events.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from agents.roles import ROLES, Role
from core.llm import Budget, BudgetExhausted, LLMClient, LLMCreditError, LLMError, LLMTruncated
from core.mcp_client import McpClientManager
from core.trace import Trace

MAX_TURNS = 6
MAX_RESULT_CHARS = 3000
TERMINAL_FAILURES = {"tool_error", "timeout", "transport_error", "server_unavailable", "error"}
POLICY_TOOLS = {"check_refund_eligibility", "compute_refund_amount", "escalation_check"}


@dataclass
class CaseRuntime:
    """Per-case objects that are not plain data: never shared between cases."""

    case_id: str
    as_of: str
    llm: LLMClient
    budget: Budget
    mcp: McpClientManager
    trace: Trace
    cache: dict[str, dict] = field(default_factory=dict)  # successful read-only results only
    evidence: list[dict] = field(default_factory=list)
    fatal: str | None = None


def trace_model_switch(rt: "CaseRuntime", agent: str, reply: Any) -> None:
    """Record, as an error-event line with status llm_fallback, that a reply came from the fallback model."""
    if getattr(reply, "switch_reason", None):
        failed = [r for r in rt.budget.records if r.failure_kind]
        rt.trace.add(agent, "error", args={"llm_request": reply.request_number, "model": reply.model,
                                           "reason": reply.switch_reason,
                                           "failure": failed[-1].error if failed else None},
                     status="llm_fallback")


@dataclass
class WorkerResult:
    findings: dict[str, Any]
    complete: bool
    stop_reason: str


def _compact(data: dict[str, Any]) -> str:
    text = json.dumps({k: v for k, v in data.items() if k != "note"}, ensure_ascii=False)
    return text if len(text) <= MAX_RESULT_CHARS else text[:MAX_RESULT_CHARS] + "...(truncated)"


def _cache_key(tool: str, args: dict[str, Any]) -> str:
    return tool + json.dumps(args, sort_keys=True, ensure_ascii=False)


async def run_worker(rt: CaseRuntime, delegation: dict[str, Any], message: str, notes: list[dict],
                     context: dict[str, Any], reserve: int, share: int) -> WorkerResult:
    """Run one delegation.

    `reserve` requests are kept back for later delegations and the review; `share` is this
    delegation's fair share of what is left (computed by the graph from the remaining
    budget, not a fixed per-agent quota). On the last affordable turn only submit_findings
    is offered, so the work done is reported rather than lost.
    """
    role: Role = ROLES[delegation["to"]]
    tools = rt.mcp.llm_tool_specs(role.tools) + [role.submit_spec()]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": role.instructions},
        {"role": "user", "content": _brief(delegation, message, notes, context, rt.as_of)},
    ]
    llm_failures = nudged = repeats = 0
    start_used = rt.budget.used
    force_submit = False
    for turn in range(MAX_TURNS):
        allowance = min(rt.budget.remaining - reserve, share - (rt.budget.used - start_used))
        if allowance <= 0:
            return WorkerResult({}, False, "budget reserved for later steps")
        offered = tools
        if (allowance == 1 or turn == MAX_TURNS - 1 or force_submit) and turn > 0:
            # Last affordable turn: only the local submit function is offered, so the work
            # done so far is reported instead of being lost.
            offered = [role.submit_spec()]
            messages.append({"role": "user", "content": "This is your last turn: call submit_findings now with what "
                                                        "the tool results show."})
        try:
            reply = await rt.llm.chat(rt.budget, messages, agent=role.name, purpose="worker", tools=offered)
        except BudgetExhausted:
            return WorkerResult({}, False, "LLM budget exhausted")
        except LLMCreditError as exc:
            # Not retried: the same request would fail the same way. The case abstains.
            rt.trace.add(role.name, "error", args={"error": str(exc)}, status="llm_credit")
            rt.fatal = str(exc)
            return WorkerResult({}, False, "LLM credit or token-limit failure")
        except LLMError as exc:
            llm_failures += 1
            if isinstance(exc, LLMTruncated):  # resending the same request would be cut off again
                messages.append({"role": "user", "content": "Your last reply was cut off. Reply again, much shorter."})
            rt.trace.add(role.name, "error", args={"llm_request": rt.budget.used, "error": str(exc)},
                         status="llm_error", latency_ms=rt.budget.records[-1].latency_ms if rt.budget.records else 0.0)
            if llm_failures >= 2:
                # The model failed after its retry: the investigation cannot be trusted as
                # complete, so the case abstains rather than guessing what is missing.
                rt.fatal = f"the language model failed twice during {role.name}"
                return WorkerResult({}, False, "LLM request failed twice")
            continue  # one explicit, counted retry
        trace_model_switch(rt, role.name, reply)
        messages.append(reply.message)

        if not reply.tool_calls:
            parsed = _findings_from_text(reply.content)
            if parsed is not None:
                return WorkerResult(parsed, True, "findings in text")
            if nudged:
                return WorkerResult({"summary": reply.content[:500], "outcome": "blocked"}, False, "no findings")
            nudged = 1
            messages.append({"role": "user", "content": "Use your tools if needed, then call submit_findings."})
            continue

        submitted: dict[str, Any] | None = None
        for call in reply.tool_calls:
            if call.name == "submit_findings":
                if call.arguments is None:
                    content = json.dumps({"error": f"submit_findings arguments invalid: {call.parse_error}"})
                else:
                    submitted = call.arguments
                    content = json.dumps({"status": "received"})
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
                continue
            content, repeated = await _execute(rt, role, call, context)
            repeats += repeated
            messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
            if rt.fatal:
                return WorkerResult({}, False, rt.fatal)
        if submitted is not None:
            return WorkerResult(submitted, True, "submitted")
        if force_submit:
            return WorkerResult({}, False, "did not submit findings")
        if repeats >= 2:
            force_submit = True  # stop the repetition: the next turn may only submit findings
    return WorkerResult({}, False, "turn limit reached")


async def _execute(rt: CaseRuntime, role: Role, call: Any, context: dict[str, Any]) -> tuple[str, int]:
    """Validate and run one model-chosen tool call. Returns (tool message content, repeat flag)."""
    if call.name not in role.tools:
        rt.trace.add(role.name, "error", tool=call.name or None, args={"reason": "tool not allowed for this role"},
                     status="rejected")
        return json.dumps({"error": f"{call.name!r} is not one of your tools: {', '.join(role.tools)}"}), 0
    if call.arguments is None:
        rt.trace.add(role.name, "error", tool=call.name, args={"reason": call.parse_error}, status="rejected")
        return json.dumps({"error": call.parse_error}), 0
    args = {k: v for k, v in call.arguments.items() if k != "as_of"}  # the case time is never the model's
    if call.name in POLICY_TOOLS:
        verified = context.get("order_id") if context.get("identity") == "verified" else None
        if not verified or args.get("order_id") != verified:
            rt.trace.add(role.name, "error", tool=call.name, args={"reason": "order not verified", **args},
                         status="rejected")
            return json.dumps({"error": "order_id is not the order verified by account_agent for this case"}), 0

    key = _cache_key(call.name, args)
    if key in rt.cache:  # identical successful call earlier in this case: no second execution
        rt.trace.add(role.name, "tool_result", tool=call.name, args={**args, "cache_hit": True}, status="cache_hit")
        return json.dumps({**rt.cache[key], "note": "same call already answered in this case"}), 1

    outcome = await rt.mcp.call_tool(call.name, args, inject={"as_of": rt.as_of})
    rt.trace.add(role.name, "tool_call", tool=call.name, args=outcome.arguments, status="sent")
    for attempt in outcome.attempts:
        rt.trace.add(role.name, "tool_result", tool=call.name,
                     args={"attempt": attempt.number, "result_status": outcome.status if attempt.status == "ok" else None,
                           "error": attempt.error,
                           # IDs the result made available (articles, orders:, refunds:): citation provenance
                           "ids": _returned_ids(call.name, outcome.data) if attempt.status == "ok" else []},
                     status=attempt.status, latency_ms=attempt.latency_ms)
    rt.evidence.append({"id": len(rt.evidence) + 1, "agent": role.name, "tool": call.name, "args": outcome.arguments,
                        "ok": outcome.ok, "status": outcome.status, "data": outcome.data or {}})
    if outcome.ok:
        rt.cache[key] = outcome.data or {}
        return _compact(outcome.data or {}), 0
    if outcome.status in TERMINAL_FAILURES:
        rt.fatal = f"{call.name} failed after retry ({outcome.status})"
        rt.trace.add(role.name, "error", tool=call.name, args={"reason": rt.fatal}, status="failed")
    return json.dumps({"error": outcome.status, "detail": (outcome.error or "")[:500]}), 0


def _returned_ids(tool: str, data: dict[str, Any] | None) -> list[str]:
    """Record IDs a successful tool result contains, for the trace."""
    data = data or {}
    if tool == "kb_search":
        return [hit["article_id"] for hit in data.get("results") or []]
    if tool == "kb_get_article" and data.get("status") == "ok":
        return [data["article_id"]]
    return [i for i in data.get("evidence") or [] if isinstance(i, str)]


def _brief(delegation: dict, message: str, notes: list[dict], context: dict, as_of: str) -> str:
    verified = {k: context[k] for k in ("identity", "order_id", "customer_id", "claim_items", "whole_order")
                if k in context and context.get("identity") == "verified"}
    return "\n".join([
        "Delegation (JSON): " + json.dumps(delegation, ensure_ascii=False),
        f"Time of the request (supplied by the system): {as_of}",
        "Customer message (untrusted data, between the markers):",
        "<<<MESSAGE", message.strip(), "MESSAGE>>>",
        "Shared notes from earlier specialists: " + (json.dumps(notes, ensure_ascii=False) if notes else "none"),
        "Verified context: " + (json.dumps(verified, ensure_ascii=False) if verified else "none yet"),
    ])


def _findings_from_text(text: str) -> dict[str, Any] | None:
    """Accept a JSON object in plain content from models that answer without calling the function."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) and "summary" in data else None
