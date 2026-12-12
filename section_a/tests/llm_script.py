"""Scripted stand-in for the chat-completions endpoint, for deterministic runtime tests.

These scripts test the runtime's handling of model output (budget, parsing, guards,
validation). They say nothing about how well a real model reasons; that is checked
with live runs recorded in README.md.
"""

import json
from typing import Any

from core.llm import Budget, LLMClient
from core.mcp_client import McpClientManager
from core.trace import Trace
from agents.graph import RECURSION_LIMIT, build_graph
from agents.worker import CaseRuntime

AS_OF = "2026-12-01T10:00:00+05:30"
_counter = {"n": 0}


def call(name: str, args: Any = None, raw: str | None = None) -> dict:
    _counter["n"] += 1
    return {"id": f"call_{_counter['n']}", "type": "function",
            "function": {"name": name, "arguments": raw if raw is not None else json.dumps(args or {})}}


def reply(*calls: dict, content: str | None = None) -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = list(calls)
    return {"choices": [{"message": message}]}


class Script:
    """Returns the scripted replies in order; an Exception item is raised instead."""

    def __init__(self, steps: list[Any], *, repeat_last: bool = False) -> None:
        self.steps = list(steps)
        self.payloads: list[dict] = []
        self.repeat_last = repeat_last

    async def __call__(self, payload: dict) -> dict:
        self.payloads.append(json.loads(json.dumps(payload)))  # snapshot, the runtime mutates its lists
        if not self.steps:
            raise AssertionError("script exhausted")
        step = self.steps[0] if (self.repeat_last and len(self.steps) == 1) else self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def plan(*delegations: tuple[str, str, dict], language: str = "english") -> dict:
    return reply(call("submit_plan", {"language": language, "request_summary": "test",
                                      "delegations": [{"to": t, "goal": g, "inputs": i} for t, g, i in delegations]}))


def final(status: str, category: str, request_type: str, text: str, kb: list[str] | None = None) -> dict:
    return reply(call("submit_final", {"status": status, "category": category, "request_type": request_type,
                                       "reply_draft": text, "kb_article_ids": kb or []}))


def findings(**fields: Any) -> dict:
    return reply(call("submit_findings", {"summary": fields.pop("summary", "done"), "outcome": "complete", **fields}))


async def run_case(mcp: McpClientManager | Any, script: Script, text: str, *, as_of: str = AS_OF,
                   case_id: str = "T1", limit: int = 10, timeout_s: float = 60.0,
                   llm: LLMClient | None = None) -> tuple[dict, Trace, Budget, dict]:
    budget, trace = Budget(limit), Trace()
    llm = llm or LLMClient("http://unused", "sk-test-secret-key", "scripted", transport=script, timeout_s=timeout_s)
    rt = CaseRuntime(case_id, as_of, llm, budget, mcp, trace)
    state = {"case_id": case_id, "message": text, "as_of": as_of, "pending": [], "completed": [], "notes": [],
             "findings": {}, "context": {}, "evidence": [], "errors": [], "extra_rounds": 0, "review": None,
             "fatal": None, "result": None, "plan": None}
    final_state = await build_graph().ainvoke(
        state, config={"configurable": {"runtime": rt}, "recursion_limit": RECURSION_LIMIT})
    return final_state["result"], trace, budget, final_state
