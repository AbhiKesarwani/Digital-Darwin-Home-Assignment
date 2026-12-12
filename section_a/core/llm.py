"""OpenAI-compatible chat client with a hard per-case request budget.

* Every attempted request is counted before it is sent: planning, worker turns,
  repairs, retries and the final review all draw from the same budget. A request
  that fails is still counted. When the budget is spent, `chat` raises
  BudgetExhausted without sending anything, so an eleventh request is impossible.
* SDK retries are disabled (max_retries=0); any retry is an explicit, counted call.
* Each request has a wall-clock deadline (timeout_s, LLM_TIMEOUT_S) around the whole awaited call, so a
  provider that keeps the connection alive but never finishes cannot hold a case open. A timed-out request
  is counted like any other failed request.
* Only standard chat-completions fields are sent (model, messages, tools,
  temperature), so OpenRouter, OpenAI, Ollama and similar servers all work.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from openai import AsyncOpenAI

Transport = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class LLMError(RuntimeError):
    """The request was sent (and counted) but failed or returned nothing usable."""


class LLMCreditError(LLMError):
    """HTTP 402: the account cannot pay for the request. Retrying the same request cannot help."""


class LLMTruncated(LLMError):
    """The reply hit the output-token limit; its content (even valid-looking JSON) is not used."""


class BudgetExhausted(RuntimeError):
    """No request left in this case's budget; nothing was sent."""


@dataclass
class RequestRecord:
    number: int
    agent: str
    purpose: str
    status: str  # ok | error
    latency_ms: float
    error: str | None = None


@dataclass
class Budget:
    """The authoritative per-case counter. One instance per case, never reset."""

    limit: int = 10
    records: list[RequestRecord] = field(default_factory=list)

    @property
    def used(self) -> int:
        return len(self.records)

    @property
    def remaining(self) -> int:
        return self.limit - self.used


@dataclass
class ToolCall:
    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] | None  # None when the JSON was malformed
    parse_error: str | None = None


@dataclass
class LLMReply:
    content: str
    tool_calls: list[ToolCall]
    message: dict[str, Any]  # assistant message to append to the conversation, as returned
    request_number: int


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, *, timeout_s: float = 60.0,
                 max_tokens: int = 2048, transport: Transport | None = None) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.credit_problem: str | None = None  # once set, no further request is sent in this run
        self._transport = transport
        self._client = None if transport else AsyncOpenAI(
            base_url=base_url, api_key=api_key, max_retries=0, timeout=timeout_s)

    async def chat(self, budget: Budget, messages: list[dict[str, Any]], *, agent: str, purpose: str,
                   tools: list[dict[str, Any]] | None = None) -> LLMReply:
        if self.credit_problem:
            raise LLMCreditError(self.credit_problem)  # nothing is sent, so nothing is counted
        if budget.remaining <= 0:
            raise BudgetExhausted(f"LLM budget of {budget.limit} requests is spent")
        record = RequestRecord(budget.used + 1, agent, purpose, "error", 0.0)
        budget.records.append(record)  # counted before sending
        # max_tokens bounds the reply (our outputs are short JSON/function calls) and stops
        # providers such as OpenRouter from reserving credit for the model's full output limit.
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0,
                                   "max_tokens": self.max_tokens}
        if tools:
            payload["tools"] = tools
        started = time.perf_counter()
        try:
            raw = await self._send(payload)
            reply = _parse(raw, record.number)
        except Exception as exc:  # any provider, transport or parsing failure; cancellation still propagates
            record.latency_ms = _ms(started)
            record.error = _safe_error(exc)
            if getattr(exc, "status_code", None) == 402 or isinstance(exc, LLMCreditError):
                self.credit_problem = ("the language model account has insufficient credit or the token limit is "
                                       "too high for it (HTTP 402); check credits or lower LLM_MAX_TOKENS")
                raise LLMCreditError(self.credit_problem) from None
            if isinstance(exc, LLMError):
                raise exc from None
            raise LLMError(record.error) from None
        record.latency_ms = _ms(started)
        record.status = "ok"
        return reply

    async def _send(self, payload: dict[str, Any]) -> dict[str, Any]:
        # asyncio.timeout bounds the whole call; the SDK's own timeout only limits each network wait. On expiry it
        # cancels the pending request and raises TimeoutError, which chat() records as a failed, counted request.
        # A cancellation that does not come from this deadline (CancelledError) is never caught here or in chat().
        try:
            async with asyncio.timeout(self.timeout_s):
                if self._transport is not None:
                    return await self._transport(payload)
                response = await self._client.chat.completions.create(**payload)  # type: ignore[union-attr]
                return response.model_dump(exclude_none=True)
        except TimeoutError:
            raise LLMError(f"no complete response within {self.timeout_s:g}s") from None


def _parse(raw: dict[str, Any], number: int) -> LLMReply:
    choices = raw.get("choices") or []
    if not choices:
        raise LLMError("response has no choices")
    if choices[0].get("finish_reason") == "length":
        # Cut off by max_tokens: tool arguments or JSON may be incomplete even if they parse.
        raise LLMTruncated("reply was cut off by the output-token limit (LLM_MAX_TOKENS)")
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        text = function.get("arguments") or "{}"
        try:
            args = json.loads(text) if isinstance(text, str) else dict(text)
            error = None if isinstance(args, dict) else "arguments are not a JSON object"
            args = args if isinstance(args, dict) else None
        except ValueError as exc:
            args, error = None, f"arguments are not valid JSON: {exc}"
        calls.append(ToolCall(call.get("id") or f"call_{number}_{len(calls)}", function.get("name") or "",
                              text if isinstance(text, str) else json.dumps(text), args, error))
    if not content and not calls:
        raise LLMError("response has neither content nor tool calls")
    assistant: dict[str, Any] = {"role": "assistant", "content": content or None}
    if calls:
        assistant["tool_calls"] = [{"id": c.id, "type": "function",
                                    "function": {"name": c.name, "arguments": c.arguments_raw}} for c in calls]
    return LLMReply(content, calls, assistant, number)


def _safe_error(exc: BaseException) -> str:
    """Error text without request details (the SDK never echoes the key, but be strict)."""
    text = f"{type(exc).__name__}: {str(exc)[:300]}"
    return text.replace("Bearer ", "Bearer [redacted] ")


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 1)
