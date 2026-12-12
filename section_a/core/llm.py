"""OpenAI-compatible chat client with a hard per-case request budget.

* Every attempted request is counted before it is sent: planning, worker turns,
  repairs, retries and the final review all draw from the same budget. A request
  that fails is still counted. When the budget is spent, `chat` raises
  BudgetExhausted without sending anything, so an eleventh request is impossible.
* SDK retries are disabled (max_retries=0); any retry is an explicit, counted call.
* Optional fallback model (LLM_FALLBACK_MODEL, same endpoint and key). If the primary fails with a
  recoverable provider-side error (rate limit on that model, 5xx, connection failure, timeout, or HTTP 402),
  the same messages are sent once to the fallback. Each chat() call makes at most two attempts, and every
  attempt is counted in the case budget. A failing model trips a per-model circuit breaker, so an unavailable
  model is not called again until a cooldown has passed (a 402 trips it for the rest of the run). An account-wide
  quota error (for example a daily limit shared by all free models), bad credentials and invalid requests never
  switch models: another model on the same account would fail the same way.
* Each request has a wall-clock deadline (timeout_s, LLM_TIMEOUT_S) around the whole awaited call, so a
  provider that keeps the connection alive but never finishes cannot hold a case open. A timed-out request
  is counted like any other failed request.
* Only standard chat-completions fields are sent (model, messages, tools,
  temperature), so OpenRouter, OpenAI, Ollama and similar servers all work.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import openai
from openai import AsyncOpenAI

Transport = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class LLMError(RuntimeError):
    """The request was sent (and counted) but failed or returned nothing usable."""


class LLMCreditError(LLMError):
    """HTTP 402: the account cannot pay for the request. Retrying the same request cannot help."""


class LLMQuotaError(LLMCreditError):
    """Account-wide request quota exhausted. Models on the same account share it, so switching models cannot help."""


class LLMTimeout(LLMError):
    """No complete response within the per-request deadline."""


class _ProviderError(Exception):
    """An error the provider reported inside an HTTP 200 body (some gateways do); carries its status code."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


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
    model: str | None = None  # model this request asked for
    actual_model: str | None = None  # model the provider says answered (when it reports one)
    fallback: bool = False  # True when this request went to the fallback model
    failure_kind: str | None = None  # see _failure_kind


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
    model: str | None = None  # model that produced this reply
    switch_reason: str | None = None  # set when the primary failed in this very call and the fallback answered


DEFAULT_COOLDOWN_S = 120.0  # how long a model that just failed is left alone when a fallback exists
FALLBACK_KINDS = frozenset({"timeout", "rate_limited", "unavailable", "credit"})
# 429 wording. Account-wide exhaustion stops the run, so it is claimed only on clear evidence: a known account-quota
# message, or a daily limit that names the account and is not relayed from one upstream provider. Any other 429 is an
# ordinary rate limit. A shared short-window limit (OpenRouter's free-models-per-min) applies to every free model,
# so switching cannot help, but it passes.
_ACCOUNT_QUOTA = re.compile(r"free-models-per-day|insufficient_quota|exceeded your current quota", re.IGNORECASE)
_ACCOUNT_DAILY = re.compile(r"\baccount\b.{0,80}(?:\bdaily\b|per[- ]?day)|(?:\bdaily\b|per[- ]?day).{0,80}\baccount\b",
                            re.IGNORECASE)
_UPSTREAM = re.compile(r"provider returned error|upstream|provider_name", re.IGNORECASE)
_SHARED_RATE_LIMIT = re.compile(r"free-models", re.IGNORECASE)
QUOTA_PROBLEM = ("the language model account's request quota is exhausted (HTTP 429, a daily or account-wide limit); "
                 "switching models does not reset it")
CREDIT_PROBLEM = ("the language model account has insufficient credit or the token limit is too high for it "
                  "(HTTP 402); check credits or lower LLM_MAX_TOKENS")


def _failure_kind(exc: BaseException) -> str:
    """Classify a failed request. Only `FALLBACK_KINDS` may switch models."""
    if isinstance(exc, LLMTruncated):
        return "output_limit"
    if isinstance(exc, LLMTimeout):
        return "timeout"
    status = getattr(exc, "status_code", None)
    if isinstance(exc, LLMCreditError) or status == 402:
        return "credit"
    if isinstance(status, int):
        if status == 429:
            text = str(exc)
            if _ACCOUNT_QUOTA.search(text) or (_ACCOUNT_DAILY.search(text) and not _UPSTREAM.search(text)):
                return "quota"
            return "shared_rate_limit" if _SHARED_RATE_LIMIT.search(str(exc)) else "rate_limited"
        if status in (401, 403):
            return "auth"
        if status in (400, 404, 405, 413, 422):
            return "invalid_request"
        if status == 408 or status >= 500:
            return "unavailable"
        return "other"
    if isinstance(exc, (openai.APIConnectionError, ConnectionError, OSError, asyncio.TimeoutError)):
        return "unavailable"
    return "other"


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, *, timeout_s: float = 60.0,
                 max_tokens: int = 2048, transport: Transport | None = None,
                 fallback_model: str | None = None, cooldown_s: float = DEFAULT_COOLDOWN_S,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.model = model
        self.fallback_model = fallback_model or None
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._open_until: dict[str, float] = {}  # circuit breaker: model -> time before which it is not called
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
        plan = self._models_to_try()  # one model, or two (first choice then the other); never a loop
        switched_from: tuple[str, str] | None = None
        for index, model in enumerate(plan):
            if index and budget.remaining <= 0:
                break
            record = RequestRecord(budget.used + 1, agent, purpose, "error", 0.0, model=model,
                                   fallback=model != self.model)
            budget.records.append(record)  # counted before sending
            # max_tokens bounds the reply (our outputs are short JSON/function calls) and stops
            # providers such as OpenRouter from reserving credit for the model's full output limit.
            payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": 0,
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
                kind = record.failure_kind = _failure_kind(exc)
                if kind == "quota" and self.fallback_model:  # without a fallback: an ordinary failure, as before
                    self.credit_problem = QUOTA_PROBLEM
                    raise LLMQuotaError(QUOTA_PROBLEM) from None
                self._trip(model, kind)
                if kind in FALLBACK_KINDS and index + 1 < len(plan) and budget.remaining > 0:
                    switched_from = (model, kind)
                    continue
                if kind == "credit" and all(self._open_until.get(m) == math.inf for m in self._configured()):
                    self.credit_problem = CREDIT_PROBLEM
                    raise LLMCreditError(CREDIT_PROBLEM) from None
                if isinstance(exc, LLMError):
                    raise exc from None
                raise LLMError(record.error) from None
            record.latency_ms = _ms(started)
            record.status = "ok"
            record.actual_model = raw.get("model") if isinstance(raw.get("model"), str) else None
            reply.model = model
            if switched_from:  # logged once, when the failure happens; later fallback use shows in the request log
                reply.switch_reason = f"{switched_from[0]} failed ({switched_from[1]}); answered by {model}"
            return reply
        raise BudgetExhausted(f"LLM budget of {budget.limit} requests is spent")

    def _configured(self) -> list[str]:
        return [self.model] + ([self.fallback_model] if self.fallback_model else [])

    def _available(self, model: str) -> bool:
        return self._clock() >= self._open_until.get(model, 0.0)

    def _trip(self, model: str, kind: str) -> None:
        """Open the circuit for a model after a recoverable failure (a 402 keeps it open for the run)."""
        if kind == "credit":
            self._open_until[model] = math.inf
        elif self.fallback_model and kind in FALLBACK_KINDS:
            self._open_until[model] = self._clock() + self.cooldown_s

    def _models_to_try(self) -> list[str]:
        """Models for one chat() call, in order. Without a fallback this is always [primary]. With one, a model
        that recently failed is skipped, and the second model is tried only if the first fails, so a call can
        never bounce between the two. If every model is cooling down, exactly one of them (the one due back
        first) is probed, so a brief outage of both cannot fail later cases without even trying."""
        if not self.fallback_model:
            return [self.model]
        up = [m for m in self._configured() if self._available(m)]
        if up:
            return up
        cooling = [m for m in self._configured() if self._open_until.get(m) != math.inf]
        return [min(cooling or [self.model], key=lambda m: self._open_until.get(m, 0.0))]

    async def _send(self, payload: dict[str, Any]) -> dict[str, Any]:
        # asyncio.timeout bounds the whole call; the SDK's own timeout only limits each network wait. On expiry it
        # cancels the pending request and raises TimeoutError, which chat() records as a failed, counted request.
        # A cancellation that does not come from this deadline (CancelledError) is never caught here or in chat().
        try:
            async with asyncio.timeout(self.timeout_s):
                if self._transport is not None:
                    raw = await self._transport(payload)
                else:
                    response = await self._client.chat.completions.create(**payload)  # type: ignore[union-attr]
                    raw = response.model_dump(exclude_none=True)
        except TimeoutError:
            raise LLMTimeout(f"no complete response within {self.timeout_s:g}s") from None
        return _check_error_body(raw)


def _check_error_body(raw: dict[str, Any]) -> dict[str, Any]:
    """Some gateways answer HTTP 200 with {"error": {...}} and no choices; treat that as the failure it is."""
    error = raw.get("error")
    if not raw.get("choices") and isinstance(error, dict):
        code = error.get("code")
        if isinstance(code, str) and code.isdigit():  # a 402 or 429 sent as text must not read as an outage
            code = int(code)
        raise _ProviderError(code if isinstance(code, int) else 502, str(error.get("message") or "provider error")[:300])
    return raw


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
