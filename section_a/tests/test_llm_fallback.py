"""Optional fallback model (LLM_FALLBACK_MODEL): activation, classification, circuit breaker and accounting.

Everything here is offline: a scripted transport stands in for the provider, so these tests show how the
runtime reacts to provider failures. They say nothing about how any real model behaves; compatibility of a
particular fallback model is a live question (see README.md).
"""

import asyncio
import json

import pytest
import pytest_asyncio

from app.config import ConfigError, load_settings
from core.llm import (Budget, BudgetExhausted, LLMClient, LLMCreditError, LLMError, LLMQuotaError,
                      LLMTimeout, RequestRecord)
from core.mcp_client import McpClientManager
from llm_script import Script, call, final, findings, plan, reply, run_case

PRIMARY, BACKUP = "provider/primary-x", "provider/backup-y"
MESSAGES = [
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "order O1"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_9", "type": "function", "function": {"name": "order_get", "arguments": "{\"order_id\": \"O1\"}"}}]},
    {"role": "tool", "tool_call_id": "call_9", "content": "{\"status\": \"ok\"}"},
]


class HTTPError(Exception):
    def __init__(self, status: int, text: str = "provider error") -> None:
        super().__init__(f"Error code: {status} - {text}")
        self.status_code = status


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Provider:
    """A transport that behaves per model: a response dict, an exception, or 'stall'. Records every call."""

    def __init__(self, **behaviour) -> None:
        self.behaviour = {PRIMARY: reply(content="from primary"), BACKUP: reply(content="from backup")}
        self.behaviour.update({(PRIMARY if k == "primary" else BACKUP): v for k, v in behaviour.items()})
        self.calls: list[dict] = []

    async def __call__(self, payload: dict) -> dict:
        self.calls.append(json.loads(json.dumps(payload)))
        what = self.behaviour[payload["model"]]
        if what == "stall":
            await asyncio.sleep(3600)
        if isinstance(what, Exception):
            raise what
        return what

    def models(self) -> list[str]:
        return [c["model"] for c in self.calls]


def make(provider: Provider, *, fallback: str | None = BACKUP, clock: Clock | None = None, **kwargs) -> LLMClient:
    return LLMClient("http://unused", "k", PRIMARY, transport=provider, fallback_model=fallback,
                     clock=clock or Clock(), **kwargs)


async def chat(client: LLMClient, budget: Budget, messages=None):
    return await client.chat(budget, messages or MESSAGES, agent="a", purpose="p")


# --- success on the primary: nothing changes --------------------------------------------------------

async def test_primary_success_never_touches_the_fallback():
    provider, budget = Provider(primary={**reply(content="ok"), "model": "provider/primary-x-2026"}), Budget()
    result = await chat(make(provider), budget)
    assert result.content == "ok" and provider.models() == [PRIMARY] and budget.used == 1
    assert result.model == PRIMARY and result.switch_reason is None
    record = budget.records[0]
    assert (record.model, record.actual_model, record.fallback, record.failure_kind) == (
        PRIMARY, "provider/primary-x-2026", False, None)


# --- activation -----------------------------------------------------------------------------------

RECOVERABLE = [
    ("rate limited on that model", HTTPError(429, "Provider returned error: temporarily rate-limited upstream"), "rate_limited"),
    ("service unavailable", HTTPError(503), "unavailable"),
    ("bad gateway", HTTPError(502), "unavailable"),
    ("request timeout status", HTTPError(408), "unavailable"),
    ("connection failure", ConnectionError("reset"), "unavailable"),
    ("error inside an HTTP 200 body", {"error": {"code": 429, "message": "Provider returned error"}}, "rate_limited"),
    ("error body without a code", {"error": {"message": "upstream exploded"}}, "unavailable"),
    ("credit error", HTTPError(402, "insufficient credits"), "credit"),
]


@pytest.mark.parametrize("label, failure, kind", RECOVERABLE, ids=[r[0] for r in RECOVERABLE])
async def test_recoverable_primary_failure_activates_the_fallback(label, failure, kind):
    provider, budget = Provider(primary=failure), Budget()
    result = await chat(make(provider), budget)
    assert result.content == "from backup" and result.model == BACKUP
    assert provider.models() == [PRIMARY, BACKUP] and budget.used == 2  # both attempts counted
    assert [r.status for r in budget.records] == ["error", "ok"]
    assert [r.fallback for r in budget.records] == [False, True]
    assert budget.records[0].failure_kind == kind and BACKUP in result.switch_reason and kind in result.switch_reason


async def test_a_stalled_primary_times_out_then_the_fallback_answers():
    provider, budget = Provider(primary="stall"), Budget()
    result = await chat(make(provider, timeout_s=0.2), budget)
    assert result.model == BACKUP and budget.used == 2 and budget.records[0].failure_kind == "timeout"


async def test_conversation_history_tools_and_limits_reach_the_fallback_unchanged():
    provider, budget = Provider(primary=HTTPError(503)), Budget()
    tools = [{"type": "function", "function": {"name": "order_get", "parameters": {"type": "object"}}}]
    await make(provider, max_tokens=512).chat(budget, MESSAGES, agent="a", purpose="p", tools=tools)
    first, second = provider.calls
    assert first["model"] == PRIMARY and second["model"] == BACKUP
    assert {k: v for k, v in first.items() if k != "model"} == {k: v for k, v in second.items() if k != "model"}
    assert second["messages"] == MESSAGES and second["tools"] == tools and second["max_tokens"] == 512
    assert second["messages"][2]["tool_calls"][0]["id"] == "call_9"  # the tool-call turn is intact


# --- failures that must NOT switch models ------------------------------------------------------------

NOT_ELIGIBLE = [
    ("invalid credentials", HTTPError(401, "invalid api key")),
    ("forbidden", HTTPError(403)),
    ("invalid request", HTTPError(400, "bad request")),
    ("unknown model", HTTPError(404, "no such model")),
    ("unprocessable request", HTTPError(422)),
    ("unclassified failure", RuntimeError("something odd")),
    ("no choices", {"choices": []}),
]


@pytest.mark.parametrize("label, failure", NOT_ELIGIBLE, ids=[n[0] for n in NOT_ELIGIBLE])
async def test_non_recoverable_failures_never_switch_models(label, failure):
    provider, budget = Provider(primary=failure), Budget()
    with pytest.raises(LLMError):
        await chat(make(provider), budget)
    assert provider.models() == [PRIMARY] and budget.used == 1 and not budget.records[0].fallback


async def test_a_truncated_reply_does_not_switch_models():
    cut = reply(content="partial")
    cut["choices"][0]["finish_reason"] = "length"
    provider, budget = Provider(primary=cut), Budget()
    with pytest.raises(LLMError):
        await chat(make(provider), budget)
    assert provider.models() == [PRIMARY] and budget.records[0].failure_kind == "output_limit"


@pytest.mark.parametrize("failure", [
    HTTPError(429, "Rate limit exceeded: free-models-per-day. Add credits to unlock more"),
    {"error": {"code": 429, "message": "daily request quota exhausted for this account"}},
])
async def test_account_wide_quota_stops_everything_and_does_not_switch(failure):
    provider, budget, client = Provider(primary=failure), Budget(), None
    client = make(provider)
    with pytest.raises(LLMQuotaError) as caught:
        await chat(client, budget)
    assert isinstance(caught.value, LLMCreditError)  # handled like any account problem: abstain, stop sending
    assert provider.models() == [PRIMARY] and budget.used == 1
    assert "does not reset" in client.credit_problem
    with pytest.raises(LLMCreditError):  # nothing more is sent for the rest of the run
        await chat(client, budget)
    assert provider.models() == [PRIMARY] and budget.used == 1


async def test_quota_error_from_the_fallback_also_stops_the_run():
    provider = Provider(primary=HTTPError(503), backup=HTTPError(429, "free-models-per-day exceeded"))
    client, budget = make(provider), Budget()
    with pytest.raises(LLMQuotaError):
        await chat(client, budget)
    assert provider.models() == [PRIMARY, BACKUP] and budget.used == 2 and client.credit_problem


# --- both fail, circuit breaker ---------------------------------------------------------------------

async def test_both_models_failing_raises_after_exactly_two_attempts_then_stops_calling_them():
    provider, budget = Provider(primary=HTTPError(503), backup=HTTPError(429, "rate limited")), Budget()
    client = make(provider)
    with pytest.raises(LLMError):
        await chat(client, budget)
    assert provider.models() == [PRIMARY, BACKUP] and budget.used == 2
    with pytest.raises(LLMError):  # both are cooling down: one probe only, of the model due back first
        await chat(client, budget)
    assert provider.models()[2:] == [PRIMARY] and budget.used == 3


async def test_a_brief_outage_of_both_does_not_block_later_calls():
    provider, budget = Provider(primary=HTTPError(503), backup=HTTPError(503)), Budget()
    client = make(provider)
    with pytest.raises(LLMError):
        await chat(client, budget)
    provider.behaviour[PRIMARY] = reply(content="from primary")  # recovered at once; the cooldown has not passed
    assert (await chat(client, budget)).model == PRIMARY and budget.used == 3


@pytest.mark.parametrize("fallback", [BACKUP, None])
async def test_a_shared_per_minute_limit_neither_switches_nor_stops_the_run(fallback):
    provider, budget = Provider(primary=HTTPError(429, "Rate limit exceeded: free-models-per-min.")), Budget()
    client = make(provider, fallback=fallback)
    for _ in range(2):
        with pytest.raises(LLMError):
            await chat(client, budget)
    assert provider.models() == [PRIMARY, PRIMARY] and client.credit_problem is None
    assert budget.records[0].failure_kind == "shared_rate_limit"


async def test_a_model_specific_quota_message_still_switches():
    provider = Provider(primary=HTTPError(429, "Quota exceeded for this model per minute"))
    assert (await chat(make(provider), Budget())).model == BACKUP


async def test_without_a_fallback_a_daily_limit_behaves_as_before():
    provider, budget = Provider(primary=HTTPError(429, "free-models-per-day")), Budget()
    client = make(provider, fallback=None)
    for _ in range(2):
        with pytest.raises(LLMError) as caught:
            await chat(client, budget)
        assert not isinstance(caught.value, LLMCreditError)
    assert client.credit_problem is None and provider.models() == [PRIMARY, PRIMARY]


async def test_circuit_breaker_skips_the_failed_primary_until_the_cooldown_passes():
    clock, provider, budget = Clock(), Provider(primary=HTTPError(503)), Budget()
    client = make(provider, clock=clock, cooldown_s=60)
    await chat(client, budget)                       # primary fails, fallback answers
    await chat(client, budget)                       # primary is skipped: straight to the fallback
    assert provider.models() == [PRIMARY, BACKUP, BACKUP] and budget.used == 3
    assert budget.records[2].fallback
    again = await chat(client, budget)               # still skipping the primary: no new "activation" to report
    assert again.model == BACKUP and again.switch_reason is None and budget.records[-1].fallback

    clock.now += 61                                  # cooldown over, primary recovered
    provider.behaviour[PRIMARY] = reply(content="from primary")
    result = await chat(client, budget)
    assert result.model == PRIMARY and provider.models()[-1] == PRIMARY and result.switch_reason is None


async def test_primary_still_down_after_the_cooldown_costs_one_probe_then_the_fallback():
    clock, provider, budget = Clock(), Provider(primary=HTTPError(503)), Budget()
    client = make(provider, clock=clock, cooldown_s=60)
    await chat(client, budget)
    clock.now += 61
    await chat(client, budget)                       # one probe of the primary, then the fallback
    assert provider.models() == [PRIMARY, BACKUP, PRIMARY, BACKUP]
    await chat(client, budget)                       # tripped again: no probe
    assert provider.models()[4:] == [BACKUP]


async def test_a_call_never_bounces_back_to_a_model_that_is_cooling_down():
    clock, provider, budget = Clock(), Provider(primary=HTTPError(503)), Budget()
    client = make(provider, clock=clock, cooldown_s=60)
    await chat(client, budget)                       # primary now open
    provider.behaviour[BACKUP] = HTTPError(503)
    with pytest.raises(LLMError):
        await chat(client, budget)
    assert provider.models() == [PRIMARY, BACKUP, BACKUP]  # the open primary was not tried as a second chance


async def test_a_credit_failure_keeps_the_primary_closed_for_the_whole_run():
    clock, provider, budget = Clock(), Provider(primary=HTTPError(402, "insufficient credits")), Budget()
    client = make(provider, clock=clock)
    assert (await chat(client, budget)).model == BACKUP
    clock.now += 10 ** 9
    assert (await chat(client, budget)).model == BACKUP
    assert provider.models() == [PRIMARY, BACKUP, BACKUP] and client.credit_problem is None


async def test_credit_failure_on_every_model_stops_the_run():
    provider = Provider(primary=HTTPError(402), backup=HTTPError(402))
    client, budget = make(provider), Budget()
    with pytest.raises(LLMCreditError):
        await chat(client, budget)
    assert client.credit_problem and budget.used == 2
    with pytest.raises(LLMCreditError):
        await chat(client, budget)
    assert budget.used == 2


@pytest.mark.parametrize("failure", [
    HTTPError(429, "Too Many Requests"),
    HTTPError(429, "Provider returned error: Quota exceeded for metric GenerateRequestsPerDayPerModel, provider_name X"),
    HTTPError(429, "daily limit reached for this model, temporarily rate-limited upstream"),
])
async def test_an_unclear_429_is_a_model_rate_limit_and_never_claims_account_exhaustion(failure):
    provider, budget = Provider(primary=failure), Budget()
    client = make(provider)
    assert (await chat(client, budget)).model == BACKUP
    assert budget.records[0].failure_kind == "rate_limited" and client.credit_problem is None


async def test_the_openai_account_quota_message_does_not_switch():
    provider = Provider(primary=HTTPError(429, "insufficient_quota: You exceeded your current quota"))
    with pytest.raises(LLMQuotaError):
        await chat(make(provider), Budget())
    assert provider.models() == [PRIMARY]


async def test_a_402_sent_as_text_in_a_200_body_closes_the_model_for_the_run():
    clock, provider = Clock(), Provider(primary={"error": {"code": "402", "message": "insufficient credits"}})
    client, budget = make(provider, clock=clock), Budget()
    await chat(client, budget)
    clock.now += 10 ** 9
    await chat(client, budget)
    assert provider.models() == [PRIMARY, BACKUP, BACKUP] and budget.records[0].failure_kind == "credit"


async def test_a_model_that_returned_402_is_never_called_again_in_any_outage_sequence():
    """Exhaustive over 5 calls: each call both models get one of ok/402/503, with or without the cooldown passing."""
    from itertools import product

    outcomes = {"ok": reply(content="ok"), "402": HTTPError(402), "503": HTTPError(503)}
    steps = list(product(outcomes, outcomes, (0, 200)))  # primary, backup, seconds passed before the call
    import random
    rng = random.Random(7)
    for _ in range(3000):
        clock, provider, blocked = Clock(), Provider(), set()
        client, budget = make(provider, clock=clock), Budget(100)
        for first, second, wait in (rng.choice(steps) for _ in range(6)):
            clock.now += wait
            provider.behaviour = {PRIMARY: outcomes[first], BACKUP: outcomes[second]}
            before = len(provider.calls)
            try:
                await chat(client, budget)
            except LLMError:
                pass
            sent = provider.models()[before:]
            assert not blocked & set(sent), (sent, blocked)
            assert len(sent) <= 2 and len(set(sent)) == len(sent)
            blocked |= {m for m in sent if provider.behaviour[m] is outcomes["402"]}
        if blocked == {PRIMARY, BACKUP}:
            assert client.credit_problem


async def test_a_long_outage_of_both_costs_no_more_requests_per_case_than_having_no_fallback():
    provider = Provider(primary=HTTPError(503), backup=HTTPError(503))
    client, used = make(provider), []
    for _case in range(8):
        budget = Budget()
        for _attempt in range(2):  # the runtime's call plus its one counted retry
            with pytest.raises(LLMError):
                await chat(client, budget)
        used.append(budget.used)
    assert used == [3] + [2] * 7  # first case meets both failures; every later one sends 2, as without a fallback


# --- the strict budget --------------------------------------------------------------------------------

async def test_every_attempt_counts_and_the_eleventh_request_is_never_sent():
    provider = Provider(primary=HTTPError(503), backup=HTTPError(503))
    client, budget = make(provider, cooldown_s=0), Budget(10)  # cooldown 0: both models always eligible
    for _ in range(5):
        with pytest.raises(LLMError):
            await chat(client, budget)
    assert budget.used == 10 and len(provider.calls) == 10
    with pytest.raises(BudgetExhausted):
        await chat(client, budget)
    assert len(provider.calls) == 10 and budget.used == 10


async def test_no_fallback_attempt_is_made_when_the_budget_has_no_request_left():
    provider, budget = Provider(primary=HTTPError(503)), Budget(1)
    with pytest.raises(LLMError):
        await chat(make(provider), budget)
    assert provider.models() == [PRIMARY] and budget.used == 1


async def test_a_fallback_attempt_uses_the_last_remaining_request():
    provider, budget = Provider(primary=HTTPError(503)), Budget(2)
    assert (await chat(make(provider), budget)).model == BACKUP
    assert budget.used == 2 and budget.remaining == 0


# --- no fallback configured: previous behaviour -------------------------------------------------------

async def test_without_a_fallback_every_call_goes_to_the_primary_and_nothing_opens():
    provider, budget = Provider(primary=HTTPError(503)), Budget()
    client = make(provider, fallback=None)
    for _ in range(3):
        with pytest.raises(LLMError):
            await chat(client, budget)
    assert provider.models() == [PRIMARY] * 3 and budget.used == 3 and not client._open_until


async def test_without_a_fallback_a_402_still_stops_the_run():
    provider, budget = Provider(primary=HTTPError(402)), Budget()
    client = make(provider, fallback=None)
    with pytest.raises(LLMCreditError):
        await chat(client, budget)
    assert client.credit_problem and "402" in client.credit_problem and budget.used == 1


def test_the_timeout_error_type_is_an_llm_error():
    assert issubclass(LLMTimeout, LLMError) and RequestRecord.__dataclass_fields__["failure_kind"]


# --- whole cases through the graph -------------------------------------------------------------------------

@pytest_asyncio.fixture(scope="module")
async def mcp():
    async with McpClientManager() as manager:
        yield manager


def info_script() -> Script:
    return Script([
        plan(("triage_agent", "answer the policy question", {})),
        reply(call("kb_search", {"query": "refund window perishable items 48 hours"})),
        findings(category="other", request_type="information", supporting_article_ids=["KB-002"]),
        final("answered", "other", "information", "Spoiled milk can be reported within 48 hours of delivery.", ["KB-002"]),
    ])


class Routed:
    """Transport: the scripted model answers for BACKUP; PRIMARY fails as configured."""

    def __init__(self, script: Script, primary_failure: Exception | None) -> None:
        self.script, self.primary_failure, self.models = script, primary_failure, []

    async def __call__(self, payload: dict) -> dict:
        self.models.append(payload["model"])
        if payload["model"] == PRIMARY and self.primary_failure is not None:
            raise self.primary_failure
        return await self.script(payload)


async def test_a_case_survives_a_primary_outage_and_the_trace_shows_the_switch(mcp):
    routed = Routed(info_script(), HTTPError(503))
    client = LLMClient("http://unused", "SECRET-KEY-123", PRIMARY, transport=routed, fallback_model=BACKUP, clock=Clock())
    result, trace, budget, _s = await run_case(mcp, None, "How long do I have to report spoiled milk?", llm=client)
    assert result["status"] == "answered" and result["final_answer"]["kb_article_ids"] == ["KB-002"]
    assert budget.used == 5 and routed.models == [PRIMARY] + [BACKUP] * 4  # 1 failed primary attempt, then fallback only
    switches = [e for e in trace.events if e["status"] == "llm_fallback"]
    assert len(switches) == 1 and switches[0]["event"] == "error" and switches[0]["args"]["model"] == BACKUP
    assert "503" in switches[0]["args"]["failure"] and switches[0]["args"]["llm_request"] == 2
    log = trace.events[-1]["args"]["llm_requests"]
    assert [r["model"] for r in log] == [PRIMARY] + [BACKUP] * 4
    assert [r["fallback"] for r in log] == [False] + [True] * 4
    assert log[0]["failure_kind"] == "unavailable" and log[0]["status"] == "error" and log[1]["status"] == "ok"
    assert "SECRET-KEY-123" not in json.dumps(trace.events)  # no key material in the trace


async def test_when_both_models_fail_the_case_abstains_in_a_controlled_way_and_the_next_case_runs(mcp):
    clock = Clock()
    routed = Routed(Script([]), HTTPError(503))

    async def both_down(payload: dict) -> dict:
        if payload["model"] == BACKUP and routed.script.steps is not None and not getattr(both_down, "healed", False):
            routed.models.append(BACKUP)
            raise HTTPError(429, "rate limited")
        return await routed(payload)

    client = LLMClient("http://unused", "k", PRIMARY, transport=both_down, fallback_model=BACKUP, clock=clock)
    result, trace, budget, _s = await run_case(mcp, None, "How long do I have to report spoiled milk?", llm=client)
    assert result["status"] == "abstained" and budget.used == 3  # both models once, then one probe on the retry
    assert trace.events[-1]["event"] == "final"
    assert [r.model for r in budget.records] == [PRIMARY, BACKUP, PRIMARY]

    # The providers recover and the cooldown passes: the next case, on the same client, is answered.
    both_down.healed, routed.primary_failure, routed.script = True, None, info_script()
    clock.now += 500
    result, _t, budget, _s = await run_case(mcp, None, "How long do I have to report spoiled milk?", case_id="T2", llm=client)
    assert result["status"] == "answered" and budget.used == 4 and budget.records[0].model == PRIMARY


async def test_an_account_quota_error_ends_the_case_and_never_reaches_the_fallback(mcp):
    routed = Routed(info_script(), HTTPError(429, "Rate limit exceeded: free-models-per-day"))
    client = LLMClient("http://unused", "k", PRIMARY, transport=routed, fallback_model=BACKUP, clock=Clock())
    result, trace, budget, _s = await run_case(mcp, None, "How long do I have to report spoiled milk?", llm=client)
    assert result["status"] == "abstained" and routed.models == [PRIMARY] and budget.used == 1
    assert any(e["status"] == "llm_credit" for e in trace.events)


# --- configuration ----------------------------------------------------------------------------------------

def settings_from(monkeypatch, tmp_path, **env):
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_FALLBACK_MODEL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {"LLM_BASE_URL": "http://x/v1", "LLM_MODEL": "m1", "LLM_API_KEY": "secret-key", **env}.items():
        monkeypatch.setenv(name, value)
    return load_settings(tmp_path / "absent.env")


def test_fallback_model_is_optional_and_read_from_the_environment(monkeypatch, tmp_path):
    assert settings_from(monkeypatch, tmp_path).llm_fallback_model is None
    assert settings_from(monkeypatch, tmp_path, LLM_FALLBACK_MODEL="  ").llm_fallback_model is None
    configured = settings_from(monkeypatch, tmp_path, LLM_FALLBACK_MODEL=" other/model ")
    assert configured.llm_fallback_model == "other/model" and "secret-key" not in repr(configured)


def test_a_fallback_equal_to_the_primary_is_a_configuration_error(monkeypatch, tmp_path):
    with pytest.raises(ConfigError, match="LLM_FALLBACK_MODEL"):
        settings_from(monkeypatch, tmp_path, LLM_FALLBACK_MODEL="m1")


def test_runtime_code_names_no_model_identifier():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    for folder in ("core", "agents", "app", "services", "mcp_servers"):
        for path in (root / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for banned in ("nemotron", "gemma", "gpt-4o", "openrouter.ai", ":free"):
                assert banned not in text.lower(), f"{path.name} mentions {banned}"
