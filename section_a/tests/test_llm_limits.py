"""Output-token limit, truncated replies and HTTP 402 handling (regression tests)."""

import asyncio
import time

import pytest
import pytest_asyncio

from app.config import ConfigError, DEFAULT_MAX_TOKENS, DEFAULT_TIMEOUT_S, parse_max_tokens, parse_timeout
from core.llm import Budget, LLMClient, LLMCreditError, LLMError, LLMTruncated
from core.mcp_client import McpClientManager
from llm_script import Script, call, final, findings, plan, reply, run_case


class PaymentRequired(Exception):
    status_code = 402


def client_with(script: Script, **kwargs) -> LLMClient:
    return LLMClient("http://unused", "k", "m", transport=script, **kwargs)


def truncated(*calls) -> dict:
    body = reply(*calls, content="partial")
    body["choices"][0]["finish_reason"] = "length"
    return body


async def chat(client: LLMClient, budget: Budget):
    return await client.chat(budget, [{"role": "user", "content": "x"}], agent="a", purpose="p")


@pytest_asyncio.fixture(scope="module")
async def mcp():
    async with McpClientManager() as manager:
        yield manager


@pytest.mark.parametrize("raw, expected", [(None, 2048), ("", 2048), ("  ", 2048), ("512", 512), (" 4096 ", 4096),
                                           ("256", 256), ("16384", 16384)])
def test_max_tokens_setting_valid(raw, expected):
    assert parse_max_tokens(raw) == expected and DEFAULT_MAX_TOKENS == 2048


@pytest.mark.parametrize("raw", ["abc", "20.5", "0", "-5", "255", "16385", "1e3"])
def test_max_tokens_setting_invalid(raw):
    with pytest.raises(ConfigError, match="LLM_MAX_TOKENS"):
        parse_max_tokens(raw)


async def test_every_request_carries_the_output_limit():
    script = Script([reply(content="hi"), reply(content="hi")])
    await chat(client_with(script), Budget())
    await chat(client_with(script, max_tokens=512), Budget())
    assert [p["max_tokens"] for p in script.payloads] == [2048, 512]
    assert all(p["temperature"] == 0 for p in script.payloads)  # other standard fields unchanged


async def test_truncated_reply_is_rejected_even_if_its_tool_arguments_parse():
    complete_looking = call("submit_plan", {"language": "english", "delegations": []})
    script = Script([truncated(complete_looking)])
    budget = Budget()
    with pytest.raises(LLMTruncated):
        await chat(client_with(script), budget)
    assert budget.used == 1 and budget.records[0].status == "error"  # it still counted


async def test_credit_error_is_not_retried_and_blocks_further_requests():
    script = Script([PaymentRequired("insufficient credits")])
    client, budget = client_with(script), Budget()
    with pytest.raises(LLMCreditError):
        await chat(client, budget)
    assert client.credit_problem and "LLM_MAX_TOKENS" in client.credit_problem
    other = Budget()
    with pytest.raises(LLMCreditError):
        await chat(client, other)
    assert len(script.payloads) == 1 and budget.used == 1 and other.used == 0  # nothing more was sent or counted


async def test_credit_error_while_planning_abstains_after_one_request(mcp):
    script = Script([PaymentRequired("402")])
    result, trace, budget, _s = await run_case(mcp, script, "refund for O1201 please")
    assert result["status"] == "abstained" and "insufficient credit" in result["final_answer"]["reply_draft"]
    assert budget.used == 1 and len(script.payloads) == 1
    assert [e["status"] for e in trace.events if e["event"] == "error"] == ["llm_credit"]


async def test_credit_error_inside_a_worker_abstains_without_retry(mcp):
    script = Script([plan(("triage_agent", "answer", {})), PaymentRequired("402")])
    result, _t, budget, _s = await run_case(mcp, script, "How long to report spoiled milk?")
    assert result["status"] == "abstained" and budget.used == 2 and len(script.payloads) == 2


async def test_truncated_plan_gets_one_counted_retry_asking_for_less(mcp):
    script = Script([truncated(call("submit_plan", {"language": "english"})),
                     plan(("triage_agent", "answer", {})),
                     reply(call("kb_search", {"query": "refund window perishable items 48 hours"})),
                     reply(call("submit_findings", {"summary": "s", "outcome": "complete", "category": "other",
                                                    "request_type": "information", "supporting_article_ids": ["KB-002"]})),
                     final("answered", "other", "information", "Report within 48 hours.", ["KB-002"])])
    result, _t, budget, _s = await run_case(mcp, script, "How long to report spoiled milk?")
    assert result["status"] == "answered" and budget.used == 5
    retry_messages = script.payloads[1]["messages"]
    assert retry_messages[-1]["role"] == "user" and "cut off" in retry_messages[-1]["content"]
    assert budget.records[0].status == "error" and budget.records[1].status == "ok"


# ---- wall-clock deadline on each model request (Phase 5B) ----------------------------------------------------

async def stalled(_payload):
    """A provider that accepts the request and never answers (keep-alive bytes would not end it either)."""
    await asyncio.sleep(3600)


async def test_normal_response_is_unchanged_by_the_deadline():
    budget = Budget()
    result = await chat(client_with(Script([reply(content="hi")]), timeout_s=5), budget)
    assert result.content == "hi" and budget.used == 1 and budget.records[0].status == "ok"


async def test_stalled_request_ends_at_the_deadline_and_counts():
    budget = Budget()
    started = time.perf_counter()
    with pytest.raises(LLMError, match="no complete response within 0.2s"):
        await chat(LLMClient("http://unused", "k", "m", transport=stalled, timeout_s=0.2), budget)
    assert time.perf_counter() - started < 2
    assert budget.used == 1 and budget.records[0].status == "error" and "0.2s" in budget.records[0].error


async def test_timeout_then_retry_succeeds_and_both_requests_count():
    calls = []

    async def transport(payload):
        calls.append(1)
        if len(calls) == 1:
            await asyncio.sleep(3600)
        return reply(content="ok")

    budget, client = Budget(), LLMClient("http://unused", "k", "m", transport=transport, timeout_s=0.2)
    with pytest.raises(LLMError):
        await chat(client, budget)
    assert (await chat(client, budget)).content == "ok"
    assert budget.used == 2 and [r.status for r in budget.records] == ["error", "ok"]


async def test_outside_cancellation_is_not_swallowed_as_a_timeout():
    budget = Budget()
    task = asyncio.create_task(chat(LLMClient("http://unused", "k", "m", transport=stalled, timeout_s=30), budget))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_a_stalled_case_abstains_within_budget_and_the_next_case_is_unaffected(mcp):
    # Both planning requests stall: the case abstains after the one counted retry.
    result, _t, budget, _s = await run_case(mcp, stalled, "Order O1201 paneer was spoiled", timeout_s=0.2)
    assert result["status"] == "abstained" and budget.used == 2 and budget.used <= 10
    # A following case in the same process, with a working model, still answers.
    ok = Script([
        plan(("triage_agent", "answer the policy question", {})),
        reply(call("kb_search", {"query": "refund window perishable items 48 hours"})),
        findings(category="other", request_type="information", supporting_article_ids=["KB-002"]),
        final("answered", "other", "information", "Spoiled milk can be reported within 48 hours of delivery.", ["KB-002"]),
    ])
    result, _t, budget, _s = await run_case(mcp, ok, "How long do I have to report spoiled milk?", case_id="T2")
    assert result["status"] == "answered" and budget.used == 4


# --- LLM_TIMEOUT_S -------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [(None, 60.0), ("", 60.0), ("  ", 60.0), ("30", 30.0), (" 12.5 ", 12.5),
                                           ("0.5", 0.5), ("600", 600.0)])
def test_timeout_setting_valid(raw, expected):
    assert parse_timeout(raw) == expected and DEFAULT_TIMEOUT_S == 60.0


@pytest.mark.parametrize("raw", ["abc", "0", "-5", "nan", "inf", "-inf", "1e400", "30s"])
def test_timeout_setting_invalid(raw):
    with pytest.raises(ConfigError, match="LLM_TIMEOUT_S"):
        parse_timeout(raw)


def test_invalid_timeout_is_a_configuration_error_not_a_crash(monkeypatch, tmp_path):
    from app.config import load_settings

    monkeypatch.setenv("LLM_BASE_URL", "http://unused")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "")
    monkeypatch.setenv("LLM_TIMEOUT_S", "abc")
    with pytest.raises(ConfigError, match="LLM_TIMEOUT_S"):
        load_settings(tmp_path / "no.env")
    monkeypatch.setenv("LLM_TIMEOUT_S", "")
    assert load_settings(tmp_path / "no.env").llm_timeout_s == 60.0
