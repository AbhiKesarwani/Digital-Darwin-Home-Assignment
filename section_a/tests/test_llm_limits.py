"""Output-token limit, truncated replies and HTTP 402 handling (regression tests)."""

import pytest
import pytest_asyncio

from app.config import ConfigError, DEFAULT_MAX_TOKENS, parse_max_tokens
from core.llm import Budget, LLMClient, LLMCreditError, LLMTruncated
from core.mcp_client import McpClientManager
from llm_script import Script, call, final, plan, reply, run_case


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
