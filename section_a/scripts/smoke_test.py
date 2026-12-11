"""Phase 0 compatibility checks for the two external interfaces.

    python scripts/smoke_test.py mcp   # MCP 2.x over stdio (offline)
    python scripts/smoke_test.py llm   # native tool calling on LLM_* settings
"""

import asyncio
import json
import os
import sys
from typing import Any

from dotenv import load_dotenv

PROBE_VAR = "DATA_DB"


def serve() -> None:
    """Run a one-tool MCP server; used only by the MCP check."""
    from mcp.server import MCPServer

    server = MCPServer("smoke", log_level="ERROR")

    @server.tool()
    def read_env(name: str) -> dict[str, Any]:
        """Return an environment variable as seen by the server process."""
        return {"value": os.environ.get(name)}

    server.run("stdio")


async def check_mcp() -> None:
    from mcp import Client, StdioServerParameters, stdio_client

    expected = "/tmp/smoke-probe.db"
    # The SDK forwards only a few safe variables by default, so DATA_DB and
    # DOCS_DIR are passed explicitly. LLM_API_KEY is deliberately not forwarded.
    params = StdioServerParameters(
        command=sys.executable,
        args=[__file__, "serve"],
        env={PROBE_VAR: expected, "DOCS_DIR": os.environ.get("DOCS_DIR", "")},
    )
    async with Client(stdio_client(params)) as client:
        names = [tool.name for tool in (await client.list_tools()).tools]
        result = await client.call_tool("read_env", {"name": PROBE_VAR}, read_timeout_seconds=10)

    if names != ["read_env"] or result.is_error:
        raise SystemExit(f"FAIL: tools={names} is_error={result.is_error}")
    if result.structured_content != {"value": expected}:
        raise SystemExit(f"FAIL: unexpected result {result.structured_content}")
    print("PASS: tool discovered and called over stdio; environment propagated")


def check_llm() -> None:
    """One full tool-calling round trip: request a call, return its result."""
    from pathlib import Path

    from openai import APIStatusError, OpenAI

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from app.config import ConfigError, parse_max_tokens

    load_dotenv()
    missing = [v for v in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL") if not os.environ.get(v)]
    if missing:
        raise SystemExit(f"BLOCKED: set {', '.join(missing)} (see .env.example)")

    # max_retries=0: every request must be visible to the call budget.
    client = OpenAI(
        base_url=os.environ["LLM_BASE_URL"],
        api_key=os.environ["LLM_API_KEY"],
        max_retries=0,
        timeout=60,
    )
    model = os.environ["LLM_MODEL"]
    try:
        # Without an explicit limit, providers such as OpenRouter reserve credit for the model's
        # full output limit (for example 16,384 tokens) and may answer HTTP 402.
        max_tokens = parse_max_tokens(os.environ.get("LLM_MAX_TOKENS"))
    except ConfigError as exc:
        raise SystemExit(f"BLOCKED: {exc}")

    def ask(messages: list[Any]) -> Any:
        try:
            response = client.chat.completions.create(model=model, messages=messages, tools=tools,
                                                      max_tokens=max_tokens)
        except APIStatusError as exc:
            if exc.status_code == 402:
                raise SystemExit("BLOCKED: HTTP 402 insufficient credit for this request: add credit or lower "
                                 f"LLM_MAX_TOKENS (now {max_tokens}).")
            raise SystemExit(f"FAIL: provider error {exc.status_code}")
        if response.choices[0].finish_reason == "length":
            raise SystemExit(f"FAIL: reply cut off at {max_tokens} tokens; raise LLM_MAX_TOKENS")
        return response

    tools = [{
        "type": "function",
        "function": {
            "name": "order_get",
            "description": "Look up one order by its ID.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    }]
    messages: list[Any] = [{"role": "user", "content": "What is the status of order O1023?"}]

    first = ask(messages)
    reply = first.choices[0].message
    if not reply.tool_calls:
        raise SystemExit(f"FAIL: {model} answered without a tool call")
    if len(reply.tool_calls) != 1:
        raise SystemExit(f"FAIL: expected exactly one tool call, got {len(reply.tool_calls)}")
    call = reply.tool_calls[0]
    arguments = json.loads(call.function.arguments)
    if call.function.name != "order_get" or arguments.get("order_id") != "O1023":
        raise SystemExit(f"FAIL: wrong call {call.function.name} {arguments}")

    messages.append(reply.model_dump(exclude_none=True))
    messages.append({
        "role": "tool",
        "tool_call_id": call.id,
        "content": json.dumps({"order_id": "O1023", "status": "delivered"}),
    })
    second = ask(messages)
    answer = second.choices[0].message.content or ""
    if "delivered" not in answer.lower():
        raise SystemExit(f"FAIL: tool result not used. Reply: {answer[:200]!r}")
    print(f"PASS: {model} made a native tool call and used its result (2 requests)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) == 2 else ""
    if mode == "serve":
        serve()
    elif mode == "mcp":
        asyncio.run(check_mcp())
    elif mode == "llm":
        check_llm()
    else:
        raise SystemExit("usage: smoke_test.py mcp|llm")
