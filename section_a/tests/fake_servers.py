"""Real MCP server subprocesses that misbehave on demand, for failure-handling tests.

Launched by the client manager like the production servers, via the small
modules `tests.fake_flaky` and `tests.fake_healthy`. State lives in files under
DOCS_DIR (a temporary folder in the tests) so it survives a server restart.
"""

import os
import sys
import time
from pathlib import Path
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from mcp_servers._common import INFRASTRUCTURE_MARKER, announce, configure_logging, reply, tool


def _state(name: str) -> Path:
    return Path(os.environ["DOCS_DIR"]) / name


def _bump(key: str) -> int:
    path = _state(f"{key}.count")
    count = int(path.read_text()) + 1 if path.exists() else 1
    path.write_text(str(count))
    return count


def flaky_server() -> MCPServer:
    server = MCPServer("flaky", log_level="ERROR")

    @server.tool()
    @tool
    def echo(text: str) -> dict[str, Any]:
        """Return the text."""
        return reply(text=text)

    @server.tool()
    @tool
    def fail_n(key: str, times: int) -> dict[str, Any]:
        """Fail with an infrastructure error for the first `times` calls, then succeed."""
        count = _bump(key)
        if count <= times:
            raise ToolError(f"{INFRASTRUCTURE_MARKER} simulated failure {count}")
        return reply(calls=count)

    @server.tool()
    @tool
    def die_once(key: str) -> dict[str, Any]:
        """Kill the server process on the first call; succeed after a restart."""
        marker = _state(f"{key}.died")
        if not marker.exists():
            marker.write_text("x")
            os._exit(3)
        return reply(survived=True)

    @server.tool()
    @tool
    def die_and_break() -> dict[str, Any]:
        """Kill the process and make every later start fail."""
        _state("fail_start").write_text("x")
        os._exit(3)

    @server.tool()
    @tool
    def hang_once(key: str, seconds: float) -> dict[str, Any]:
        """Sleep on the first call (to trigger a timeout); answer immediately afterwards."""
        if _bump(key) == 1:
            time.sleep(seconds)
        return reply(calls=_bump(key))

    @server.tool()
    @tool
    def always_hang(seconds: float) -> dict[str, Any]:
        """Sleep on every call."""
        time.sleep(seconds)
        return reply()

    @server.tool()
    @tool
    def missing() -> dict[str, Any]:
        """A normal not-found result."""
        return reply("not_found", message="nothing here")

    @server.tool()
    @tool
    def explode() -> dict[str, Any]:
        """Raise an unexpected exception."""
        raise RuntimeError("unexpected bug")

    @server.tool()
    @tool
    def env_report() -> dict[str, Any]:
        """Report which environment variables this process received."""
        return reply(
            has_llm_key="LLM_API_KEY" in os.environ,
            has_any_secret=any(k for k in os.environ if k.endswith(("_KEY", "_TOKEN", "_SECRET"))),
            data_db=os.environ.get("DATA_DB"), docs_dir=os.environ.get("DOCS_DIR"),
            has_path="PATH" in os.environ or "Path" in os.environ,
            names=sorted(os.environ),
        )

    return server


def healthy_server() -> MCPServer:
    server = MCPServer("healthy", log_level="ERROR")

    @server.tool()
    @tool
    def ping() -> dict[str, Any]:
        """Return this process id."""
        return reply(pid=os.getpid())

    return server


def run(name: str) -> None:
    configure_logging()
    if _state("fail_start").exists() and name == "flaky":
        print("[flaky] startup failed: simulated start failure", file=sys.stderr, flush=True)
        raise SystemExit(2)
    announce(name)
    (flaky_server() if name == "flaky" else healthy_server()).run("stdio")
