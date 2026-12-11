"""Client manager for the three MCP servers (stdio, MCP SDK 2.x).

    async with McpClientManager(data_db=..., docs_dir=...) as mcp:
        specs = mcp.llm_tool_specs()                       # for the model, `as_of` hidden
        outcome = await mcp.call_tool("order_get", {"order_id": "O1"}, inject={"as_of": as_of})

Lifecycle
  * Each server is a subprocess started with the current interpreter
    (`sys.executable -m mcp_servers.<name>`), with the project root as working
    directory and only an allowlisted environment. The SDK adds a small
    platform allowlist (PATH, SYSTEMROOT and similar); LLM_API_KEY is never forwarded.
  * Each session lives in its own owner task, so a server can be stopped and
    restarted from any calling task (anyio requires enter and exit in one task).
  * On exit the SDK closes stdin, waits, then kills the process tree.

Retries (visible in `ToolOutcome.attempts`; there are no hidden ones)
  * At most `max_attempts` tries (default 2: one retry) per call.
  * Retried: timeouts, transport errors (server restarted first), and tool
    failures marked "[infrastructure]".
  * Not retried: successful responses, including not_found / ambiguous /
    invalid_input / needs_quantity / data_error, and argument-validation errors
    (the model should fix those).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from mcp import Client, StdioServerParameters, stdio_client
from mcp.shared.exceptions import MCPError

from mcp_servers._common import INFRASTRUCTURE_MARKER
from services.db import PROJECT_ROOT, db_path, docs_dir

SERVER_MODULES: dict[str, str] = {
    "helpdesk_kb": "mcp_servers.helpdesk_kb",
    "crm_db": "mcp_servers.crm_db",
    "refund_policy": "mcp_servers.refund_policy",
}
DEFAULT_HIDDEN_ARGS = ("as_of",)  # injected by the runtime, never chosen by the model
STDERR_TAIL_CHARS = 1500


class McpClientError(RuntimeError):
    """Base class for client manager failures."""


class ServerStartError(McpClientError):
    def __init__(self, server: str, reason: str, stderr_tail: str = "") -> None:
        detail = f"{reason}" + (f" | server stderr: {stderr_tail.strip()}" if stderr_tail.strip() else "")
        super().__init__(f"MCP server {server!r} failed to start: {detail}")
        self.server = server
        self.reason = reason
        self.stderr_tail = stderr_tail


@dataclass(frozen=True)
class ToolInfo:
    name: str
    server: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class Attempt:
    number: int
    status: str  # ok | timeout | transport_error | tool_error | invalid_arguments | server_unavailable
    latency_ms: float
    error: str | None = None


@dataclass
class ToolOutcome:
    """Everything Phase 3 needs to trace one tool call."""

    tool: str
    server: str | None
    arguments: dict[str, Any]  # as actually sent, including injected values
    ok: bool  # a successful protocol response with no tool error
    status: str  # the tool's own status ("ok", "not_found", ...) or the failure kind
    data: dict[str, Any] | None
    error: str | None
    attempts: list[Attempt] = field(default_factory=list)
    latency_ms: float = 0.0

    @property
    def retried(self) -> bool:
        return len(self.attempts) > 1


# --- one server process -----------------------------------------------------------

class _Server:
    """One MCP server subprocess and the session to it, owned by a single task."""

    def __init__(self, name: str, params: StdioServerParameters, stderr_path: Path) -> None:
        self.name = name
        self.params = params
        self.stderr_path = stderr_path
        self.client: Client | None = None
        self.generation = 0
        self.pids: list[int] = []  # every process started for this server, oldest first
        self._task: asyncio.Task[None] | None = None
        self._stop: asyncio.Event | None = None
        self._errlog: Any = None
        self.lock = asyncio.Lock()

    def stderr_tail(self) -> str:
        try:
            return self.stderr_path.read_text(encoding="utf-8", errors="replace")[-STDERR_TAIL_CHARS:]
        except OSError:
            return ""

    def pid(self) -> int | None:
        found = re.findall(r"ready pid=(\d+)", self.stderr_tail())
        return int(found[-1]) if found else None

    async def start(self, timeout: float) -> None:
        if self._errlog is None:
            self._errlog = open(self.stderr_path, "a", encoding="utf-8", errors="replace")
        ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._stop = asyncio.Event()
        self._task = asyncio.create_task(self._own(ready, self._stop), name=f"mcp-{self.name}")
        try:
            await asyncio.wait_for(asyncio.shield(ready), timeout)
        except BaseException as exc:
            await self.stop()
            if isinstance(exc, asyncio.CancelledError):
                raise
            reason = "timed out during startup" if isinstance(exc, (TimeoutError, asyncio.TimeoutError)) else (
                f"{type(exc).__name__}: {exc}")
            raise ServerStartError(self.name, reason, self.stderr_tail()) from None
        self.generation += 1
        if (pid := self.pid()) is not None:
            self.pids.append(pid)

    async def _own(self, ready: asyncio.Future[None], stop: asyncio.Event) -> None:
        try:
            async with Client(stdio_client(self.params, errlog=self._errlog)) as client:
                self.client = client
                ready.set_result(None)
                await stop.wait()
        except BaseException as exc:  # startup failure, or the server died while serving
            if not ready.done():
                ready.set_exception(exc if isinstance(exc, Exception) else RuntimeError(repr(exc)))
        finally:
            self.client = None

    async def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()
        task, self._task = self._task, None
        if task is not None:
            try:
                await asyncio.wait_for(task, timeout=15)
            except (TimeoutError, asyncio.TimeoutError):
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            except Exception:
                pass  # the session may already have failed; the process is gone either way
        self.client = None

    def close_log(self) -> None:
        if self._errlog is not None:
            self._errlog.close()
            self._errlog = None


# --- manager ----------------------------------------------------------------------

class McpClientManager:
    def __init__(
        self,
        data_db: str | Path | None = None,
        docs_dir_: str | Path | None = None,
        *,
        call_timeout: float = 30.0,
        startup_timeout: float = 30.0,
        max_attempts: int = 2,
        servers: Sequence[str] | None = None,
        modules: Mapping[str, str] | None = None,
        python: str | None = None,
    ) -> None:
        """data_db and docs_dir_ default to DATA_DB / DOCS_DIR, then to the bundled data.

        Paths are made absolute here and passed explicitly, so the working directory of
        the servers never matters. A path that does not exist is reported by the server
        at startup; it is never replaced by the bundled data.
        """
        self.data_db = Path(data_db or db_path()).resolve()
        self.docs_dir = Path(docs_dir_ or docs_dir()).resolve()
        self.call_timeout = call_timeout
        self.startup_timeout = startup_timeout
        self.max_attempts = max(1, max_attempts)
        self._modules = dict(modules or SERVER_MODULES)  # name -> module; tests substitute fakes
        self._names = list(servers or self._modules)
        self._python = python or sys.executable
        self._tmp: Path | None = None
        self._servers: dict[str, _Server] = {}
        self._tools: dict[str, ToolInfo] = {}
        self._pid_log: dict[str, list[int]] = {}  # kept after close()

    # lifecycle

    async def __aenter__(self) -> McpClientManager:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    async def start(self) -> None:
        """Start every server and discover tools. On any failure everything is stopped."""
        if self._servers:
            raise McpClientError("manager already started")
        self._tmp = Path(tempfile.mkdtemp(prefix="saathi-mcp-"))
        try:
            for name in self._names:
                server = _Server(name, self._params(name), self._tmp / f"{name}.stderr.log")
                self._servers[name] = server
                await server.start(self.startup_timeout)
            await self._discover()
        except BaseException:
            await self.close()
            raise

    def _params(self, name: str) -> StdioServerParameters:
        return StdioServerParameters(
            command=self._python,
            args=["-m", self._modules[name]],
            cwd=str(PROJECT_ROOT),
            # Allowlist: the two data locations plus UTF-8 settings. Nothing else is inherited
            # beyond the SDK's platform defaults, so LLM_API_KEY cannot reach a server.
            env={"DATA_DB": str(self.data_db), "DOCS_DIR": str(self.docs_dir),
                 "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
        )

    async def _discover(self) -> None:
        tools: dict[str, ToolInfo] = {}
        for name, server in self._servers.items():
            cursor: str | None = None
            while True:
                page = await server.client.list_tools(cursor=cursor)  # type: ignore[union-attr]
                for tool in page.tools:
                    if tool.name in tools:
                        raise McpClientError(f"tool {tool.name!r} is offered by both {tools[tool.name].server} and {name}")
                    tools[tool.name] = ToolInfo(tool.name, name, inspect.cleandoc(tool.description or ""), dict(tool.input_schema))
                cursor = getattr(page, "next_cursor", None)
                if not cursor:
                    break
        self._tools = tools

    async def close(self) -> None:
        """Stop every server (SDK escalation: close stdin, wait, kill the tree). Safe to call twice."""
        servers, self._servers = list(self._servers.values()), {}
        for server in servers:
            self._pid_log[server.name] = list(server.pids)
        await asyncio.gather(*(s.stop() for s in servers), return_exceptions=True)
        for server in servers:
            server.close_log()
        if self._tmp is not None:
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = None
        self._tools = {}

    # discovery

    @property
    def tools(self) -> dict[str, ToolInfo]:
        return dict(self._tools)

    def tool_server(self, tool_name: str) -> str | None:
        info = self._tools.get(tool_name)
        return info.server if info else None

    def stderr_tail(self, server: str) -> str:
        return self._servers[server].stderr_tail() if server in self._servers else ""

    def server_pids(self) -> dict[str, int | None]:
        """Current process id per server, as announced on its stderr."""
        return {name: s.pid() for name, s in self._servers.items()}

    def all_pids(self) -> dict[str, list[int]]:
        """Every process id started so far (restarts add entries). Used to verify cleanup."""
        return {**self._pid_log, **{name: list(s.pids) for name, s in self._servers.items()}}

    def llm_tool_specs(self, names: Iterable[str] | None = None,
                       hide: Sequence[str] = DEFAULT_HIDDEN_ARGS) -> list[dict[str, Any]]:
        """OpenAI-style function specs for the given tools, with `hide` arguments removed.

        $ref/$defs are inlined and titles dropped, so providers see a flat, plain schema.
        """
        wanted = list(names) if names is not None else list(self._tools)
        specs = []
        for name in wanted:
            info = self._tools[name]
            schema = _inline_refs(info.input_schema)
            schema["properties"] = {k: v for k, v in schema.get("properties", {}).items() if k not in hide}
            schema["required"] = [r for r in schema.get("required", []) if r not in hide]
            if not schema["required"]:
                schema.pop("required")
            specs.append({"type": "function", "function": {
                "name": info.name, "description": info.description, "parameters": schema}})
        return specs

    # calls

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None, *,
                        inject: dict[str, Any] | None = None) -> ToolOutcome:
        """Call a tool, with at most one retry. Never raises for tool or transport failures.

        `inject` values (such as as_of) overwrite model-supplied ones and are sent only to
        tools whose schema declares that argument.
        """
        info = self._tools.get(name)
        args = dict(arguments or {})
        if info is None:
            return ToolOutcome(name, None, args, False, "unknown_tool", None, f"no such tool: {name}")
        declared = info.input_schema.get("properties", {})
        for key, value in (inject or {}).items():
            if key in declared:
                args[key] = value

        outcome = ToolOutcome(name, info.server, args, False, "error", None, None)
        started = time.perf_counter()
        for number in range(1, self.max_attempts + 1):
            attempt_start = time.perf_counter()
            status, data, error, restart = await self._attempt(info.server, name, args)
            outcome.attempts.append(Attempt(number, status, _ms(attempt_start), error))
            if status == "ok":
                outcome.ok, outcome.data = True, data
                outcome.status = str((data or {}).get("status", "ok"))
                break
            outcome.status, outcome.error = status, error
            if status == "invalid_arguments" or number == self.max_attempts:
                break
            if restart:
                try:
                    await self._restart(info.server)
                except ServerStartError as exc:
                    outcome.attempts.append(Attempt(number + 1, "server_unavailable", 0.0, str(exc)))
                    outcome.status, outcome.error = "server_unavailable", str(exc)
                    break
        outcome.latency_ms = _ms(started)
        return outcome

    async def _attempt(self, server_name: str, tool: str, args: dict[str, Any]
                       ) -> tuple[str, dict[str, Any] | None, str | None, bool]:
        """One try. Returns (status, data, error, restart_server_before_retry)."""
        server = self._servers.get(server_name)
        if server is None:
            return "server_unavailable", None, "manager is closed", False
        if server.client is None:
            try:
                await self._restart(server_name)
            except ServerStartError as exc:
                return "server_unavailable", None, str(exc), False
        try:
            async with asyncio.timeout(self.call_timeout + 5):  # backstop for a wedged transport
                result = await server.client.call_tool(tool, args, read_timeout_seconds=self.call_timeout)  # type: ignore[union-attr]
        except (TimeoutError, asyncio.TimeoutError):
            return "timeout", None, f"no response within {self.call_timeout}s", True
        except MCPError as exc:
            kind = "timeout" if "timed out" in str(exc).lower() else "transport_error"
            return kind, None, str(exc), True
        except Exception as exc:  # broken pipe, closed stream, anyio errors
            return "transport_error", None, f"{type(exc).__name__}: {exc}", True

        text = "\n".join(getattr(block, "text", "") for block in result.content)
        if result.is_error:
            if INFRASTRUCTURE_MARKER in text:
                return "tool_error", None, text, False  # server-side failure: retry in place
            return "invalid_arguments", None, text, False  # e.g. schema validation: do not retry
        return "ok", _normalize(result.structured_content, text), None, False

    async def _restart(self, server_name: str) -> None:
        """Restart one server. Other servers are untouched. Concurrent callers restart it once."""
        server = self._servers[server_name]
        seen = server.generation
        async with server.lock:
            if server.generation != seen and server.client is not None:
                return  # someone else already restarted it
            await server.stop()
            await server.start(self.startup_timeout)


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 1)


def _normalize(structured: dict[str, Any] | None, text: str) -> dict[str, Any]:
    if isinstance(structured, dict):
        return structured
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except ValueError:
        return {"text": text}


def _inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve local $ref against $defs and drop titles, recursively."""
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].rsplit("/", 1)[-1]])
            return {k: walk(v) for k, v in node.items() if k not in ("$defs", "title")}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)
