"""Per-case JSONL trace with the assignment's fields and events only.

Each line: step, agent, event, tool, args, status, latency_ms.
Events: plan, delegate, tool_call, tool_result, final, error.
LLM request counts are recorded inside `args` (llm_requests_used, and the full
request log on the final event); no extra event type is introduced.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EVENTS = ("plan", "delegate", "tool_call", "tool_result", "final", "error")
FIELDS = ("step", "agent", "event", "tool", "args", "status", "latency_ms")
_SECRET_KEYS = {"api_key", "authorization", "llm_api_key"}


class Trace:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def add(self, agent: str, event: str, *, tool: str | None = None, args: Any = None,
            status: str = "ok", latency_ms: float = 0.0) -> dict[str, Any]:
        if event not in EVENTS:
            raise ValueError(f"unknown trace event {event!r}")
        line = {"step": len(self.events) + 1, "agent": agent, "event": event, "tool": tool,
                "args": _scrub(args if args is not None else {}), "status": status,
                "latency_ms": round(float(latency_ms), 1)}
        self.events.append(line)
        return line

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            for line in self.events:
                handle.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")


def _scrub(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: ("[redacted]" if k.lower() in _SECRET_KEYS else _scrub(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    return value
