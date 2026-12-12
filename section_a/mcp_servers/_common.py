"""Shared helpers for the three MCP servers.

Result envelope
---------------
Every tool returns a JSON object with a `status`:

  ok               the answer is in the other fields
  not_found        the record or article does not exist (a normal outcome)
  ambiguous        more than one record matches; `candidates` lists them
  invalid_input    the arguments are unusable; `code` and `message` say why
  needs_quantity   a claimed line has several units and no stated count
  data_error       stored data is inconsistent; the caller should abstain

These are successful protocol responses and are never retried. A failure of the
tool itself (database unreadable, unexpected bug) raises ToolError with the
marker "[infrastructure]"; MCP then reports `is_error=True`, which the client
manager treats as retryable.

Money is serialized as a string with two decimals ("77.50"), never a float.
Stdout belongs to the MCP protocol; diagnostics go to stderr.
"""

import functools
import logging
import os
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

from mcp.server.mcpserver.exceptions import ToolError

from services.db import db_path
from services.policy import ClaimError, PolicyDataError, money, parse_timestamp

INFRASTRUCTURE_MARKER = "[infrastructure]"
MAX_ID_LENGTH = 64

log = logging.getLogger("saathi.mcp")


class InputError(ValueError):
    """The caller supplied an unusable argument."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def reply(status: str = "ok", **fields: Any) -> dict[str, Any]:
    return {"status": status, **fields}


REFUND_RECORDS_NOTE = ("Refund records are order-level amounts. They do not say which items were refunded, so do not "
                       "infer that any particular product was refunded from an amount.")


def amount(value: Decimal) -> str:
    """Money as an exact two-decimal string."""
    return f"{money(value):.2f}"


def iso(moment: datetime | None) -> str | None:
    return moment.isoformat(timespec="seconds") if moment else None


def clean_id(value: Any, field: str) -> str:
    """A non-empty identifier of reasonable length without control characters."""
    if not isinstance(value, str) or not value.strip():
        raise InputError("missing_argument", f"{field} must be a non-empty string")
    text = value.strip()
    if len(text) > MAX_ID_LENGTH or any(ord(ch) < 32 for ch in text):
        raise InputError("invalid_argument", f"{field} is not a valid identifier")
    return text


def parse_as_of(value: Any) -> datetime:
    """The case timestamp. Required: the runtime supplies it, tools never read the clock."""
    if not isinstance(value, str) or not value.strip():
        raise InputError("missing_as_of", "as_of is required (ISO 8601, for example 2026-12-01T10:00:00+05:30)")
    try:
        return parse_timestamp(value)
    except ValueError as exc:
        raise InputError("invalid_as_of", f"as_of is not a valid ISO 8601 timestamp: {value!r}") from exc


def bounded(value: Any, field: str, default: int, maximum: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InputError("invalid_argument", f"{field} must be a positive integer")
    return min(value, maximum)


def tool(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Map expected failures to result statuses and unexpected ones to ToolError.

    Keeps the wrapped signature and annotations so MCP builds the tool schema
    from the original function.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return fn(*args, **kwargs)
        except InputError as exc:
            return reply("invalid_input", code=exc.code, message=str(exc))
        except ClaimError as exc:
            if exc.code == "quantity_required":
                return reply("needs_quantity", code=exc.code, sku=exc.sku,
                             message=f"{exc.sku} has more than one unit; ask how many are affected")
            return reply("invalid_input", code=exc.code, sku=exc.sku, message=f"claim rejected: {exc}")
        except (PolicyDataError, ValueError, ArithmeticError) as exc:
            log.warning("data error in %s: %s", fn.__name__, exc)
            return reply("data_error", code="inconsistent_data", message=str(exc))
        except Exception as exc:  # database or file failure, or a bug: retryable, never swallowed
            log.exception("infrastructure failure in %s", fn.__name__)
            raise ToolError(f"{INFRASTRUCTURE_MARKER} {type(exc).__name__}: {exc}") from exc

    return wrapper


def configure_logging() -> None:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(name)s %(levelname)s %(message)s")


def fail_startup(server: str, message: str) -> None:
    """Exit non-zero with a clear message on stderr. Explicit paths never fall back."""
    print(f"[{server}] startup failed: {message}", file=sys.stderr, flush=True)
    raise SystemExit(2)


def require_database(server: str) -> Path:
    """The configured DATA_DB must exist; it is never created or replaced."""
    path = db_path().resolve()
    if not path.is_file():
        fail_startup(server, f"DATA_DB does not exist: {path}")
    return path


def announce(server: str, **details: Any) -> None:
    """One diagnostic line on stderr once the server is ready."""
    extra = " ".join(f"{key}={value}" for key, value in details.items())
    print(f"[{server}] ready pid={os.getpid()} {extra}", file=sys.stderr, flush=True)
