"""Input validation and the exact output contract of the assignment."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from services.policy import IST, parse_timestamp

CATEGORIES = ("late_delivery", "damaged_item", "missing_item", "wrong_item", "refund_status", "other")
PRIORITIES = ("P1", "P2", "P3")
STATUSES = ("answered", "abstained", "needs_clarification")
MAX_REPLY_WORDS = 100
RESULT_KEYS = ("case_id", "status", "final_answer", "citations")
ANSWER_KEYS = ("category", "priority", "refund_eligible", "refund_amount_inr", "kb_article_ids", "reply_draft")
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")


class InputError(ValueError):
    """An input line cannot be processed as a case."""


@dataclass(frozen=True)
class CaseInput:
    case_id: str
    text: str
    as_of: datetime
    as_of_source: str  # "input" or "now" (only when as_of is missing)


def parse_case(record: Any, now: datetime | None = None) -> CaseInput:
    """Validate one input record. as_of is resolved once, here.

    A missing as_of means the current time; an as_of that is present but invalid is an
    error, never silently replaced by the clock.
    """
    if not isinstance(record, dict):
        raise InputError("record is not a JSON object")
    case_id = record.get("case_id")
    if not isinstance(case_id, str) or not case_id.strip():
        raise InputError("case_id is missing or not a string")
    body = record.get("input")
    if not isinstance(body, dict):
        raise InputError("input is missing or not an object")
    text = body.get("text")
    if not isinstance(text, str) or not text.strip():
        raise InputError("input.text is missing or empty")
    raw = body.get("as_of")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return CaseInput(case_id, text, now or datetime.now(IST), "now")
    if not isinstance(raw, str):
        raise InputError("input.as_of is not a string")
    try:
        return CaseInput(case_id, text, parse_timestamp(raw), "input")
    except ValueError as exc:
        raise InputError(f"input.as_of is not ISO 8601: {raw!r}") from exc


def trace_filename(case_id: str) -> str:
    """A file name that cannot leave the traces folder.

    Safe IDs are used as they are; anything else is reduced to safe characters plus a
    short hash, so different unsafe IDs never collide.
    """
    if _SAFE_NAME.fullmatch(case_id) and case_id not in {".", ".."}:
        return f"{case_id}.jsonl"
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", case_id).strip("._")[:60] or "case"
    digest = hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:10]
    return f"{stem}-{digest}.jsonl"


def word_count(text: str) -> int:
    return len(text.split())


def to_number(amount: Decimal | None) -> float | int | None:
    """JSON number for a two-decimal amount (whole rupees as int, else float)."""
    if amount is None:
        return None
    value = amount.quantize(Decimal("0.01"))
    return int(value) if value == value.to_integral_value() else float(value)


def build_result(case_id: str, status: str, *, category: str, priority: str, refund_eligible: bool,
                 refund_amount: Decimal | None, kb_article_ids: list[str], reply_draft: str,
                 citations: list[str]) -> dict[str, Any]:
    result = {
        "case_id": case_id,
        "status": status,
        "final_answer": {
            "category": category,
            "priority": priority,
            "refund_eligible": refund_eligible,
            "refund_amount_inr": to_number(refund_amount),
            "kb_article_ids": list(kb_article_ids),
            "reply_draft": reply_draft,
        },
        "citations": list(citations),
    }
    validate_result(result)
    return result


def validate_result(result: dict[str, Any]) -> None:
    """Raise ValueError unless `result` matches the assignment's output schema exactly."""
    if tuple(result) != RESULT_KEYS:
        raise ValueError(f"result keys {tuple(result)} != {RESULT_KEYS}")
    answer = result["final_answer"]
    if not isinstance(answer, dict) or tuple(answer) != ANSWER_KEYS:
        raise ValueError("final_answer keys are wrong")
    if result["status"] not in STATUSES:
        raise ValueError(f"bad status {result['status']!r}")
    if answer["category"] not in CATEGORIES or answer["priority"] not in PRIORITIES:
        raise ValueError("bad category or priority")
    if not isinstance(answer["refund_eligible"], bool):
        raise ValueError("refund_eligible must be a boolean")
    amount = answer["refund_amount_inr"]
    if amount is not None and (isinstance(amount, bool) or not isinstance(amount, (int, float))):
        raise ValueError("refund_amount_inr must be a number or null")
    if not isinstance(answer["kb_article_ids"], list) or not isinstance(result["citations"], list):
        raise ValueError("kb_article_ids and citations must be lists")
    if not isinstance(answer["reply_draft"], str) or not answer["reply_draft"].strip():
        raise ValueError("reply_draft must be a non-empty string")
    if word_count(answer["reply_draft"]) > MAX_REPLY_WORDS:
        raise ValueError("reply_draft exceeds 100 words")
