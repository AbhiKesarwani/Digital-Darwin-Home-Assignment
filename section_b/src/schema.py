"""Assignment data contract: labels, strict record models and UTF-8 JSONL I/O.

Single source of truth for the output schema. Used by dataset tooling now and by training/eval/predict later.
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictFloat, StrictInt, StrictStr, ValidationError, field_validator

INTENTS: tuple[str, ...] = ("late_delivery", "missing_item", "damaged_item", "wrong_item", "refund_status",
                            "payment_issue", "cancel_order", "other")
SENTIMENTS: tuple[str, ...] = ("positive", "neutral", "negative")
OUTPUT_FIELDS: tuple[str, ...] = ("intent", "sentiment", "order_id", "product_name", "city", "amount_inr")
ENTITY_FIELDS: tuple[str, ...] = ("order_id", "product_name", "city", "amount_inr")
RECORD_KEYS: tuple[str, ...] = ("id", "input", "output")
SPLITS: tuple[str, ...] = ("train", "validation", "test")

Intent = Literal[INTENTS]  # type: ignore[valid-type]
Sentiment = Literal[SENTIMENTS]  # type: ignore[valid-type]


class ExtractionOutput(BaseModel):
    """Exactly six keys; every key REQUIRED (null allowed for entities only); no coercion."""
    model_config = ConfigDict(extra="forbid", strict=True)

    intent: Intent
    sentiment: Sentiment
    order_id: StrictStr | None
    product_name: StrictStr | None
    city: StrictStr | None
    amount_inr: StrictInt | StrictFloat | None

    @field_validator("order_id", "product_name", "city")
    @classmethod
    def _non_blank(cls, v: str | None) -> str | None:
        if v is not None and (not v.strip() or v != v.strip()):
            raise ValueError("must be a trimmed non-empty string (use null for absent information)")
        return v

    @field_validator("amount_inr")
    @classmethod
    def _finite_amount(cls, v: float | int | None) -> float | int | None:
        if v is None:
            return v
        if not math.isfinite(v):
            raise ValueError("amount_inr must be finite")
        if v < 0:
            raise ValueError("amount_inr must be >= 0")
        return v


class DatasetRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: StrictStr
    input: StrictStr
    output: ExtractionOutput

    @field_validator("id", "input")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must be non-empty")
        return v


def format_errors(err: ValidationError) -> list[str]:
    out = []
    for e in err.errors():
        loc = ".".join(str(x) for x in e["loc"]) or "<record>"
        out.append(f"{loc}: {e['msg']} (got {e.get('input')!r})"[:300])
    return out


def validate_record(obj: Any) -> list[str]:
    """Return human-readable schema errors ([] if valid). Never coerces types."""
    if not isinstance(obj, dict):
        return [f"<record>: expected a JSON object, got {type(obj).__name__}"]
    errs: list[str] = []
    # explicit key check gives clearer messages than the model alone
    keys = set(obj)
    if keys != set(RECORD_KEYS):
        missing, extra = sorted(set(RECORD_KEYS) - keys), sorted(keys - set(RECORD_KEYS))
        errs.append(f"<record>: keys must be exactly {list(RECORD_KEYS)}; missing={missing} extra={extra}")
    out = obj.get("output")
    if isinstance(out, dict) and set(out) != set(OUTPUT_FIELDS):
        missing, extra = sorted(set(OUTPUT_FIELDS) - set(out)), sorted(set(out) - set(OUTPUT_FIELDS))
        errs.append(f"output: keys must be exactly {list(OUTPUT_FIELDS)}; missing={missing} extra={extra}")
    try:
        DatasetRecord.model_validate(obj)
    except ValidationError as e:
        errs.extend(format_errors(e))
    return errs


def make_record(rec_id: str, text: str, output: dict) -> dict:
    """Canonical key order for written records."""
    return {"id": rec_id, "input": text, "output": {k: output[k] for k in OUTPUT_FIELDS}}


def read_jsonl(path: str | Path) -> Iterator[tuple[int, Any, str | None]]:
    """Yield (line_no, obj_or_None, error_or_None). Strict: blank lines and malformed JSON are reported, not skipped."""
    with open(path, encoding="utf-8-sig") as f:  # tolerate a UTF-8 BOM on the first line
        for i, line in enumerate(f, 1):
            raw = line.rstrip("\r\n")
            if not raw.strip():
                yield i, None, "blank line"
                continue
            try:
                yield i, json.loads(raw), None
            except json.JSONDecodeError as e:
                yield i, None, f"malformed JSON: {e.msg} at column {e.colno}"


def load_jsonl_strict(path: str | Path) -> list[Any]:
    rows, errs = [], []
    for ln, obj, err in read_jsonl(path):
        if err:
            errs.append(f"{path}:{ln}: {err}")
        else:
            rows.append(obj)
    if errs:
        raise ValueError("\n".join(errs[:20]))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n
