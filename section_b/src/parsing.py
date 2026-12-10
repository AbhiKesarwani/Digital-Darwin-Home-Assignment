"""Strict parsing of raw model text into the extraction schema. Nothing is repaired unless explicitly asked.

Three-way distinction (EVALUATION_SPEC §4):
  * json_valid   : the whole raw text (surrounding whitespace allowed) parses as a JSON *object*.
  * schema_valid : json_valid AND exactly the six keys AND every value passes src.schema.ExtractionOutput (strict).
  * neither      : invalid / incomplete prediction (status says why).
`parse_response` is strict: markdown fences, prose around the object, trailing text, NaN/Infinity, duplicate keys are
NOT accepted as valid. `recover_json` is a separate, clearly-labelled helper for the "recovered" secondary view.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from src.schema import OUTPUT_FIELDS, ExtractionOutput, format_errors

STATUS_SCHEMA_VALID = "schema_valid"
STATUS_SCHEMA_INVALID = "json_object_schema_invalid"
STATUS_NOT_OBJECT = "json_not_object"
STATUS_INVALID_JSON = "invalid_json"
STATUS_EMPTY = "empty"
ALL_STATUSES = (STATUS_SCHEMA_VALID, STATUS_SCHEMA_INVALID, STATUS_NOT_OBJECT, STATUS_INVALID_JSON, STATUS_EMPTY)


class _Reject(ValueError):
    pass


def _no_constants(name: str):  # json.loads would accept NaN / Infinity, which are not JSON
    raise _Reject(f"non-standard constant {name}")


def _pairs(pairs: list[tuple[str, Any]]) -> dict:
    keys = [k for k, _ in pairs]
    d = dict(pairs)
    if len(keys) != len(d):
        d["__duplicate_keys__"] = sorted({k for k in keys if keys.count(k) > 1})
    return d


@dataclass
class ParseResult:
    raw: str
    status: str
    json_valid: bool
    schema_valid: bool
    obj: dict | None = None          # parsed JSON object exactly as emitted (may be schema-invalid)
    output: dict | None = None       # canonical six-key dict, only when schema_valid
    errors: list[str] = field(default_factory=list)
    repair: str | None = None        # set only by recovered parsing (None => strict)

    def to_json(self) -> dict:
        return {"status": self.status, "json_valid": self.json_valid, "schema_valid": self.schema_valid,
                "output": self.output, "parsed_object": self.obj, "errors": self.errors, "repair": self.repair}


def parse_response(raw: str | None, repair: str | None = None) -> ParseResult:
    """Strict parse. `raw` is kept verbatim on the result (never modified)."""
    text = "" if raw is None else raw
    if not text.strip():
        return ParseResult(text, STATUS_EMPTY, False, False, errors=["empty generation"], repair=repair)
    try:
        val = json.loads(text.strip(), object_pairs_hook=_pairs, parse_constant=_no_constants)
    except (json.JSONDecodeError, _Reject, RecursionError) as e:
        msg = e.msg if isinstance(e, json.JSONDecodeError) else str(e)
        return ParseResult(text, STATUS_INVALID_JSON, False, False, errors=[f"invalid JSON: {msg}"], repair=repair)
    if not isinstance(val, dict):
        return ParseResult(text, STATUS_NOT_OBJECT, False, False, errors=[f"JSON is {type(val).__name__}, not an object"],
                           repair=repair)
    dups = val.pop("__duplicate_keys__", None)
    errors: list[str] = []
    if dups:
        errors.append(f"duplicate keys: {dups}")
    keys = set(val)
    missing, extra = [k for k in OUTPUT_FIELDS if k not in keys], sorted(keys - set(OUTPUT_FIELDS))
    if missing:
        errors.append(f"missing keys: {missing}")
    if extra:
        errors.append(f"extra keys: {extra}")
    out = None
    if not (dups or missing or extra):
        try:
            out = ExtractionOutput.model_validate(val).model_dump()
        except ValidationError as e:
            errors.extend(format_errors(e))
    if errors:
        return ParseResult(text, STATUS_SCHEMA_INVALID, True, False, obj=val, errors=errors, repair=repair)
    return ParseResult(text, STATUS_SCHEMA_VALID, True, True, obj=val, output=out, repair=repair)


_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)


def recover_json(raw: str | None) -> ParseResult:
    """SECONDARY VIEW ONLY. Extract the first JSON object from fenced / prose-wrapped text and parse it strictly.

    Returned results carry `repair` describing what was done, so they can never be mistaken for strict-valid output.
    If the strict parse already succeeds nothing is repaired (repair=None).
    """
    strict = parse_response(raw)
    if strict.json_valid:
        return strict
    text = "" if raw is None else raw
    m = _FENCE.search(text)
    if m:
        cand = parse_response(m.group(1), repair="markdown_fence_removed")
        if cand.json_valid:
            return cand
    start = text.find("{")
    if start >= 0:
        try:
            _, end = json.JSONDecoder(object_pairs_hook=_pairs, parse_constant=_no_constants).raw_decode(text[start:])
            cand = parse_response(text[start:start + end], repair="surrounding_text_removed")
            if cand.json_valid:
                return cand
        except (json.JSONDecodeError, _Reject, RecursionError):
            pass
    return strict
