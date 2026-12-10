"""Strict schema contract tests (src/schema.py)."""
import json
import math

import pytest

from src.schema import (INTENTS, OUTPUT_FIELDS, SENTIMENTS, load_jsonl_strict, make_record, read_jsonl,
                        validate_record, write_jsonl)


def rec(**over):
    out = {"intent": "damaged_item", "sentiment": "negative", "order_id": "O7821", "product_name": "basmati rice",
           "city": "Lucknow", "amount_inr": 450}
    out.update(over.pop("output", {}))
    r = {"id": "x1", "input": "some message text", "output": out}
    r.update(over)
    return r


def test_valid_records_pass():
    assert validate_record(rec()) == []
    assert validate_record(rec(output={"amount_inr": 1299.5})) == []
    nulls = {k: None for k in ("order_id", "product_name", "city", "amount_inr")}
    assert validate_record(rec(output=nulls)) == []


@pytest.mark.parametrize("label", INTENTS)
def test_all_intents_allowed(label):
    assert validate_record(rec(output={"intent": label})) == []


@pytest.mark.parametrize("label", SENTIMENTS)
def test_all_sentiments_allowed(label):
    assert validate_record(rec(output={"sentiment": label})) == []


@pytest.mark.parametrize("bad", [
    {"intent": "late"}, {"intent": None}, {"intent": "Late_Delivery"}, {"sentiment": "mixed"}, {"sentiment": None},
    {"amount_inr": "450"}, {"amount_inr": True}, {"amount_inr": -5}, {"amount_inr": float("nan")},
    {"amount_inr": float("inf")}, {"order_id": ""}, {"city": "  Pune"}, {"product_name": 123}, {"order_id": 7821},
])
def test_invalid_output_values_rejected(bad):
    assert validate_record(rec(output=bad)), bad


def test_missing_and_extra_keys_rejected():
    r = rec()
    del r["output"]["city"]
    errs = validate_record(r)
    assert any("missing=['city']" in e for e in errs)
    r = rec()
    r["output"]["confidence"] = 0.9
    assert any("extra=['confidence']" in e for e in validate_record(r))
    r = rec()
    r["meta"] = {}
    assert any("extra=['meta']" in e for e in validate_record(r))
    r = rec()
    del r["id"]
    assert validate_record(r)


def test_top_level_types():
    assert validate_record([]) and validate_record("x")
    assert validate_record(rec(id=""))
    assert validate_record(rec(input=" "))
    assert validate_record(rec(input=5))
    assert validate_record({"id": "x", "input": "t", "output": "{}"})


def test_make_record_key_order():
    out = {k: None for k in reversed(OUTPUT_FIELDS)}
    out.update(intent="other", sentiment="neutral")
    r = make_record("a", "t", out)
    assert list(r) == ["id", "input", "output"] and list(r["output"]) == list(OUTPUT_FIELDS)


def test_jsonl_io_strict(tmp_path):
    p = tmp_path / "x.jsonl"
    rows = [rec(id="a", input="₹450 diye, saman nahi aaya"), rec(id="b")]
    assert write_jsonl(p, rows) == 2
    assert load_jsonl_strict(p)[0]["input"] == "₹450 diye, saman nahi aaya"
    raw = p.read_bytes()
    assert b"\r\n" not in raw and "₹".encode() in raw
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes("﻿".encode() + json.dumps(rec()).encode() + b"\n\n{not json}\n")
    got = list(read_jsonl(bad))
    assert got[0][2] is None and got[0][1]["id"] == "x1"         # BOM tolerated
    assert got[1][2] == "blank line" and "malformed JSON" in got[2][2]
    with pytest.raises(ValueError):
        load_jsonl_strict(bad)


def test_nan_not_written_as_valid_json():
    assert math.isnan(float("nan"))
    assert validate_record(rec(output={"amount_inr": float("nan")}))
