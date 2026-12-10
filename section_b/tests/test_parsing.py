import json

from src.parsing import parse_response, recover_json

G = {"intent": "late_delivery", "sentiment": "negative", "order_id": "123", "product_name": "Atta", "city": "Pune", "amount_inr": 450}


def test_valid():
    r = parse_response(json.dumps(G))
    assert r.json_valid and r.schema_valid and r.status == "schema_valid" and r.obj == G


def test_whitespace_ok():
    assert parse_response("  \n" + json.dumps(G) + "\n ").schema_valid


def test_empty():
    r = parse_response("")
    assert not r.json_valid and r.status == "empty" and r.obj is None


def test_malformed_and_truncated():
    assert parse_response('{"intent": "other"').status == "invalid_json"
    assert not parse_response("not json").json_valid


def test_not_object():
    r = parse_response("[1,2]")
    assert r.status == "json_not_object" and not r.json_valid


def test_missing_extra_key():
    d = dict(G); del d["city"]
    r = parse_response(json.dumps(d))
    assert r.json_valid and not r.schema_valid and r.status == "json_object_schema_invalid" and r.obj == d
    assert not parse_response(json.dumps({**G, "extra": 1})).schema_valid


def test_mistyped_and_bad_label():
    assert not parse_response(json.dumps({**G, "amount_inr": "450"})).schema_valid
    assert not parse_response(json.dumps({**G, "amount_inr": True})).schema_valid
    assert not parse_response(json.dumps({**G, "intent": "angry"})).schema_valid


def test_nan_and_duplicate_keys_rejected():
    assert not parse_response('{"intent": NaN}').json_valid
    dup = json.dumps(G)[:-1] + ', "city": "Delhi"}'
    assert not parse_response(dup).schema_valid


def test_nulls_valid():
    r = parse_response(json.dumps({**G, "order_id": None, "city": None, "product_name": None, "amount_inr": None}))
    assert r.schema_valid


def test_strict_does_not_repair_fence_but_recover_does():
    fenced = "```json\n" + json.dumps(G) + "\n```"
    assert not parse_response(fenced).json_valid
    r = recover_json(fenced)
    assert r.schema_valid and r.repair
    assert recover_json("Here: " + json.dumps(G) + " done").schema_valid
    assert not recover_json("nothing").json_valid
    assert recover_json(json.dumps(G)).repair is None
