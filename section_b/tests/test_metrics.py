import json
import math

from evaluation.metrics import MISSING, compute_metrics, field_correct, grounded
from src.parsing import parse_response


def rec(intent="other", sent="neutral", oid=None, prod=None, city=None, amt=None):
    return {"intent": intent, "sentiment": sent, "order_id": oid, "product_name": prod, "city": city, "amount_inr": amt}


def P(d):
    return parse_response(json.dumps(d) if not isinstance(d, str) else d)


def test_field_correct_rules():
    assert field_correct("amount_inr", 450, 450.0)
    assert not field_correct("amount_inr", True, 1)
    assert not field_correct("amount_inr", "450", 450)
    assert field_correct("city", None, None)
    assert not field_correct("city", None, "Pune") and not field_correct("city", "Pune", None)
    assert not field_correct("city", "pune", "Pune") and field_correct("city", " PUNE ", "Pune", "normalized")
    assert not field_correct("city", MISSING, None)
    assert field_correct("amount_inr", 450.0000001, 450, "normalized") and not field_correct("amount_inr", 450.0000001, 450)
    assert not field_correct("amount_inr", math.inf, 450)


def test_hand_computed_example():
    golds = [rec("late_delivery", "negative", "1", "Atta", "Pune", 100),
             rec("refund_status", "neutral", None, None, None, None),
             rec("other", "positive", "2", None, "Delhi", 50),
             rec("other", "neutral")]
    preds = [P(golds[0]),                                        # perfect
             P({**golds[1], "city": "Pune"}),                    # false value on gold-null: FP=1
             P({**golds[2], "city": "delhi", "amount_inr": None}),  # strict: city wrong (FP+FN), amount false-null (FN)
             P("garbage")]                                       # invalid JSON -> everything wrong, no FP
    m = compute_metrics(golds, preds)
    assert m["n_records"] == 4
    assert m["valid_json_rate"] == 3 / 4 and m["schema_valid_rate"] == 3 / 4
    assert m["exact_match"] == 1 / 4
    pf = m["per_field"]
    assert (pf["city"]["tp"], pf["city"]["fp"], pf["city"]["fn"]) == (1, 2, 1)
    # city: rec0 TP; rec1 FP (gold null); rec2 FP+FN (case); rec3 gold null + unparsable -> wrong but neither FP nor FN
    assert (pf["amount_inr"]["tp"], pf["amount_inr"]["fp"], pf["amount_inr"]["fn"]) == (1, 0, 1)
    assert pf["amount_inr"]["accuracy"] == 2 / 4  # rec0 ok, rec1 null==null ok, rec2 wrong, rec3 missing wrong
    assert pf["intent"]["accuracy"] == 3 / 4
    tp = sum(d["tp"] for d in pf.values()); fp = sum(d["fp"] for d in pf.values()); fn = sum(d["fn"] for d in pf.values())
    assert m["field_f1_micro"] == 2 * tp / (2 * tp + fp + fn)
    # normalized view recovers the case-only city error
    mn = compute_metrics(golds, preds, mode="normalized")
    assert mn["per_field"]["city"]["tp"] == 2 and mn["exact_match"] == 1 / 4  # rec2 still wrong (amount)


def test_perfect_and_empty():
    g = [rec("other", "neutral", "9", "X", "Y", 1)]
    m = compute_metrics(g, [P(g[0])])
    assert m["field_f1_micro"] == 1 and m["exact_match"] == 1 and m["intent_macro_f1"] == 1
    e = compute_metrics([], [])
    assert e["n_records"] == 0 and e["exact_match"] is None and e["valid_json_rate"] is None


def test_all_failed_denominator_not_dropped():
    g = [rec("other", "neutral", "9", "X", "Y", 1)] * 3
    m = compute_metrics(g, [P("x")] * 3)
    assert m["n_records"] == 3 and m["valid_json_rate"] == 0 and m["exact_match"] == 0 and m["field_f1_micro"] == 0
    assert m["intent_macro_f1"] == 0 and m["confusion"]["intent"]["matrix"]["other"]["<invalid_or_missing>"] == 3


def test_extra_key_not_exact_but_fields_correct():
    g = rec("other", "neutral")
    m = compute_metrics([g], [P({**g, "x": 1})])
    assert m["exact_match"] == 0 and m["fields_all_correct_rate"] == 1 and m["schema_valid_rate"] == 0 and m["valid_json_rate"] == 1


def test_macro_f1_hand_computed():
    golds = [rec("other", "neutral"), rec("other", "neutral"), rec("late_delivery", "negative"), rec("late_delivery", "negative")]
    preds = [P(golds[0]), P({**golds[1], "intent": "late_delivery"}), P(golds[2]), P(golds[3])]
    m = compute_metrics(golds, preds)
    # other: tp1 fn1 fp0 -> f1 2/3 ; late: tp2 fp1 fn0 -> f1 0.8 ; macro over labels with support
    assert abs(m["intent_macro_f1"] - (2 / 3 + 0.8) / 2) < 1e-12
    assert m["confusion"]["intent"]["matrix"]["other"]["late_delivery"] == 1


def test_null_vs_nonnull_and_language():
    golds = [rec(city="Pune"), rec(), rec(city="Pune")]
    preds = [P(golds[0]), P({**golds[1], "city": "Goa"}), P({**golds[2], "city": None})]
    m = compute_metrics(golds, preds, languages=["english", "hinglish", "hinglish"])
    c = m["null_vs_nonnull"]["city"]
    assert c["gold_null"] == 1 and c["gold_null_false_value"] == 1 and c["gold_nonnull"] == 2 and c["gold_nonnull_false_null"] == 1
    assert m["by_language"]["english"]["n_records"] == 1 and m["by_language"]["hinglish"]["n_records"] == 2
    assert m["by_language"]["english"]["exact_match"] == 1


def test_grounding_diagnostic():
    assert grounded("amount_inr", 1500, "paid 1,500 rs") and grounded("amount_inr", 2000, "2k kata")
    assert not grounded("amount_inr", 999, "paid 100")
    assert grounded("city", "Pune", "deliver to pune pls") and not grounded("city", "Goa", "deliver to pune")
    assert grounded("order_id", "123", "order #123")


def test_length_mismatch_raises():
    import pytest
    with pytest.raises(ValueError):
        compute_metrics([rec()], [])
