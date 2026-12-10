"""Metrics for the six-field extraction task. Pure Python, deterministic, no model needed.

DEFINITIONS (authoritative copy: docs/EVALUATION_SPEC.md §4)
Denominator: ALWAYS N = all evaluated records. Nothing is excluded for malformed output.

Per record the prediction is a ParseResult (src/parsing.py). Field values come from the parsed JSON object, even when it is
not fully schema-valid; if the raw text was not a JSON object every field is MISSING.
MISSING (key absent / unparsable) never equals anything, not even a null gold -> counted wrong for accuracy; it is not a
"predicted value", so it adds no false positive.

Field equality
  strict      : strings exactly equal (case, spacing, Unicode form); amount_inr numerically equal (450 == 450.0) and not a
                bool/str; null == null is correct.
  normalized  : strings compared after NFKC + strip + collapse whitespace + casefold; amount within 1e-6.
                (SECONDARY view; never replaces the strict headline.)
Per-field counts (non-null gold g, non-null predicted value p):
  TP = g and correct;  FP = p and not correct (wrong value, wrong type, or value where gold is null);  FN = g and not correct.
  null gold + null prediction = correct (true negative; no TP/FP/FN).
Field F1 (headline)   = micro-F1 over TP/FP/FN summed across all six fields and all records. Also: macro over fields, per field.
Exact match (strict)   = prediction is schema-valid AND all six fields strictly equal gold (extra keys => schema-invalid => not exact).
fields_all_correct     = all six fields equal gold, ignoring extra keys / schema errors (diagnostic).
Valid JSON rate        = raw text (whitespace trimmed) parses as a JSON OBJECT. Schema validity = additionally exactly six keys with valid types/labels.
Intent / sentiment macro-F1 = mean over gold labels with support>0 of per-label F1 (precision/recall from the confusion matrix);
  an out-of-set / missing prediction is column "<invalid_or_missing>" (lowers recall, adds no precision error).
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any, Sequence

from src.parsing import ParseResult
from src.schema import ENTITY_FIELDS, INTENTS, OUTPUT_FIELDS, SENTIMENTS

MISSING = object()
INVALID_COL = "<invalid_or_missing>"
AMOUNT_TOL = 1e-6


def norm_str(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip().casefold()


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def field_correct(field: str, pred: Any, gold: Any, mode: str = "strict") -> bool:
    if pred is MISSING:
        return False
    if gold is None:
        return pred is None
    if pred is None:
        return False
    if field == "amount_inr":
        if not (_is_num(pred) and _is_num(gold)) or not math.isfinite(pred):
            return False
        return pred == gold if mode == "strict" else abs(pred - gold) <= AMOUNT_TOL
    if not isinstance(pred, str) or not isinstance(gold, str):
        return False
    return pred == gold if mode == "strict" else norm_str(pred) == norm_str(gold)


def pred_value(res: ParseResult, field: str) -> Any:
    if res.obj is None:
        return MISSING
    return res.obj.get(field, MISSING)


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}


def _canon_label(v: Any, labels: Sequence[str], mode: str) -> str:
    if v is MISSING or not isinstance(v, str):
        return INVALID_COL
    if v in labels:
        return v
    if mode != "strict":
        by = {norm_str(x): x for x in labels}
        return by.get(norm_str(v), INVALID_COL)
    return INVALID_COL


def confusion(golds: list[Any], preds: list[Any], labels: Sequence[str], mode: str) -> dict:
    m = {g: {**{lab: 0 for lab in labels}, INVALID_COL: 0} for g in labels}
    for g, p in zip(golds, preds):
        m[g][_canon_label(p, labels, mode)] += 1
    per, f1s = {}, []
    for lab in labels:
        tp = m[lab][lab]
        fn = sum(m[lab].values()) - tp
        fp = sum(m[g][lab] for g in labels if g != lab)
        d = _prf(tp, fp, fn)
        d["support"] = tp + fn
        d["f1_for_macro"] = (d["f1"] or 0.0) if d["support"] else None
        per[lab] = d
        if d["support"]:
            f1s.append(d["f1_for_macro"])
    n = sum(sum(r.values()) for r in m.values())
    return {"labels": list(labels), "matrix": m, "per_label": per, "accuracy": (sum(m[x][x] for x in labels) / n) if n else None,
            "macro_f1": (sum(f1s) / len(f1s)) if f1s else None}


_NUM = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(k|lakh|lac)?\b", re.I)


def grounded(field: str, value: Any, text: str) -> bool:
    """Diagnostic only: is a predicted entity supported by the input text (hallucination check)?"""
    if value is None or value is MISSING:
        return True
    if field == "amount_inr":
        if not _is_num(value):
            return False
        for m in _NUM.finditer(text):
            try:
                x = float(m.group(1).replace(",", ""))
            except ValueError:
                continue
            mult = {"k": 1e3, "lakh": 1e5, "lac": 1e5}.get((m.group(2) or "").lower(), 1)
            if abs(x * mult - value) <= AMOUNT_TOL:
                return True
        return False
    if not isinstance(value, str):
        return False
    return norm_str(value.lstrip("#")) in norm_str(text)


def _rate(n: int, d: int) -> float | None:
    return n / d if d else None


def compute_metrics(golds: list[dict], preds: list[ParseResult], inputs: list[str] | None = None,
                    languages: list[str | None] | None = None, mode: str = "strict") -> dict:
    """All metrics for one view. `golds` = gold output dicts, `preds` = ParseResults in the same order."""
    if len(golds) != len(preds):
        raise ValueError(f"gold/prediction length mismatch: {len(golds)} vs {len(preds)}")
    if mode not in ("strict", "normalized"):
        raise ValueError(mode)
    n = len(golds)
    inputs = inputs if inputs is not None else [""] * n
    res: dict[str, Any] = {"mode": mode, "n_records": n}
    json_valid = sum(p.json_valid for p in preds)
    schema_valid = sum(p.schema_valid for p in preds)
    correct = {f: [field_correct(f, pred_value(p, f), g[f], mode) for g, p in zip(golds, preds)] for f in OUTPUT_FIELDS}
    all_fields = [all(correct[f][i] for f in OUTPUT_FIELDS) for i in range(n)]
    exact = sum(p.schema_valid and a for p, a in zip(preds, all_fields)) if mode == "strict" else sum(all_fields)
    # NOTE: in normalized view exact match = all fields correct after normalization (schema ignored); strict requires schema.
    res["valid_json_rate"] = _rate(json_valid, n)
    res["schema_valid_rate"] = _rate(schema_valid, n)
    res["exact_match"] = _rate(exact, n)
    res["fields_all_correct_rate"] = _rate(sum(all_fields), n)
    res["counts"] = {"json_valid": json_valid, "schema_valid": schema_valid, "exact_match": exact,
                     "fields_all_correct": sum(all_fields),
                     "status": dict(Counter(p.status for p in preds))}
    per_field, T = {}, [0, 0, 0]
    for f in OUTPUT_FIELDS:
        tp = fp = fn = 0
        for g, p, ok in zip(golds, preds, correct[f]):
            pv = pred_value(p, f)
            pnn = pv is not MISSING and pv is not None
            tp += (g[f] is not None) and ok
            fp += pnn and not ok
            fn += (g[f] is not None) and not ok
        d = _prf(tp, fp, fn)
        d["accuracy"] = _rate(sum(correct[f]), n)
        per_field[f] = d
        T[0] += tp; T[1] += fp; T[2] += fn
    micro = _prf(*T)
    f1s = [d["f1"] for d in per_field.values() if d["f1"] is not None]
    res["field_f1_micro"] = micro["f1"]
    res["field_precision_micro"], res["field_recall_micro"] = micro["precision"], micro["recall"]
    res["field_f1_macro_over_fields"] = (sum(f1s) / len(f1s)) if f1s else None
    res["mean_field_accuracy"] = sum(d["accuracy"] for d in per_field.values()) / len(per_field) if n else None
    res["per_field"] = per_field
    res["confusion"] = {
        "intent": confusion([g["intent"] for g in golds], [pred_value(p, "intent") for p in preds], INTENTS, mode),
        "sentiment": confusion([g["sentiment"] for g in golds], [pred_value(p, "sentiment") for p in preds], SENTIMENTS, mode)}
    res["intent_macro_f1"] = res["confusion"]["intent"]["macro_f1"]
    res["sentiment_macro_f1"] = res["confusion"]["sentiment"]["macro_f1"]
    # null vs non-null behaviour of the four entity fields
    nv = {}
    for f in ENTITY_FIELDS:
        gn = [i for i in range(n) if golds[i][f] is None]
        gv = [i for i in range(n) if golds[i][f] is not None]
        pv = [pred_value(p, f) for p in preds]
        nv[f] = {
            "gold_null": len(gn),
            "gold_null_predicted_null": sum(pv[i] is None for i in gn),
            "gold_null_false_value": sum(pv[i] is not None and pv[i] is not MISSING for i in gn),
            "gold_null_missing_or_malformed": sum(pv[i] is MISSING for i in gn),
            "gold_nonnull": len(gv),
            "gold_nonnull_correct": sum(correct[f][i] for i in gv),
            "gold_nonnull_wrong_value": sum((not correct[f][i]) and pv[i] is not None and pv[i] is not MISSING for i in gv),
            "gold_nonnull_false_null": sum(pv[i] is None for i in gv),
            "gold_nonnull_missing_or_malformed": sum(pv[i] is MISSING for i in gv),
        }
        nv[f]["null_accuracy"] = _rate(nv[f]["gold_null_predicted_null"], len(gn))
        nv[f]["nonnull_accuracy"] = _rate(nv[f]["gold_nonnull_correct"], len(gv))
    res["null_vs_nonnull"] = nv
    # diagnostic: ungrounded (hallucinated) entity values among non-null predictions
    hall = {}
    for f in ENTITY_FIELDS:
        vals = [(pred_value(p, f), t) for p, t in zip(preds, inputs)]
        nn = [(v, t) for v, t in vals if v is not MISSING and v is not None]
        bad = sum(not grounded(f, v, t) for v, t in nn)
        hall[f] = {"non_null_predictions": len(nn), "ungrounded": bad, "rate": _rate(bad, len(nn))}
    res["ungrounded_entity_predictions"] = hall
    if languages is not None:
        groups: dict[str, list[int]] = {}
        for i, lang in enumerate(languages):
            groups.setdefault(lang or "unknown", []).append(i)
        by = {}
        for lang, idx in sorted(groups.items()):
            sub = compute_metrics([golds[i] for i in idx], [preds[i] for i in idx], [inputs[i] for i in idx], None, mode)
            by[lang] = {k: sub[k] for k in ("n_records", "valid_json_rate", "schema_valid_rate", "exact_match", "field_f1_micro",
                                            "intent_macro_f1", "sentiment_macro_f1", "mean_field_accuracy")}
            by[lang]["per_field_accuracy"] = {f: sub["per_field"][f]["accuracy"] for f in OUTPUT_FIELDS}
            by[lang]["per_field_f1"] = {f: sub["per_field"][f]["f1"] for f in OUTPUT_FIELDS}
        res["by_language"] = by
    return res
