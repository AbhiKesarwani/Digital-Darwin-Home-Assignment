"""Phase 07: independent recomputation of the Kaggle evaluation + fine-tuned error analysis. CPU only, no inference.

  python scripts/phase07_analysis.py --evidence artifacts/kaggle/evidence_20261211T074615Z \
         --out artifacts/analysis/phase07 [--annotations docs/phase07_error_annotations.json]

Step 1 (verification): for base and fine-tuned, validation and test, re-score the SAVED raw_predictions.jsonl against the frozen
ground truth with the existing implementation (scripts/evaluate.py score -> evaluation/metrics.py). Predictions are read-only.
Compared against: the metrics.json written on Kaggle (all strict/normalized/recovered numbers), comparison.json, the headline
numbers quoted by the user. Also checked: record count/order vs the frozen split, dataset hashes vs DATASET_MANIFEST.json,
inference protocol (model name/revision/dtype/prompt/generation/split hash identical between base and fine-tuned; only the
adapter differs), finish reasons, generation errors.
Step 2 (error analysis): every strict-incorrect fine-tuned prediction (any of the six fields, or schema-invalid) with gold,
prediction, per-field errors and metadata; aggregate statistics. Hand-written explanations/ambiguity notes are merged from
--annotations (they are NOT generated: they are authored from the message text and the prediction only).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import score  # noqa: E402  (the existing scoring entry point; scripts/evaluate.py)
from evaluation.metrics import MISSING, field_correct, pred_value  # noqa: E402
from src.integrity import verify_dataset  # noqa: E402
from src.prompts import prompt_sha256  # noqa: E402
from src.schema import OUTPUT_FIELDS, load_jsonl_strict  # noqa: E402

HEADLINE = ("valid_json_rate", "schema_valid_rate", "field_f1_micro", "exact_match", "intent_macro_f1", "sentiment_macro_f1")
# numbers quoted in the Phase 07 brief, as fractions (percentages / 100); compared at the precision they were quoted
EXPECTED_TEST = {
    "base": dict(valid_json_rate=1.0, schema_valid_rate=0.995833, field_f1_micro=0.820862, exact_match=0.333333,
                 intent_macro_f1=0.852406, sentiment_macro_f1=0.524135),
    "finetuned": dict(valid_json_rate=1.0, schema_valid_rate=1.0, field_f1_micro=0.979924, exact_match=0.916667,
                      intent_macro_f1=0.970563, sentiment_macro_f1=0.969971),
}


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def deep_diff(a, b, path="", tol=1e-12, out=None) -> list[str]:
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: key only on one side")
            else:
                deep_diff(a[k], b[k], f"{path}/{k}", tol, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                deep_diff(x, y, f"{path}[{i}]", tol, out)
    elif isinstance(a, float) or isinstance(b, float):
        if a is None or b is None or not math.isclose(a, b, rel_tol=tol, abs_tol=tol):
            out.append(f"{path}: {a} != {b}")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def load_truth(split: str, layout) -> tuple[list[dict], list[dict]]:
    return load_jsonl_strict(layout.split_file(split)), read_jsonl(layout.meta_file(split))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--out", default="artifacts/analysis/phase07")
    ap.add_argument("--annotations", default=None)
    a = ap.parse_args(argv)
    ev = Path(a.evidence) / "persist"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from src.dataset_io import load_profile
    _, _, _, layout = load_profile("final")
    ds_problems = verify_dataset(layout.root)
    problems: list[str] = [f"dataset: {p}" for p in ds_problems]
    man = json.loads((layout.root / "DATASET_MANIFEST.json").read_text(encoding="utf-8"))["sha256"]

    report: dict = {"dataset_verified_against_manifest": not ds_problems, "prompt_sha256_current": prompt_sha256(),
                    "splits": {}, "protocol": {}, "problems": problems}
    results: dict = {}
    for split in ("validation", "test"):
        records, meta = load_truth(split, layout)
        languages = [m.get("language") for m in meta]
        assert [r["id"] for r in records] == [m["id"] for m in meta], "metadata order differs from the split file"
        report["splits"][split] = {"n_records": len(records), "split_sha256": man.get(f"{split}.jsonl")}
        for model in ("baseline", "finetuned"):
            d = ev / model / split
            raw_rows = read_jsonl(d / "raw_predictions.jsonl")
            chk = {"n_raw_rows": len(raw_rows), "ids_in_frozen_order": [r["id"] for r in raw_rows] == [r["id"] for r in records],
                   "finish_reasons": dict(Counter(r["finish_reason"] for r in raw_rows)),
                   "generation_errors": sum(1 for r in raw_rows if r.get("error"))}
            if not chk["ids_in_frozen_order"] or chk["n_raw_rows"] != len(records):
                problems.append(f"{model}/{split}: raw prediction ids/order differ from the frozen split")
            metrics, parsed = score(records, [r["raw_response"] for r in raw_rows], languages)
            saved = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            diffs = deep_diff(metrics, saved["metrics"])
            chk["recomputed_equals_saved_metrics_json"] = not diffs
            chk["n_differences_vs_saved"] = len(diffs)
            if diffs:
                problems.append(f"{model}/{split}: recomputed metrics differ from saved metrics.json: {diffs[:3]}")
            fp = json.loads((d / "run_fingerprint.json").read_text(encoding="utf-8"))
            chk["fingerprint_split_sha_matches_manifest"] = fp["split_sha256"] == man.get(f"{split}.jsonl")
            chk["fingerprint_prompt_sha_matches_current"] = fp["prompt_sha256"] == prompt_sha256()
            if not (chk["fingerprint_split_sha_matches_manifest"] and chk["fingerprint_prompt_sha_matches_current"]):
                problems.append(f"{model}/{split}: fingerprint hash mismatch")
            results[(model, split)] = {"metrics": metrics, "parsed": parsed, "raw": raw_rows, "fp": fp, "chk": chk,
                                       "records": records, "meta": meta}
            report["splits"][split][model] = {
                "strict_headline": {k: metrics["strict"][k] for k in HEADLINE}, "checks": chk,
                "exact_match_by_language": {lg: v["exact_match"] for lg, v in (metrics["strict"].get("by_language") or {}).items()},
                "field_f1_by_language": {lg: v.get("field_f1_micro") for lg, v in (metrics["strict"].get("by_language") or {}).items()},
                "n_by_language": {lg: v.get("n_records") for lg, v in (metrics["strict"].get("by_language") or {}).items()},
                "per_field_f1": {f: v.get("f1") for f, v in metrics["strict"]["per_field"].items()},
            }

    # inference protocol equivalence (only adapter_dir may differ)
    for split in ("validation", "test"):
        b, f = results[("baseline", split)]["fp"], results[("finetuned", split)]["fp"]
        diff = sorted(k for k in set(b) | set(f) if b.get(k) != f.get(k))
        report["protocol"][split] = {"differing_fields": diff, "only_adapter_differs": diff == ["adapter_dir"],
                                     "model": f["model_name"], "revision": f["model_revision"], "dtype": f["dtype"],
                                     "generation": f["generation"], "prompt_version": f["prompt_version"]}
        if diff != ["adapter_dir"]:
            problems.append(f"{split}: base/fine-tuned protocols differ in {diff}")
    ad = json.loads(next(Path(a.evidence).parent.glob("training_run_*/best_adapter/adapter_metadata.json")).read_text(encoding="utf-8"))
    report["adapter"] = {"best_step": ad["step"], "val_loss": ad["val_loss"],
                         "revision_in_training_fingerprint": ad["fingerprint"]["config"]["model"]["revision"],
                         "train_sha256": ad["fingerprint"]["train_sha256"], "validation_sha256": ad["fingerprint"]["validation_sha256"],
                         "train_sha_matches_manifest": ad["fingerprint"]["train_sha256"] == man["train.jsonl"],
                         "validation_sha_matches_manifest": ad["fingerprint"]["validation_sha256"] == man["validation.jsonl"],
                         "prompt_sha_matches": ad["fingerprint"]["prompt_sha256"] == prompt_sha256()}
    if not all(v for k, v in report["adapter"].items() if k.endswith("matches") or k.endswith("manifest")):
        problems.append("adapter training fingerprint does not match the frozen data/prompt")
    if report["adapter"]["revision_in_training_fingerprint"] != report["protocol"]["test"]["revision"]:
        problems.append("adapter revision differs from the evaluation revision")

    # comparison.json + brief's numbers
    comp = json.loads((ev / "finetuned" / "comparison.json").read_text(encoding="utf-8"))
    cmp_diffs = []
    for split in ("validation", "test"):
        for who, m in (("base", "baseline"), ("finetuned", "finetuned")):
            mine = {k: results[(m, split)]["metrics"]["strict"][k] for k in HEADLINE}
            cmp_diffs += deep_diff(mine, comp["splits"][split][who], path=f"{split}/{who}")
    report["comparison_json_equals_recomputed"] = not cmp_diffs
    if cmp_diffs:
        problems.append(f"comparison.json differs from recomputation: {cmp_diffs[:3]}")
    exp_diffs = {}
    for who, m in (("base", "baseline"), ("finetuned", "finetuned")):
        for k, v in EXPECTED_TEST[who].items():
            got = results[(m, "test")]["metrics"]["strict"][k]
            if abs(got - v) > 5e-7:
                exp_diffs[f"{who}/{k}"] = {"expected": v, "recomputed": got}
    report["matches_brief_expected_test_numbers"] = not exp_diffs
    report["brief_discrepancies"] = exp_diffs
    if exp_diffs:
        problems.append(f"differences vs the numbers quoted in the brief: {exp_diffs}")

    # ---- error analysis (fine-tuned, test) ----
    ft = results[("finetuned", "test")]
    errors = []
    for rec, m_, p, raw in zip(ft["records"], ft["meta"], ft["parsed"], ft["raw"]):
        gold = rec["output"]
        wrong = [f for f in OUTPUT_FIELDS if not field_correct(f, pred_value(p, f), gold.get(f), "strict")]
        if wrong or not p.schema_valid:
            pred = {f: (None if pred_value(p, f) is MISSING else pred_value(p, f)) for f in OUTPUT_FIELDS}
            kinds = {}
            for f in wrong:
                g, v = gold.get(f), pred[f]
                kinds[f] = ("missed_value" if v is None and g is not None else "spurious_value" if g is None and v is not None
                            else "wrong_value")
            errors.append({"id": rec["id"], "input": rec["input"], "gold": gold, "prediction": pred, "incorrect_fields": wrong,
                           "field_error_kind": kinds, "schema_valid": p.schema_valid, "finish_reason": raw["finish_reason"],
                           "language": m_.get("language"), "subtype": m_.get("subtype"), "category": m_.get("category"),
                           "codemix": m_.get("codemix"), "length_bucket": m_.get("length_bucket"), "edge": m_.get("edge"),
                           "hard_boundary": m_.get("hard_boundary"), "raw_response": raw["raw_response"]})
    base_t = results[("baseline", "test")]
    base_ok = {r["id"]: not any(not field_correct(f, pred_value(p, f), r["output"].get(f), "strict") for f in OUTPUT_FIELDS) and p.schema_valid
               for r, p in zip(base_t["records"], base_t["parsed"])}
    for e in errors:
        e["base_model_was_exactly_correct"] = base_ok[e["id"]]
    ann = {}
    if a.annotations and Path(a.annotations).exists():
        ann = {x["id"]: x for x in json.loads(Path(a.annotations).read_text(encoding="utf-8"))["annotations"]}
        for e in errors:
            if e["id"] in ann:
                e.update({k: v for k, v in ann[e["id"]].items() if k != "id"})
        missing_ann = [e["id"] for e in errors if e["id"] not in ann]
        extra = [i for i in ann if i not in {e["id"] for e in errors}]
        if missing_ann or extra:
            problems.append(f"annotations out of sync: unannotated={missing_ann} unknown={extra}")

    n = len(ft["records"])
    field_err = Counter(f for e in errors for f in e["incorrect_fields"])
    kind_err = Counter(f"{f}:{k}" for e in errors for f, k in e["field_error_kind"].items())
    gold_intent = Counter(e["gold"]["intent"] for e in errors)
    gold_sent = Counter(e["gold"]["sentiment"] for e in errors)
    n_by = lambda key, side: Counter(m_.get(key) for m_ in ft["meta"]) if side else None  # noqa: E731
    support = {"language": n_by("language", 1), "subtype": n_by("subtype", 1), "codemix": n_by("codemix", 1),
               "length_bucket": n_by("length_bucket", 1)}
    gi = Counter(r["output"]["intent"] for r in ft["records"])
    gs = Counter(r["output"]["sentiment"] for r in ft["records"])
    conf = ft["metrics"]["strict"]["confusion"]

    def rate(c, sup):
        return {k: {"errors": c.get(k, 0), "n": sup[k], "error_rate": round(c.get(k, 0) / sup[k], 4)} for k in sorted(sup, key=str)}

    stats = {
        "n_records": n, "n_incorrect_records": len(errors), "exact_match_rate": round(1 - len(errors) / n, 6),
        "n_records_with_exactly_one_wrong_field": sum(1 for e in errors if len(e["incorrect_fields"]) == 1),
        "wrong_fields_per_error_record": dict(Counter(len(e["incorrect_fields"]) for e in errors)),
        "errors_by_field": {f: field_err.get(f, 0) for f in OUTPUT_FIELDS},
        "errors_by_field_and_kind": dict(sorted(kind_err.items())),
        "incorrect_records_by_gold_intent": rate(gold_intent, gi),
        "incorrect_records_by_gold_sentiment": rate(gold_sent, gs),
        "incorrect_records_by_language": rate(Counter(e["language"] for e in errors), support["language"]),
        "incorrect_records_by_subtype": rate(Counter(e["subtype"] for e in errors), support["subtype"]),
        "incorrect_records_by_codemix": rate(Counter(e["codemix"] for e in errors), support["codemix"]),
        "incorrect_records_by_length_bucket": rate(Counter(e["length_bucket"] for e in errors), support["length_bucket"]),
        "intent_confusions_gold_to_pred": dict(Counter(f"{e['gold']['intent']} -> {e['prediction']['intent']}" for e in errors
                                                       if "intent" in e["incorrect_fields"])),
        "sentiment_confusions_gold_to_pred": dict(Counter(f"{e['gold']['sentiment']} -> {e['prediction']['sentiment']}" for e in errors
                                                          if "sentiment" in e["incorrect_fields"])),
        "base_model_also_wrong_on_these": sum(1 for e in errors if not e["base_model_was_exactly_correct"]),
        "base_model_right_but_finetuned_wrong": sum(1 for e in errors if e["base_model_was_exactly_correct"]),
        "finetuned_confusion_matrices_strict": conf,
        "note": "an incorrect record = schema-invalid OR any of the six fields not strictly equal to gold (this is exact match failing)",
    }
    # records fixed vs broken relative to the base model (exact match)
    ft_ok = {r["id"]: r["id"] not in {e["id"] for e in errors} for r in ft["records"]}
    stats["exact_match_transitions_base_to_finetuned"] = {
        "base_wrong_ft_right": sum(1 for i in ft_ok if not base_ok[i] and ft_ok[i]),
        "base_right_ft_right": sum(1 for i in ft_ok if base_ok[i] and ft_ok[i]),
        "base_right_ft_wrong": sum(1 for i in ft_ok if base_ok[i] and not ft_ok[i]),
        "base_wrong_ft_wrong": sum(1 for i in ft_ok if not base_ok[i] and not ft_ok[i])}

    # product names never seen as a train label (case-insensitive): a generalization diagnostic, not a tuning signal
    train_products = {r["output"]["product_name"].lower() for r in load_jsonl_strict(layout.split_file("train"))
                      if r["output"]["product_name"]}
    with_prod = [r for r in ft["records"] if r["output"]["product_name"]]
    unseen_ids = {r["id"] for r in with_prod if r["output"]["product_name"].lower() not in train_products}
    prod_err = {e["id"] for e in errors if "product_name" in e["incorrect_fields"]}
    stats["product_name_by_train_exposure"] = {
        "test_records_with_product": len(with_prod), "gold_product_not_a_train_label": len(unseen_ids),
        "errors_on_unseen_products": len(prod_err & unseen_ids), "errors_on_seen_products": len(prod_err - unseen_ids),
        "error_rate_unseen": round(len(prod_err & unseen_ids) / max(len(unseen_ids), 1), 4),
        "error_rate_seen": round(len(prod_err - unseen_ids) / max(len(with_prod) - len(unseen_ids), 1), 4)}
    for e in errors:
        e["gold_product_is_train_label"] = (e["gold"]["product_name"] or "").lower() in train_products
    (out / "error_analysis.json").write_text(json.dumps(
        {"model": "Qwen/Qwen3-1.7B + LoRA best adapter (step 200)", "split": "test", "view": "strict",
         "statistics": stats, "errors": errors}, indent=1, ensure_ascii=False), encoding="utf-8")
    # ---- training verification from the evidence (summary + per-step history + train log + adapter metadata) ----
    tr_dir = next(Path(a.evidence).parent.glob("training_run_*"))
    summ = json.loads((tr_dir / "run" / "training_summary.json").read_text(encoding="utf-8"))
    hist = json.loads((tr_dir / "loss_history.json").read_text(encoding="utf-8"))
    tlog = read_jsonl(tr_dir / "train_log.jsonl")
    steps = [r["step"] for r in hist["train"]]
    vals = hist["validation"]
    best = min(vals, key=lambda r: r["val_loss"])
    png = (tr_dir / "run" / "loss_curve.png").read_bytes()
    tv = {
        "optimizer_steps": len(hist["train"]), "steps_contiguous_1_to_300": steps == list(range(1, 301)),
        "steps_per_epoch": dict(Counter(r["epoch"] for r in hist["train"])),
        "train_log_equals_loss_history": tlog == hist["train"],
        "skipped_steps_in_history": sum(1 for r in hist["train"] if r["skipped"]),
        "nonfinite_losses_in_history": sum(1 for r in hist["train"] if r["loss"] is None or not math.isfinite(r["loss"])),
        "all_grads_finite": all(r["grads_finite"] for r in hist["train"]),
        "validation_points": [r["step"] for r in vals], "best_validation_step": best["step"], "best_validation_loss": best["val_loss"],
        "best_matches_summary_and_adapter": best["step"] == summ["best_step"] == ad["step"] and best["val_loss"] == summ["best_val_loss"] == ad["val_loss"],
        "validation_loss_after_best": [r["val_loss"] for r in vals if r["step"] > best["step"]],
        "first_train_loss": hist["train"][0]["loss"], "last_train_loss": hist["train"][-1]["loss"],
        "summary": {k: summ[k] for k in ("global_step", "total_steps", "finished", "complete", "early_stopped", "skipped_steps",
                                         "nonfinite_losses", "train_seconds_total", "peak_gpu_memory_gib", "tokens_per_second",
                                         "examples_seen", "effective_batch_size", "n_train", "n_validation")},
        "summary_epochs_completed_field": summ["epochs_completed"],
        "epochs_note": "summary 'epochs_completed' is the 0-based index of the last epoch (2); the history shows 3 epochs x 100 steps",
        "adapter_reload_check": summ["adapter_reload_check"], "finalization": summ["finalization"],
        "loss_curve_png": {"bytes": len(png), "is_png": png[:8] == b"\x89PNG\r\n\x1a\n"},
    }
    tv["ok"] = (tv["optimizer_steps"] == 300 and tv["steps_contiguous_1_to_300"] and tv["steps_per_epoch"] == {0: 100, 1: 100, 2: 100}
                and tv["train_log_equals_loss_history"] and tv["skipped_steps_in_history"] == 0 and tv["nonfinite_losses_in_history"] == 0
                and tv["all_grads_finite"] and tv["best_matches_summary_and_adapter"] and best["step"] == 200
                and summ["adapter_reload_check"]["max_abs_logit_diff"] == 0.0 and summ["complete"] and tv["loss_curve_png"]["is_png"])
    tv["steps_per_epoch"] = {str(k): v for k, v in tv["steps_per_epoch"].items()}
    if not tv["ok"]:
        problems.append("training verification failed")
    report["training"] = tv
    report["ok"] = not problems
    (out / "verified_evaluation.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "problems": problems, "n_errors": len(errors),
                      "test_ft": report["splits"]["test"]["finetuned"]["strict_headline"],
                      "test_base": report["splits"]["test"]["baseline"]["strict_headline"]}, indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
