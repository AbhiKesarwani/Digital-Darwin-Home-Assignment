"""Evaluate a model (baseline or fine-tuned) on a frozen split.  Colab/GPU entry point.

  python scripts/evaluate.py --config configs/baseline.yaml                  # validation only
  python scripts/evaluate.py --config configs/baseline.yaml --confirm-test   # also the TEST split (logged, run once)
  python scripts/evaluate.py --config configs/baseline.yaml --rescore        # recompute metrics from saved raw predictions
  python scripts/evaluate.py --config configs/baseline.yaml --check-only     # dataset hash + prompt checks, no model
"""
from __future__ import annotations

import argparse
import json
import platform
import time
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import compute_metrics  # noqa: E402
from src.dataset_io import load_profile, load_yaml  # noqa: E402
from src.integrity import verify_dataset  # noqa: E402,F401  (re-exported for tests/CLI)
from src.generation import GenerationResult, InferenceItem, items_from_records  # noqa: E402
from src.parsing import parse_response, recover_json  # noqa: E402
from src.prompts import PROMPT_VERSION, prompt_sha256  # noqa: E402
from src.schema import load_jsonl_strict  # noqa: E402

GenerateFn = Callable[[Sequence[InferenceItem], Callable[[list[GenerationResult]], None]], list[GenerationResult]]


APPROVAL_KEYS = ("model_name", "model_revision", "dtype", "prompt_version", "prompt_sha256", "generation")


def check_approval(path: Path, cfg: dict, root: Path) -> list[str]:
    """The test split may only be generated with inference settings the user approved on VALIDATION results."""
    p = Path(path)
    if not p.exists():
        return [f"approval file not found: {p}"]
    ap = json.loads(p.read_text(encoding="utf-8"))
    if ap.get("kind") != "inference_settings_approval" or ap.get("approved_split") != "validation":
        return ["not an inference-settings approval made on the validation split"]
    now = build_fingerprint(cfg, "validation", root)
    old = ap.get("fingerprint", {})
    # batch_size is part of the fingerprint (fp16 numerics) so it is approved too; adapter_dir may differ (fine-tuned model, same base)
    return [f"approved {k}={old.get(k)!r} but current config has {now.get(k)!r}" for k in APPROVAL_KEYS if old.get(k) != now.get(k)]


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return None


def _write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def score(records: list[dict], raws: list[str], languages: list[str | None]) -> dict:
    """strict (primary), normalized (secondary), recovered (secondary, labelled as repaired)."""
    golds = [r["output"] for r in records]
    inputs = [r["input"] for r in records]
    strict_p = [parse_response(x) for x in raws]
    rec_p = [recover_json(x) for x in raws]
    return {
        "strict": compute_metrics(golds, strict_p, inputs, languages, "strict"),
        "normalized": compute_metrics(golds, strict_p, inputs, languages, "normalized"),
        "recovered_normalized": {**compute_metrics(golds, rec_p, inputs, languages, "normalized"),
                                 "note": "SECONDARY: fenced/prose-wrapped JSON extracted before scoring; never a headline number",
                                 "n_repaired": sum(1 for p in rec_p if p.repair)},
    }, strict_p


def build_fingerprint(cfg: dict, split: str, root: Path) -> dict:
    """Everything that must be identical for raw predictions to be combined (resume / rescore)."""
    m, g = cfg["model"], cfg["generation"]
    man = json.loads((root / "DATASET_MANIFEST.json").read_text(encoding="utf-8")) if (root / "DATASET_MANIFEST.json").exists() else {}
    return {"model_name": m["name"], "model_revision": m.get("revision"), "adapter_dir": m.get("adapter_dir"),
            "dtype": m.get("dtype"), "device": m.get("device"), "prompt_version": PROMPT_VERSION, "prompt_sha256": prompt_sha256(),
            "split": split, "split_sha256": man.get("sha256", {}).get(f"{split}.jsonl"),
            "generation": {k: g.get(k) for k in ("batch_size", "max_new_tokens", "do_sample", "enable_thinking")}}


def check_fingerprint(out_dir: Path, fp: dict | None, has_raw: bool) -> None:
    """Refuse to mix predictions produced under different settings; first run records the fingerprint."""
    if fp is None:
        return
    path = out_dir / "run_fingerprint.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        diff = sorted(k for k in set(old) | set(fp) if old.get(k) != fp.get(k))
        if diff:
            raise SystemExit(f"REFUSING to resume/rescore: settings differ from the saved raw predictions in {diff}. "
                             f"Use a different --output-dir or delete {out_dir}.")
    elif has_raw:
        raise SystemExit(f"REFUSING: {out_dir} has raw predictions but no run_fingerprint.json (unknown provenance).")
    else:
        path.write_text(json.dumps(fp, indent=1, ensure_ascii=False), encoding="utf-8")


def generation_diagnostics(raw_rows: list[dict], parsed: list) -> dict:
    n = len(raw_rows)
    fr: dict[str, int] = {}
    for r in raw_rows:
        fr[r["finish_reason"]] = fr.get(r["finish_reason"], 0) + 1
    trunc = [i for i, r in enumerate(raw_rows) if r["finish_reason"] == "max_new_tokens"]
    toks = [r["n_new_tokens"] for r in raw_rows]
    return {"finish_reasons": fr, "eos_completion_rate": fr.get("eos", 0) / n if n else None,
            "truncation_rate": len(trunc) / n if n else None, "generation_error_rate": fr.get("error", 0) / n if n else None,
            "truncated_but_schema_valid": sum(parsed[i].schema_valid for i in trunc),
            "eos_but_not_schema_valid": sum(r["finish_reason"] == "eos" and not p.schema_valid for r, p in zip(raw_rows, parsed)),
            "new_tokens": {"mean": sum(toks) / n if n else None, "max": max(toks) if toks else None},
            "note": "if truncation_rate > 0 on validation, max_new_tokens (provisional) must be reconsidered before any test run"}


def evaluate_split(split: str, records: list[dict], languages: list[str | None], generate_fn: GenerateFn | None,
                   out_dir: Path, *, rescore: bool = False, partial: bool = False, run_config: dict | None = None,
                   fingerprint: dict | None = None) -> dict:
    """Generate (resumable), parse, score and write all artifacts for one split. Records stay in input order."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_predictions.jsonl"
    check_fingerprint(out_dir, fingerprint, raw_path.exists() and raw_path.stat().st_size > 0)
    done = {r["id"]: r for r in _read_jsonl(raw_path)}
    ids = [r["id"] for r in records]
    todo: list = []
    gen_seconds, gen_new = None, 0
    if rescore:
        missing = [i for i in ids if i not in done]
        if missing:
            raise SystemExit(f"--rescore needs raw predictions for every record; missing {len(missing)}")
    else:
        todo = [it for it in items_from_records(records) if it.id not in done]
        if todo:
            if generate_fn is None:
                raise SystemExit("no generator available")
            t_gen = time.perf_counter()
            with open(raw_path, "a", encoding="utf-8", newline="\n") as f:
                def sink(batch: list[GenerationResult]) -> None:
                    for g in batch:
                        f.write(json.dumps(g.to_json(), ensure_ascii=False) + "\n")
                    f.flush()
                    for g in batch:
                        done[g.id] = g.to_json()
                generate_fn(todo, sink)
            gen_seconds = time.perf_counter() - t_gen
            gen_new = len(todo)
    raw_rows = [done[i] for i in ids]  # input order, exactly one row per record
    _write_jsonl(raw_path, raw_rows)
    raws = [r["raw_response"] for r in raw_rows]
    metrics, parsed = score(records, raws, languages)
    _write_jsonl(out_dir / "parsed_predictions.jsonl",
                 [{"id": i, **p.to_json(), "finish_reason": r["finish_reason"]} for i, p, r in zip(ids, parsed, raw_rows)])
    failed = [{"id": rec["id"], "input": rec["input"], "gold": rec["output"], "raw_response": r["raw_response"],
               "parse_status": p.status, "errors": p.errors, "finish_reason": r["finish_reason"], "generation_error": r.get("error")}
              for rec, p, r in zip(records, parsed, raw_rows) if not p.schema_valid or r["finish_reason"] == "error"]
    _write_jsonl(out_dir / "failed_predictions.jsonl", failed)
    s = metrics["strict"]
    diag = generation_diagnostics(raw_rows, parsed)
    new_ids = {t.id for t in todo}
    new_tok = sum(r["n_new_tokens"] for r, i in zip(raw_rows, ids) if i in new_ids)
    speed = None if gen_seconds is None else {
        "records_generated_this_session": gen_new, "generation_wall_seconds": round(gen_seconds, 2),
        "records_per_second": round(gen_new / max(gen_seconds, 1e-9), 3), "new_tokens_per_second": round(new_tok / max(gen_seconds, 1e-9), 2),
        "note": "wall time of generation only (model loading excluded); covers records generated in THIS session, so a resumed run reports its own part"}
    summary = {"split": split, "n_records": len(records), "partial_run": partial, "primary_view": "strict",
               "headline": {k: s[k] for k in ("valid_json_rate", "schema_valid_rate", "field_f1_micro", "exact_match",
                                              "intent_macro_f1", "sentiment_macro_f1")},
               "generation_diagnostics": diag, "inference_speed": speed, "n_failed_records": len(failed), "metrics": metrics}
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "per_field_metrics.json").write_text(json.dumps(
        {v: {"per_field": metrics[v]["per_field"], "null_vs_nonnull": metrics[v]["null_vs_nonnull"],
             "ungrounded_entity_predictions": metrics[v]["ungrounded_entity_predictions"],
             "by_language": metrics[v].get("by_language")} for v in metrics}, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "confusion_matrices.json").write_text(json.dumps(
        {v: metrics[v]["confusion"] for v in metrics}, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "run_config.json").write_text(json.dumps(run_config or {}, indent=1, ensure_ascii=False), encoding="utf-8")
    return summary


def build_run_config(cfg: dict, split: str, root: Path, model_info: dict | None, args_dict: dict, unfrozen: bool) -> dict:
    man = json.loads((root / "DATASET_MANIFEST.json").read_text(encoding="utf-8")) if (root / "DATASET_MANIFEST.json").exists() else {}
    return {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "split": split, "config": cfg,
            "cli_args": args_dict, "prompt_version": PROMPT_VERSION, "prompt_sha256": prompt_sha256(),
            "data_sha256": {k: v for k, v in man.get("sha256", {}).items() if k.startswith(split)},
            "dataset_verified_against_manifest": not unfrozen, "git_commit": git_commit(),
            "python": sys.version.split()[0], "platform": platform.platform(), "model": model_info}


def main(argv: list[str] | None = None, generate_fn: GenerateFn | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", action="append", help="override config splits (repeatable)")
    ap.add_argument("--confirm-test", action="store_true", help="required to touch the test split (it is logged)")
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--limit", type=int, help="first N records only (smoke run; marked partial)")
    ap.add_argument("--approval", help="inference_approval.json written after the validation baseline was reviewed (required for test)")
    ap.add_argument("--allow-unfrozen", action="store_true")
    ap.add_argument("--data-root"); ap.add_argument("--output-dir")
    ap.add_argument("--batch-size", type=int); ap.add_argument("--max-new-tokens", type=int)
    a = ap.parse_args(argv)
    cfg = load_yaml(Path(a.config))
    gen = cfg["generation"]
    if a.batch_size: gen["batch_size"] = a.batch_size
    if a.max_new_tokens: gen["max_new_tokens"] = a.max_new_tokens
    if gen.get("do_sample"):
        raise SystemExit("do_sample must be false (greedy decoding is required)")
    splits = a.split or cfg["data"]["splits"]
    _, _, _, layout = load_profile(cfg["data"]["profile"], a.data_root)
    bad = verify_dataset(layout.root)
    if bad and not a.allow_unfrozen:
        print(f"REFUSING: frozen dataset mismatch {bad}", file=sys.stderr)
        return 3
    if "test" in splits and not (a.confirm_test or a.check_only):
        if a.split:
            print("REFUSING: test split needs --confirm-test", file=sys.stderr)
            return 2
        splits = [s for s in splits if s != "test"]
        print("note: test split skipped (no --confirm-test)")
    if "test" in splits and not (a.rescore or a.check_only):
        if not a.approval:
            print("REFUSING: the test split needs --approval <inference_approval.json> (inference settings must be approved on validation first)", file=sys.stderr)
            return 2
        why = check_approval(Path(a.approval), cfg, layout.root)
        if why:
            print(f"REFUSING: inference approval does not match this run: {why}", file=sys.stderr)
            return 4
    print(json.dumps({"dataset_mismatch": bad, "prompt_version": PROMPT_VERSION, "prompt_sha256": prompt_sha256(), "splits": splits}))
    if a.check_only:
        return 1 if bad else 0
    base = Path(a.output_dir or cfg["output_dir"])
    if not base.is_absolute():
        base = ROOT / base
    loaded = None
    for split in splits:
        records = load_jsonl_strict(layout.split_file(split))
        meta = {m["id"]: m for m in _read_jsonl(layout.meta_file(split))}
        if a.limit:
            records = records[: a.limit]
        langs = [meta.get(r["id"], {}).get("language") for r in records]
        out_dir = base / split
        fn = generate_fn
        model_info = None
        if fn is None and not a.rescore:
            if loaded is None:
                from src.generation import generate
                from src.model_loader import load_model
                m = cfg["model"]
                loaded = load_model(m["name"], m.get("revision"), m.get("dtype", "auto"), m.get("device", "auto"), m.get("adapter_dir"))
            model_info = loaded.info

            def fn(items, sink, _l=loaded):  # noqa: E306
                return generate(_l, items, batch_size=gen["batch_size"], max_new_tokens=gen["max_new_tokens"],
                                enable_thinking=gen.get("enable_thinking", False), on_batch=sink)
        rc = build_run_config(cfg, split, layout.root, model_info, vars(a), bool(bad))
        if split == "test" and not a.rescore:
            log = base.parent / "test_run_log.jsonl"
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({k: rc[k] for k in ("utc", "git_commit", "prompt_sha256")} | {"run_name": cfg.get("run_name")}) + "\n")
        s = evaluate_split(split, records, langs, fn, out_dir, rescore=a.rescore, partial=bool(a.limit), run_config=rc,
                           fingerprint=build_fingerprint(cfg, split, layout.root))
        print(json.dumps({"split": split, "n": s["n_records"], "partial": s["partial_run"], **s["headline"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
