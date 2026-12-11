"""LoRA fine-tuning CLI (Phase 05 pipeline; the real run is Phase 06 on a Colab T4).

  python scripts/train.py --config configs/training.yaml --check-config          # config + data + gates report, no model
  python scripts/train.py --config configs/training.yaml --token-stats [--tokenizer DIR]   # real token-length analysis
  python scripts/train.py --config configs/training.yaml --gpu-evidence PATH      # PRODUCTION (refuses unless every gate passes)
  python scripts/train.py --config configs/training.yaml --resume                 # continue from the latest checkpoint
  python scripts/train.py --config C --gpu-evidence P --backup dir:/content/drive/MyDrive/dd_backup   # PRODUCTION + verified backup
  python scripts/train.py --config C --gpu-evidence P --finalize-only --backup ...   # finished checkpoint -> loss curve + reload check, NO training
  python scripts/train.py --restore-backup dir:/content/drive/MyDrive/dd_backup --run-name R --output-dir /content/train_runs

Exit codes: 0 complete | 2 usage/config | 3 dataset hash | 5 production gate | 6 revision | 7 training aborted |
8 adapter reload check failed | 10 external backup failed | 11 optimization finished but finalization incomplete
(loss curve failed: re-run with --finalize-only, nothing is retrained).
  python scripts/train.py --config configs/training.yaml --diagnostic --tiny-model --max-steps 4   # local CPU pipeline check

Production gates: frozen dataset hashes; Phase 01B GPU smoke-test evidence for the same model+revision; genuine,
complete baseline evaluation for the same model/revision/dataset/prompt; Python >= min_python; CUDA + fp16.
--diagnostic bypasses the evidence gates, writes to artifacts/training_diagnostic/ and is labelled non-production.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.runtime_env import configure_headless_matplotlib, line_buffered_stdio  # noqa: E402

line_buffered_stdio()                         # progress must stream through the notebook pipe, not arrive in bursts
_INHERITED_MPLBACKEND = configure_headless_matplotlib()   # before anything can import matplotlib

from src.dataset_io import load_profile, load_yaml  # noqa: E402
from src.integrity import load_manifest, split_sha256, verify_dataset  # noqa: E402
from src.model_loader import chat_template_sha256, library_versions  # noqa: E402
from src.prompts import PROMPT_VERSION, prompt_sha256  # noqa: E402
from src.schema import load_jsonl_strict  # noqa: E402
from src.training import TrainingAbort, attach_lora, config_fingerprint, total_steps, train, validate_config  # noqa: E402
from src.training_data import assert_no_overlap, length_report, prepare_split  # noqa: E402

DIAG_DIR = "artifacts/training_diagnostic"
_T0 = time.time()


def log(msg: str) -> None:
    """Timestamped, flushed progress line (also visible when stdout is a pipe)."""
    el = int(time.time() - _T0)
    print(f"[{time.strftime('%H:%M:%S')} +{el // 60:d}m{el % 60:02d}s] {msg}", flush=True)


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def check_gpu_evidence(cfg: dict) -> list[str]:
    path = cfg["gates"].get("gpu_smoke_test_json")
    if not path:
        return ["gates.gpu_smoke_test_json is not set (Phase 01B T4 smoke test not yet run/recorded)"]
    p = _abs(path)
    if not p.exists():
        return [f"GPU smoke-test evidence not found: {p}"]
    st = json.loads(p.read_text(encoding="utf-8"))
    a, comp = st.get("args", {}), st.get("compliance", {})
    errs = []
    if a.get("debug_cpu_tiny"):
        errs.append("smoke test was a --debug-cpu-tiny run (not GPU evidence)")
    if a.get("model_id") != cfg["model"]["name"] or a.get("revision") != cfg["model"]["revision"]:
        errs.append(f"smoke test model {a.get('model_id')}@{a.get('revision')} != training model")
    if comp.get("technical_gpu_feasibility_natural_length") is not True:
        errs.append("smoke test did not establish technical GPU feasibility")
    if (comp.get("checks") or {}).get("fp16_only_no_bf16") is not True:
        errs.append("smoke test did not confirm the fp16-only recipe")
    t, lo = cfg["training"], cfg["lora"]
    # evidence must be for the SELECTED configuration, not a lighter one (micro-batch 1 evidence cannot approve micro-batch 2)
    if a.get("micro_batch") != t["micro_batch_size"]:
        errs.append(f"smoke test micro-batch {a.get('micro_batch')} != training micro_batch_size {t['micro_batch_size']}")
    if (a.get("max_len") or 0) < t["max_seq_len"]:
        errs.append(f"smoke test max_len {a.get('max_len')} < training max_seq_len {t['max_seq_len']} (worst case not covered)")
    if a.get("grad_accum") != t["gradient_accumulation_steps"]:
        errs.append(f"smoke test grad_accum {a.get('grad_accum')} != training gradient_accumulation_steps "
                    f"{t['gradient_accumulation_steps']} (re-run with --grad-accum)")
    if bool(a.get("grad_ckpt")) != bool(t["gradient_checkpointing"]):
        errs.append(f"smoke test gradient checkpointing {bool(a.get('grad_ckpt'))} != training {bool(t['gradient_checkpointing'])}")
    if (a.get("lora_r"), a.get("lora_alpha")) != (lo["r"], lo["alpha"]) or a.get("lora_dropout") != lo["dropout"]:
        errs.append("smoke test LoRA r/alpha/dropout differ from training")
    if (comp.get("checks") or {}).get("max_len_config_training_ok") is not True:
        errs.append("smoke test did not pass the worst-case (max_len) training check")
    if (comp.get("checks") or {}).get("native_layers_no_hub_kernels") is not True:
        errs.append("smoke test evidence was not produced with native layers (hub kernels disabled); re-run the smoke test")
    if (comp.get("checks") or {}).get("adapter_save_reload_and_tokenizer_ok") is not True:
        errs.append("smoke test adapter save/reload check did not pass")
    return errs


def check_baseline_evidence(cfg: dict, data_root: Path) -> list[str]:
    """Genuine, complete baseline runs for the same model/revision, dataset hashes and inference prompt."""
    errs = []
    base = _abs(cfg["gates"]["baseline_dir"])
    man = load_manifest(data_root)
    for split in cfg["gates"]["required_baseline_splits"]:
        d = base / split
        mp, fp = d / "metrics.json", d / "run_fingerprint.json"
        if not (mp.exists() and fp.exists()):
            errs.append(f"baseline {split}: metrics.json/run_fingerprint.json missing in {d}")
            continue
        m, f = json.loads(mp.read_text(encoding="utf-8")), json.loads(fp.read_text(encoding="utf-8"))
        n_expected = man.get("splits", {}).get(split, {}).get("records")
        checks = {
            "complete (not --limit)": m.get("partial_run") is False and m.get("n_records") == n_expected,
            "same model": f.get("model_name") == cfg["model"]["name"] and f.get("model_revision") == cfg["model"]["revision"],
            "no adapter (true baseline)": f.get("adapter_dir") in (None, ""),
            "same dataset hash": f.get("split_sha256") == split_sha256(data_root, split),
            "same prompt": f.get("prompt_version") == PROMPT_VERSION and f.get("prompt_sha256") == prompt_sha256(),
            "same thinking mode": (f.get("generation") or {}).get("enable_thinking") == cfg["prompt"]["enable_thinking"],
            "raw predictions present": (d / "raw_predictions.jsonl").exists(),
        }
        errs += [f"baseline {split}: {k} check failed" for k, ok in checks.items() if not ok]
    return errs


def check_runtime(cfg: dict) -> list[str]:
    import torch
    errs = []
    need = tuple(int(x) for x in str(cfg["gates"]["min_python"]).split("."))
    if sys.version_info[: len(need)] < need:
        errs.append(f"Python {platform.python_version()} < {cfg['gates']['min_python']}")
    if not torch.cuda.is_available():
        errs.append("CUDA not available (production training needs a GPU)")
    if not cfg["training"]["fp16"] or cfg["model"]["dtype"] != "float16":
        errs.append("production training must use fp16 (training.fp16=true, model.dtype=float16)")
    return errs


def production_gates(cfg: dict, data_root: Path) -> dict:
    g = {"dataset": [f"hash mismatch: {x}" for x in verify_dataset(data_root)], "gpu_evidence": check_gpu_evidence(cfg),
         "baseline_evidence": check_baseline_evidence(cfg, data_root), "runtime": check_runtime(cfg)}
    g["passed"] = not any(g[k] for k in ("dataset", "gpu_evidence", "baseline_evidence", "runtime"))
    return g


def load_tokenizer(cfg: dict, override: str | None, tiny: bool):
    if tiny:
        from src.tiny_model import make_tokenizer
        return make_tokenizer()
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(override or cfg["model"]["name"], revision=None if override else cfg["model"]["revision"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--check-config", action="store_true")
    ap.add_argument("--token-stats", action="store_true")
    ap.add_argument("--tokenizer", help="local tokenizer dir (token stats only)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--diagnostic", action="store_true", help="bypass evidence gates; NON-PRODUCTION; separate output dir")
    ap.add_argument("--tiny-model", action="store_true", help="diagnostic only: tiny random CPU model + char tokenizer")
    ap.add_argument("--max-steps", type=int, help="diagnostic only")
    ap.add_argument("--limit-train", type=int, help="diagnostic only")
    ap.add_argument("--limit-val", type=int, help="diagnostic only")
    ap.add_argument("--output-dir")
    ap.add_argument("--data-root")
    ap.add_argument("--gpu-evidence", help="path to the Phase 01B smoke_test.json (overrides gates.gpu_smoke_test_json)")
    ap.add_argument("--verify-checkpoints", metavar="RUN_DIR", help="re-hash every checkpoint + best adapter in RUN_DIR (e.g. a Drive copy); no model")
    ap.add_argument("--backup", metavar="SPEC", help="external backup: dir:<persistent path> or hf:<user>/<PRIVATE repo>; "
                    "verified before training and after every checkpoint/best adapter")
    ap.add_argument("--allow-temporary-storage", action="store_true",
                    help="production WITHOUT external backup (explicit user decision; everything is lost if the runtime resets)")
    ap.add_argument("--finalize-only", action="store_true", help="finished checkpoint -> loss curve + reload check; never trains")
    ap.add_argument("--restore-backup", metavar="SPEC", help="rebuild <output-dir>/<run-name> from a backup (no model)")
    ap.add_argument("--run-name", help="with --restore-backup")
    a = ap.parse_args(argv)
    if a.restore_backup:
        from src.backup import BackupError, make_backend, restore_run
        if not (a.run_name and a.output_dir):
            ap.error("--restore-backup needs --run-name and --output-dir")
        try:
            rep = restore_run(make_backend(a.restore_backup, a.run_name), Path(a.output_dir) / a.run_name, log)
        except BackupError as e:
            print(json.dumps({"ok": False, "error": str(e)}, indent=1))
            return 10
        print(json.dumps({"ok": True, **rep}, indent=1, default=str))
        return 0
    if a.verify_checkpoints:
        from src.training import BEST_DIR, valid_checkpoints, verify_dir
        run = Path(a.verify_checkpoints)
        ok, bad = valid_checkpoints(run)
        best = run / BEST_DIR
        best_problems = verify_dir(best) if best.exists() else None
        rep = {"intact_checkpoints": [p.name for p in ok], "rejected_checkpoints": bad,
               "best_adapter": "missing" if best_problems is None else (best_problems or "intact"),
               "best_adapter_swap_leftovers": [x.name for x in (best.with_name(BEST_DIR + ".tmp"), best.with_name(BEST_DIR + ".old")) if x.exists()]}
        rep["resumable"] = bool(ok) and not bad and not best_problems
        print(json.dumps(rep, indent=1))
        return 0 if rep["resumable"] else 9
    if not a.config:
        ap.error("--config is required")
    cfg = load_yaml(_abs(a.config))
    if a.gpu_evidence:
        cfg["gates"]["gpu_smoke_test_json"] = a.gpu_evidence
    if (a.tiny_model or a.max_steps or a.limit_train or a.limit_val) and not (a.diagnostic or a.token_stats or a.check_config):
        print("REFUSING: --tiny-model/--max-steps/--limit-* are diagnostic-only (add --diagnostic)", file=sys.stderr)
        return 2
    if a.max_steps:
        cfg["training"]["max_steps"] = a.max_steps
    if a.tiny_model:
        cfg["model"]["dtype"], cfg["training"]["fp16"] = "float32", False
        cfg["training"]["max_seq_len"] = 4096  # char-level tiny tokenizer: ~4x more tokens than Qwen's BPE
        cfg["evaluation"]["reload_logit_tolerance"] = 1e-4  # CPU fp32
    errs = validate_config(cfg)
    if errs:
        print("INVALID CONFIG:\n  " + "\n  ".join(errs), file=sys.stderr)
        return 2
    _, _, _, layout = load_profile(cfg["data"]["profile"], a.data_root)
    bad = verify_dataset(layout.root)
    if bad:
        print(f"REFUSING: frozen dataset hash mismatch: {bad}", file=sys.stderr)
        return 3
    train_recs = load_jsonl_strict(layout.split_file("train"))
    val_recs = load_jsonl_strict(layout.split_file("validation"))
    test_inputs = [r["input"] for r in load_jsonl_strict(layout.split_file("test"))]  # inputs only: leakage guard
    leak = assert_no_overlap(train_recs, val_recs, test_inputs)
    del test_inputs

    if a.check_config:
        g = production_gates(cfg, layout.root)
        print(json.dumps({"config_valid": True, "dataset_hashes_ok": True, "leakage_check": leak,
                          "n_train": len(train_recs), "n_validation": len(val_recs),
                          "total_optimizer_steps": total_steps(cfg, len(train_recs)), "production_gates": g}, indent=1))
        return 0

    tok = load_tokenizer(cfg, a.tokenizer, a.tiny_model)
    if a.token_stats:
        rep = {"tokenizer": f"{cfg['model']['name']}@{cfg['model']['revision']}", "tokenizer_source": "local copy of the pinned files" if a.tokenizer else "hub",
               "tiny_tokenizer": a.tiny_model,  # local paths are never recorded (privacy)
               "chat_template_sha256": chat_template_sha256(tok), "prompt_version": PROMPT_VERSION, "prompt_sha256": prompt_sha256(),
               "configured_max_seq_len": cfg["training"]["max_seq_len"], "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "note": "train + validation only (test lengths are not used for any setting)"}
        for split, recs in (("train", train_recs), ("validation", val_recs)):
            exs, _ = prepare_split(tok, recs, 10**6, split, cfg["prompt"]["enable_thinking"])
            r = length_report(exs, cfg["training"]["max_seq_len"])
            r["boundary_consistent_all"] = all(e.boundary_consistent for e in exs)
            for lim in (512, 640, 768, 1024):
                r[f"n_over_{lim}"] = sum(e.length > lim for e in exs)
            rep[split] = r
        out = _abs("artifacts/analysis/token_length_stats.json")
        if a.tiny_model:
            out = _abs(DIAG_DIR) / "token_length_stats.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(json.dumps({s: {k: rep[s][k] for k in ("total", "n_over_max_seq_len", "headroom_tokens")} for s in ("train", "validation")}))
        print(f"wrote {out}")
        return 0 if all(rep[s]["n_over_max_seq_len"] == 0 for s in ("train", "validation")) else 4

    # ------------------------------------------------------------------ gates
    if a.diagnostic:
        gates = {"bypassed": True, "reason": "--diagnostic (NON-PRODUCTION run, never evidence of training results)"}
        out_dir = _abs(a.output_dir or DIAG_DIR) / cfg["run_name"]
        if _abs(cfg["output_dir"]) in out_dir.parents or out_dir == _abs(cfg["output_dir"]):
            print("REFUSING: diagnostic runs may not write into the production output dir", file=sys.stderr)
            return 2
        if a.limit_train:
            train_recs = train_recs[: a.limit_train]
        if a.limit_val:
            val_recs = val_recs[: a.limit_val]
    else:
        gates = production_gates(cfg, layout.root)
        if not gates["passed"]:
            print("REFUSING production training; failed gates:\n" + json.dumps(gates, indent=1), file=sys.stderr)
            return 5
        out_dir = _abs(a.output_dir or cfg["output_dir"]) / cfg["run_name"]
        if not a.backup and not a.allow_temporary_storage:
            print("REFUSING production training without verified external backup: pass --backup dir:<Drive path> or "
                  "hf:<user>/<private repo> (or, only as an explicit decision, --allow-temporary-storage)", file=sys.stderr)
            return 5
    log(f"[init] gates {'BYPASSED (diagnostic)' if a.diagnostic else 'passed'}; run dir {out_dir}")
    if _INHERITED_MPLBACKEND:
        log(f"[init] overrode inherited MPLBACKEND={_INHERITED_MPLBACKEND!r} -> Agg (headless)")
    backup = None
    if a.backup:
        from src.backup import BackupError, ExternalBackup, make_backend
        try:
            backend = make_backend(a.backup, cfg["run_name"])
            chk = backend.check()
        except Exception as e:  # noqa: BLE001 - any failure here means "no verified external storage"
            print(f"REFUSING: external backup storage is not usable ({type(e).__name__}: {e}). Fix storage or choose "
                  "another backend; see docs/COLAB_RUNBOOK.md", file=sys.stderr)
            return 10
        local_has_ckpt = (out_dir / "checkpoints").exists() and any((out_dir / "checkpoints").glob("step-*"))
        remote = backend.list_dirs("checkpoints")
        if remote and not local_has_ckpt and not a.finalize_only:
            print(f"REFUSING: the backup already holds checkpoints {remote} for run '{cfg['run_name']}' but {out_dir} has none. "
                  "Restore them first (--restore-backup) so the run resumes, or use a new run name; a fresh run would "
                  "overwrite a recoverable backup.", file=sys.stderr)
            return 10
        out_dir.mkdir(parents=True, exist_ok=True)
        backup = ExternalBackup(backend, out_dir, keep_checkpoints=cfg["checkpointing"]["save_total_limit"], log=log)
        log(f"[init] external backup verified: {chk}")
    elif not a.diagnostic:
        log("[init] WARNING: --allow-temporary-storage: NO external backup; a runtime reset loses this run")

    import torch
    from src.model_loader import resolve_device
    device = "cpu" if a.tiny_model else resolve_device(cfg["model"].get("device", "auto"))
    ms = cfg["training"]["max_seq_len"]
    log("[init] tokenizing train/validation")
    train_ex, train_rep = prepare_split(tok, train_recs, ms, "train", cfg["prompt"]["enable_thinking"])
    val_ex, val_rep = prepare_split(tok, val_recs, ms, "validation", cfg["prompt"]["enable_thinking"])

    def base_factory():
        if a.tiny_model:
            from src.tiny_model import make_model
            return make_model(tok, seed=cfg["training"]["seed"])
        from src.model_loader import load_model
        m = cfg["model"]
        lm = load_model(m["name"], m["revision"], m["dtype"], device)
        return lm.model

    torch.manual_seed(cfg["training"]["seed"])
    log(f"[init] {len(train_ex)} train / {len(val_ex)} validation examples; loading base model on {device}")
    base = base_factory()
    resolved = getattr(base.config, "_commit_hash", None)
    if not a.tiny_model and resolved and resolved != cfg["model"]["revision"]:
        print(f"REFUSING: loaded revision {resolved} != pinned {cfg['model']['revision']}", file=sys.stderr)
        return 6
    model, lora = attach_lora(base, cfg, revision=None if a.tiny_model else cfg["model"]["revision"])
    model.to(device)
    fp = config_fingerprint(cfg, {"train_sha256": split_sha256(layout.root, "train"),
                                  "validation_sha256": split_sha256(layout.root, "validation"),
                                  "prompt_version": PROMPT_VERSION, "prompt_sha256": prompt_sha256(),
                                  "chat_template_sha256": chat_template_sha256(tok), "vocab_size": len(tok),
                                  "n_train": len(train_ex), "n_validation": len(val_ex),
                                  "mode": "diagnostic" if a.diagnostic else "production", "tiny_model": a.tiny_model})
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"mode": "DIAGNOSTIC (non-production)" if a.diagnostic else "production", "utc_start": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config": cfg, "fingerprint": fp, "gates": gates, "leakage_check": leak, "token_lengths": {"train": train_rep, "validation": val_rep},
            "lora": lora["report"], "resolved_model_commit": resolved, "device": device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "python": platform.python_version(),
            "platform": platform.platform(), "libraries": library_versions(), "cli": vars(a)}
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    (out_dir / "trainable_parameters.json").write_text(json.dumps(lora["report"], indent=1, default=str), encoding="utf-8")
    log(f"[init] LoRA attached ({lora['report']['trainable_params']} trainable params); starting "
        f"{'FINALIZATION ONLY' if a.finalize_only else 'training'}")
    from src.backup import BackupError
    try:
        summary = train(cfg, model, tok, train_ex, val_ex, out_dir, fingerprint=fp, device=device,
                        resume=a.resume or a.finalize_only, base_factory=base_factory, log=log, backup=backup,
                        finalize_only=a.finalize_only)
    except TrainingAbort as e:
        print(f"TRAINING ABORTED: {e}", file=sys.stderr, flush=True)
        return 7
    except BackupError as e:
        print(f"EXTERNAL BACKUP FAILED (local run dir kept; fix storage, then --resume): {e}", file=sys.stderr, flush=True)
        return 10
    summary["mode"] = meta["mode"]
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    if backup is not None:
        try:
            backup.run_files()
        except BackupError as e:
            print(f"EXTERNAL BACKUP FAILED for the final run files: {e}", file=sys.stderr, flush=True)
            return 10
    print(json.dumps({k: summary.get(k) for k in ("mode", "global_step", "best_step", "best_val_loss", "skipped_steps",
                                                   "finished", "early_stopped", "adapter_reload_check", "finalization",
                                                   "complete")}, default=str), flush=True)
    if summary.get("complete"):
        return 0
    if (summary.get("adapter_reload_check") or {}).get("ok") is False or summary.get("best_adapter_integrity_errors"):
        return 8
    return 11


if __name__ == "__main__":
    raise SystemExit(main())
