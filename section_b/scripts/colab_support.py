"""Helper commands for notebooks/master_gpu_execution.ipynb (the notebook only orchestrates; logic lives here, testable offline).

  env | storage-check | verify-source | gpu-check | make-config | check-smoke | freeze-env | report-baseline |
  approve-inference | gpu-idle | export | restore

Every subcommand prints ONE JSON document on stdout and exits non-zero when its acceptance gate fails.
Nothing here downloads model weights or trains.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROFILES = {  # name -> (model repo, revision, micro_batch, grad_accum, grad_ckpt)
    "2x8": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", 2, 8, False),
    "1x16": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", 1, 16, False),
    "1x16_gc": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", 1, 16, True),
    "0.6b": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", 2, 8, False),   # needs explicit user approval
}
# per-archive size cap for any single file: the full Qwen3-1.7B weights (~3.4 GiB fp16) can never fit under these
CAP_EVIDENCE, CAP_ADAPTER, CAP_CHECKPOINT = 50 * 2**20, 200 * 2**20, 600 * 2**20
FORBIDDEN_EXPORT = ("*.bin", "*.pth", "*.ckpt", "*.gguf", ".env", ".env.*", "*.pem", "*.key", "hf_token*", "*.pyc")
WEIGHT_PATTERNS = ("*.safetensors", "*.pt")      # allowed only in the adapter / checkpoint archives
SECRET_RE = [re.compile(p) for p in (r"hf_[A-Za-z0-9]{30,}", r"sk-ant-[A-Za-z0-9_\-]{20,}", r"ghp_[A-Za-z0-9]{30,}",
                                     r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----")]


def _load_script(name: str):
    """Import scripts/<name>.py by path (a pip-installed top-level `scripts` package must not shadow ours)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"dd_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def out(obj: dict, ok: bool = True) -> int:
    print(json.dumps(obj, indent=1, default=str))
    return 0 if ok else 1


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _smi(query: str) -> list[list[str]] | None:
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return [[c.strip() for c in line.split(",")] for line in r.stdout.strip().splitlines() if line.strip()]


# ------------------------------------------------------------------------------------------------ env / storage
def cmd_env(a) -> int:
    rows = _smi("name,driver_version,memory.total,memory.used,compute_cap")
    gpu = None
    if rows:
        n, drv, tot, used, cap = rows[0]
        gpu = {"name": n, "driver": drv, "memory_total_mib": float(tot), "memory_used_mib": float(used), "compute_cap": cap,
               "is_t4": "T4" in n}
    info = {"utc": now(), "python": platform.python_version(), "python_is_3_11": sys.version_info[:2] == (3, 11),
            "executable": sys.executable, "platform": platform.platform(), "gpu": gpu,
            "colab": "COLAB_RELEASE_TAG" in os.environ or Path("/content").exists(), "cpu_count": os.cpu_count()}
    info["ok"] = bool(gpu)
    return out(info, bool(gpu))


def cmd_storage_check(a) -> int:
    """Write -> fsync -> read back -> hash a test file in the target dir (a mounted Drive may fail or be slow)."""
    d = Path(a.path)
    rep: dict = {"path": str(d), "is_mount": os.path.ismount(d) if d.exists() else False}
    try:
        d.mkdir(parents=True, exist_ok=True)
        blob = secrets.token_bytes(a.mib * 2**20)
        f = d / f".storage_check_{secrets.token_hex(4)}.bin"
        t0 = time.perf_counter()
        with open(f, "wb") as fh:
            fh.write(blob)
            fh.flush()
            os.fsync(fh.fileno())
        t1 = time.perf_counter()
        ok = hashlib.sha256(f.read_bytes()).hexdigest() == hashlib.sha256(blob).hexdigest()
        f.unlink()
        rep.update({"write_read_roundtrip_ok": ok, "write_mib_per_s": round(a.mib / max(t1 - t0, 1e-6), 1)})
        usage = shutil.disk_usage(d)
        rep["free_gib"] = round(usage.free / 2**30, 2)
        rep["ok"] = ok and usage.free > 3 * 2**30
        if usage.free <= 3 * 2**30:
            rep["error"] = "less than 3 GiB free"
    except OSError as e:
        rep.update({"ok": False, "error": f"{type(e).__name__}: {e}"})
    return out(rep, rep["ok"])


# ------------------------------------------------------------------------------------------------ source identity
def cmd_verify_source(a) -> int:
    msz = _load_script("make_source_zip")
    zsha, verify_dir = msz.sha256_file, msz.verify_dir
    root = Path(a.root)
    rep: dict = {"root": str(root)}
    errors: list[str] = []
    if a.zip:
        z = zsha(Path(a.zip))
        rep["zip_sha256"] = z
        if a.expect_zip_sha256 and z != a.expect_zip_sha256.lower():
            errors.append(f"zip sha256 {z} != expected {a.expect_zip_sha256}")
    src = verify_dir(root)
    rep["source"] = src
    if not src["ok"]:
        errors.append(f"source files differ from SOURCE_MANIFEST.json: {src.get('error') or {k: src[k] for k in ('missing', 'changed', 'unexpected_extra')}}")
    if a.expect_commit and src.get("git_commit") != a.expect_commit:
        errors.append(f"commit {src.get('git_commit')} != expected {a.expect_commit}")
    if src.get("git_dirty") and not a.allow_dirty:
        errors.append("snapshot was built from a DIRTY working tree (pass --allow-dirty to accept; recorded as such)")
    # frozen dataset: every file listed in DATASET_MANIFEST.json (stdlib only; the venv may not exist yet)
    dm = root / "data" / "DATASET_MANIFEST.json"
    if dm.exists():
        man = json.loads(dm.read_text(encoding="utf-8"))
        bad = [k for k, h in man["sha256"].items() if not (root / "data" / k).exists() or sha256_file(root / "data" / k) != h]
        rep["dataset"] = {"files_checked": len(man["sha256"]), "mismatch": bad,
                          "train": man["sha256"]["train.jsonl"][:12], "validation": man["sha256"]["validation.jsonl"][:12],
                          "test": man["sha256"]["test.jsonl"][:12]}
        if bad:
            errors.append(f"frozen dataset hash mismatch: {bad}")
    else:
        errors.append("data/DATASET_MANIFEST.json missing")
    rep["errors"], rep["ok"] = errors, not errors
    return out(rep, not errors)


def cmd_verify_github(a) -> int:
    r = subprocess.run(["git", "-C", a.root, "rev-parse", "HEAD"], capture_output=True, text=True)
    head = r.stdout.strip()
    st = subprocess.run(["git", "-C", a.root, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    ok = bool(re.fullmatch(r"[0-9a-f]{40}", a.expect_commit)) and head == a.expect_commit and not st
    return out({"head": head, "expected": a.expect_commit, "clean": not st, "ok": ok,
                "error": None if ok else "HEAD != pinned commit, commit is not a full 40-hex sha, or the tree is dirty"}, ok)


# ------------------------------------------------------------------------------------------------ GPU
def cmd_gpu_check(a) -> int:
    """Real CUDA work on the T4: fp16 matmul, backward, autocast+GradScaler step, arch list — not just torch.cuda.is_available()."""
    rep: dict = {"python": platform.python_version(), "python_is_3_11": sys.version_info[:2] == (3, 11)}
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return out({**rep, "ok": False, "error": f"torch import failed: {type(e).__name__}: {e}"}, False)
    rep.update({"torch": torch.__version__, "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available()})
    errors: list[str] = []
    if not torch.cuda.is_available():
        return out({**rep, "ok": False, "error": "torch.cuda.is_available() is False (CPU wheel installed, or no GPU/driver)"}, False)
    p = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    rep.update({"gpu": p.name, "capability": list(cap), "total_gib": round(p.total_memory / 2**30, 2), "arch_list": torch.cuda.get_arch_list()})
    if "T4" not in p.name and not a.allow_non_t4:
        errors.append(f"GPU is {p.name}, not a T4 (pass --allow-non-t4 for a non-compliant diagnostic)")
    if cap != (7, 5) and "T4" in p.name:
        errors.append(f"T4 expected compute capability 7.5, got {cap}")
    if not any(x in ("sm_75", "compute_75") for x in rep["arch_list"]):
        errors.append(f"this torch build has no sm_75 kernels: {rep['arch_list']}")
    try:
        dev = torch.device("cuda")
        x = torch.randn(512, 512, device=dev, dtype=torch.float16)
        y = x @ x
        lin = torch.nn.Linear(256, 256).to(dev)
        opt = torch.optim.AdamW(lin.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda")
        z = torch.randn(32, 256, device=dev)
        before = lin.weight.detach().clone()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = lin(z).float().pow(2).mean()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        rep["fp16_matmul_finite"] = bool(torch.isfinite(y).all())
        rep["autocast_backward_step_ok"] = bool(torch.isfinite(loss) and not torch.equal(before, lin.weight.detach()))
        rep["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        if not (rep["fp16_matmul_finite"] and rep["autocast_backward_step_ok"]):
            errors.append("CUDA fp16 compute / autocast training step produced non-finite values or no update")
    except Exception as e:  # noqa: BLE001
        errors.append(f"CUDA operation failed: {type(e).__name__}: {e}")
    rep["errors"], rep["ok"] = errors, not errors
    return out(rep, not errors)


def cmd_gpu_idle(a) -> int:
    rows = _smi("memory.used,memory.total")
    if rows is None:
        return out({"ok": False, "error": "nvidia-smi unavailable"}, False)
    used = float(rows[0][0])
    ok = used <= a.max_mib
    return out({"memory_used_mib": used, "memory_total_mib": float(rows[0][1]), "max_allowed_mib": a.max_mib, "ok": ok,
                "error": None if ok else "GPU memory still in use: another process holds the GPU (restart the runtime or kill the process)"}, ok)


# ------------------------------------------------------------------------------------------------ configs
def cmd_make_config(a) -> int:
    from src.dataset_io import load_yaml
    import yaml
    if a.profile not in PROFILES:
        return out({"ok": False, "error": f"unknown profile {a.profile}; choose {sorted(PROFILES)}"}, False)
    if a.profile == "0.6b" and not a.user_approved_0p6b:
        return out({"ok": False, "error": "Qwen3-0.6B is a fallback that needs explicit user approval (--user-approved-0p6b); "
                    "the primary model and its memory fallbacks (1x16, 1x16_gc) must be tried first"}, False)
    name, rev, mb, ga, gc = PROFILES[a.profile]
    tr = load_yaml(ROOT / "configs/training.yaml")
    bl = load_yaml(ROOT / "configs/baseline.yaml")
    persist = Path(a.persist_root)
    for c in (tr, bl):
        c["model"]["name"], c["model"]["revision"] = name, rev
    tr["training"].update({"micro_batch_size": mb, "gradient_accumulation_steps": ga, "gradient_checkpointing": gc})
    tr["run_name"] = f"{name.split('/')[-1].lower()}-lora-r{tr['lora']['r']}" + ("-gc" if gc else "") + f"-mb{mb}"
    bl["run_name"] = f"baseline-{name.split('/')[-1].lower()}"
    bl["output_dir"] = str(persist / "baseline")
    tr["output_dir"] = str(persist / "training")
    tr["gates"]["baseline_dir"] = str(persist / "baseline")
    tr["gates"]["gpu_smoke_test_json"] = None          # filled by the notebook after the smoke test passes
    outd = Path(a.out_dir)
    outd.mkdir(parents=True, exist_ok=True)
    (outd / "training.yaml").write_text(yaml.safe_dump(tr, sort_keys=False), encoding="utf-8")
    (outd / "baseline.yaml").write_text(yaml.safe_dump(bl, sort_keys=False), encoding="utf-8")
    t = tr["training"]
    smoke_args = ["--model-id", name, "--revision", rev, "--max-len", str(t["max_seq_len"]), "--micro-batch", str(mb),
                  "--grad-accum", str(ga), "--lr", str(t["learning_rate"]), "--lora-r", str(tr["lora"]["r"]),
                  "--lora-alpha", str(tr["lora"]["alpha"]), "--lora-dropout", str(tr["lora"]["dropout"]),
                  "--seed", str(t["seed"])] + (["--grad-ckpt"] if gc else [])
    from src.training import validate_config
    problems = validate_config(tr)
    sel = {"profile": a.profile, "model": name, "revision": rev, "micro_batch": mb, "grad_accum": ga, "effective_batch": mb * ga,
           "gradient_checkpointing": gc, "max_seq_len": t["max_seq_len"], "fp16": t["fp16"], "smoke_args": smoke_args,
           "training_config": str(outd / "training.yaml"), "baseline_config": str(outd / "baseline.yaml"), "run_name": tr["run_name"],
           "persist_root": str(persist), "config_problems": problems, "created_utc": now()}
    (outd / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    sel["ok"] = not problems
    return out(sel, not problems)


# ------------------------------------------------------------------------------------------------ smoke test gate (01B/01C)
def _g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def summarize_smoke(st: dict) -> dict:
    s = st.get("stages", {})
    nat, mx = _g(s, "train", "result", "natural_length_measured", default={}), _g(s, "train", "result", "max_len_config", "measured", default={})
    return {
        "overall": st.get("overall"), "gpu": _g(s, "env", "result", "gpu_name"), "is_t4": _g(s, "env", "result", "is_t4"),
        "python": _g(s, "env", "result", "python"), "python_is_3_11": _g(s, "env", "result", "python_is_3_11"),
        "torch": _g(s, "env", "result", "torch"), "cuda_runtime": _g(s, "env", "result", "cuda_runtime"),
        "model_revision_check": _g(s, "model_lora", "result", "revision_check"),
        "params": {k: _g(s, "model_lora", "result", k) for k in ("total_params_base", "trainable_params_counted", "trainable_params_expected_from_modules",
                                                                 "counts_match", "trainable_pct", "trainable_dtypes", "lora_B_zero_at_init")},
        "precision": _g(s, "train", "result", "precision"),
        "finite_loss_and_grads": {"natural": [nat.get("all_losses_finite"), nat.get("all_grads_finite_nonskipped")],
                                  "max_len_config": [mx.get("all_losses_finite"), mx.get("all_grads_finite_nonskipped")]},
        "gpu_memory_gib_natural_peak": _g(nat, "memory", "peak_allocated_gib"), "gpu_memory_gib_max_len_config_peak": _g(mx, "memory", "peak_allocated_gib"),
        "throughput_natural": {k: nat.get(k) for k in ("mean_step_seconds", "samples_per_second", "tokens_nonpad_per_second")},
        "throughput_max_len_config": {k: mx.get(k) for k in ("mean_step_seconds", "samples_per_second", "tokens_padded_per_second")},
        "verdict_natural": _g(s, "train", "result", "verdict_natural", "passed"),
        "verdict_max_len_config": _g(s, "train", "result", "verdict_max_len_config", "passed"),
        "full_run_estimate_hours(ESTIMATE, smoke prompt is shorter than the real prompt)": _g(s, "train", "result", "full_run_estimate"),
        "adapter_reload": {k: _g(s, "persistence", "result", k) for k in ("logits_match", "logits_max_abs_diff", "generated_ids_identical")} |
                          {"tokenizer_ok": _g(s, "persistence", "result", "tokenizer_reload", "ok")},
        "compliance": st.get("compliance"), "stage_status": {k: v.get("status") for k, v in s.items()}}


def cmd_check_smoke(a) -> int:
    check_gpu_evidence = _load_script("train").check_gpu_evidence
    from src.dataset_io import load_yaml
    st = json.loads(Path(a.smoke_json).read_text(encoding="utf-8"))
    cfg = load_yaml(Path(a.config))
    cfg["gates"]["gpu_smoke_test_json"] = str(a.smoke_json)
    errors = list(check_gpu_evidence(cfg))
    comp = st.get("compliance") or {}
    if st.get("overall") != "pass":
        errors.append(f"smoke test overall status is {st.get('overall')!r}, not 'pass'")
    if comp.get("assignment_compliance") != "full":
        errors.append(f"assignment compliance is {comp.get('assignment_compliance')!r}: failed={comp.get('failed_checks')} unresolved={comp.get('unresolved_checks')}")
    rep = summarize_smoke(st)
    rep["errors"], rep["ok"] = errors, not errors
    return out(rep, not errors)


def cmd_freeze_env(a) -> int:
    """Phase 01C: snapshot the verified environment and check every `==` pin in requirements.txt against what is installed."""
    import importlib.metadata as md
    outd = Path(a.out_dir)
    outd.mkdir(parents=True, exist_ok=True)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    if not freeze.strip():   # uv venvs have no pip: ask uv
        try:
            freeze = subprocess.run(["uv", "pip", "freeze", "--python", sys.executable], capture_output=True, text=True).stdout
        except OSError:
            freeze = ""
    (outd / "pip_freeze_colab.txt").write_text(freeze, encoding="utf-8")
    mism, missing = [], []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s#;]+)", line.strip())
        if not m:
            continue
        try:
            have = md.version(m.group(1))
        except md.PackageNotFoundError:
            missing.append(m.group(1))
            continue
        if have.split("+")[0] != m.group(2):          # local labels (+cu132 / +cpu) are build variants of the same release
            mism.append(f"{m.group(1)}: pinned {m.group(2)} installed {have}")
    rep = {"utc": now(), "python": platform.python_version(), "python_is_3_11": sys.version_info[:2] == (3, 11),
           "n_frozen": len(freeze.splitlines()), "freeze_sha256": hashlib.sha256(freeze.encode()).hexdigest(),
           "requirements_sha256": sha256_file(ROOT / "requirements.txt"), "pin_mismatches": mism, "pins_not_installed": missing,
           "packages": {n: (md.version(n) if n else None) for n in ("torch", "transformers", "peft", "accelerate", "tokenizers", "pydantic", "safetensors") if _has(n)}}
    rep["ok"] = rep["python_is_3_11"] and not mism and not missing and rep["n_frozen"] > 5
    (outd / "environment_lock.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    rep["note"] = ("pip_freeze_colab.txt is evidence of the VERIFIED environment; promoting these versions into requirements.txt "
                   "(Phase 01C) is a separate, reviewed commit")
    return out(rep, rep["ok"])


def _has(n: str) -> bool:
    import importlib.metadata as md
    try:
        md.version(n)
        return True
    except md.PackageNotFoundError:
        return False


# ------------------------------------------------------------------------------------------------ baseline reporting / approval
def _load_baseline(d: Path, split: str) -> tuple[dict, dict]:
    m = json.loads((d / split / "metrics.json").read_text(encoding="utf-8"))
    fp = json.loads((d / split / "run_fingerprint.json").read_text(encoding="utf-8"))
    return m, fp


def cmd_report_baseline(a) -> int:
    m, fp = _load_baseline(Path(a.dir), a.split)
    h, g, sp = m["headline"], m["generation_diagnostics"], m.get("inference_speed")
    strict = m["metrics"]["strict"]
    rep = {"split": a.split, "n_records": m["n_records"], "partial_run": m["partial_run"],
           "json_validity_rate(raw, strict)": h["valid_json_rate"], "schema_validity_rate": h["schema_valid_rate"],
           "field_f1_micro(strict)": h["field_f1_micro"], "exact_match(strict)": h["exact_match"],
           "intent_macro_f1": h["intent_macro_f1"], "sentiment_macro_f1": h["sentiment_macro_f1"],
           "recovered_normalized_exact_match(secondary)": _g(m, "metrics", "recovered_normalized", "exact_match"),
           "n_repaired_by_recovery": _g(m, "metrics", "recovered_normalized", "n_repaired"),
           "truncation_rate(max_new_tokens)": g["truncation_rate"], "eos_completion_rate": g["eos_completion_rate"],
           "generation_error_rate": g["generation_error_rate"], "truncated_but_schema_valid": g["truncated_but_schema_valid"],
           "new_tokens": g["new_tokens"], "inference_speed": sp, "n_failed_records": m["n_failed_records"],
           "by_language_exact_match": {k: v["exact_match"] for k, v in (strict.get("by_language") or {}).items()},
           "settings": {"model": fp.get("model_name"), "revision": fp.get("model_revision"), "dtype": fp.get("dtype"),
                        "generation": fp.get("generation"), "prompt_sha256": (fp.get("prompt_sha256") or "")[:12]},
           "read_me": "strict metrics are the headline; a high truncation rate means max_new_tokens must be raised BEFORE approval"}
    return out(rep)


def cmd_approve_inference(a) -> int:
    d = Path(a.dir)
    m, fp = _load_baseline(d, "validation")
    g = m["generation_diagnostics"]
    errors = []
    if m["partial_run"] or m["n_records"] != a.expect_records:
        errors.append(f"validation run is partial or has {m['n_records']} records (need the full {a.expect_records})")
    if g["generation_error_rate"]:
        errors.append(f"{g['finish_reasons'].get('error')} generation errors")
    if g["truncation_rate"] and not a.accept_truncation:
        errors.append(f"truncation_rate {g['truncation_rate']:.3f} > 0: raise max_new_tokens and re-run validation, or pass --accept-truncation")
    rec = {"kind": "inference_settings_approval", "approved_split": "validation", "approved_utc": now(), "approved_by": a.approved_by,
           "note": a.note, "fingerprint": fp, "validation_headline": m["headline"], "truncation_rate": g["truncation_rate"],
           "accepted_truncation": bool(a.accept_truncation and g["truncation_rate"]), "eos_completion_rate": g["eos_completion_rate"],
           "statement": "Inference settings were reviewed on VALIDATION results only; the test split was not used to choose them."}
    if not errors:
        (d / "inference_approval.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return out({"ok": not errors, "errors": errors, "written": None if errors else str(d / "inference_approval.json"),
                "approval": rec if not errors else None}, not errors)


# ------------------------------------------------------------------------------------------------ export / restore
def _forbidden(rel: str, allow_weights: bool) -> str | None:
    import fnmatch
    name = rel.split("/")[-1]
    for g in FORBIDDEN_EXPORT:
        if fnmatch.fnmatch(name, g):
            return g
    if not allow_weights and any(fnmatch.fnmatch(name, g) for g in WEIGHT_PATTERNS):
        return "weights/tensors belong in the adapter or checkpoint archive only"
    if any(p in ("__pycache__", ".cache", ".venv", "hf_cache", "wandb") for p in rel.split("/")):
        return "cache/venv dir"
    return None


def _add_tree(z: zipfile.ZipFile, base: Path, arc_prefix: str, manifest: dict, skipped: list, *, allow_weights: bool,
              max_bytes: int, skip_components: tuple[str, ...] = ()) -> None:
    if not base.exists():
        return
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(base).as_posix()
        if any(part in skip_components for part in rel.split("/")):
            continue
        bad = _forbidden(rel, allow_weights)
        if bad is None and p.stat().st_size > max_bytes:
            bad = f"{p.stat().st_size / 2**20:.0f} MiB > cap {max_bytes // 2**20} MiB (looks like model weights)"
        if bad is None and p.suffix in (".json", ".jsonl", ".txt", ".yaml", ".md", ".log", ".csv"):
            if any(r.search(p.read_text(encoding="utf-8", errors="ignore")) for r in SECRET_RE):
                bad = "credential-like content"
        if bad:
            skipped.append(f"{arc_prefix}/{rel}: {bad}")
            continue
        arc = f"{arc_prefix}/{rel}"
        z.write(p, arc)
        manifest[arc] = {"size": p.stat().st_size, "sha256": sha256_file(p)}


def cmd_export(a) -> int:
    outd = Path(a.out_dir)
    outd.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    persist, run = Path(a.persist_root), Path(a.training_run) if a.training_run else None
    made, skipped = {}, []

    def finish(zp: Path, manifest: dict, kind: str) -> None:
        with zipfile.ZipFile(zp, "a", zipfile.ZIP_DEFLATED) as z:
            z.writestr("ARCHIVE_MANIFEST.json", json.dumps({"kind": kind, "created_utc": now(), "files": manifest}, indent=1))
        made[kind] = {"path": str(zp), "bytes": zp.stat().st_size, "sha256": sha256_file(zp), "n_files": len(manifest)}

    if a.kind in ("evidence", "all"):
        zp, man = outd / f"dd_evidence_{ts}.zip", {}
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            # checkpoints and adapters have their own archives; evidence stays small and weight-free
            _add_tree(z, persist, "persist", man, skipped, allow_weights=False, max_bytes=CAP_EVIDENCE,
                      skip_components=("checkpoints", "best_adapter", "exports"))
            if a.selected_config_dir:
                _add_tree(z, Path(a.selected_config_dir), "configs_selected", man, skipped, allow_weights=False, max_bytes=CAP_EVIDENCE)
            if a.source_manifest and Path(a.source_manifest).exists():
                z.write(a.source_manifest, "SOURCE_MANIFEST.json")
                man["SOURCE_MANIFEST.json"] = {"size": Path(a.source_manifest).stat().st_size, "sha256": sha256_file(Path(a.source_manifest))}
        finish(zp, man, "evidence")
    if a.kind in ("adapter", "all") and run:
        best = run / "best_adapter"
        problems = _verify_adapter(best)
        if problems:
            return out({"ok": False, "error": f"best adapter not intact, refusing to export: {problems[:3]}"}, False)
        zp, man = outd / f"dd_best_adapter_{ts}.zip", {}
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            _add_tree(z, best, "best_adapter", man, skipped, allow_weights=True, max_bytes=CAP_ADAPTER)
            for n in ("training_summary.json", "loss_curve.png", "loss_history.json", "run_metadata.json", "trainable_parameters.json"):
                if (run / n).exists():
                    z.write(run / n, f"run/{n}")
                    man[f"run/{n}"] = {"size": (run / n).stat().st_size, "sha256": sha256_file(run / n)}
        finish(zp, man, "adapter")
    if a.kind in ("checkpoints", "all") and run:
        from src.training import valid_checkpoints
        ok, bad = valid_checkpoints(run)
        if not ok:
            return out({"ok": False, "error": f"no intact checkpoint to export (rejected: {sorted(bad)})"}, False)
        zp, man = outd / f"dd_resume_checkpoints_{ts}.zip", {}
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for ck in ok[-a.keep_checkpoints:]:
                _add_tree(z, ck, f"checkpoints/{ck.name}", man, skipped, allow_weights=True, max_bytes=CAP_CHECKPOINT)
            _add_tree(z, run / "best_adapter", "best_adapter", man, skipped, allow_weights=True, max_bytes=CAP_CHECKPOINT)
            for n in ("train_log.jsonl", "run_metadata.json", "schedule.json", "loss_history.json"):
                if (run / n).exists():
                    z.write(run / n, n)
                    man[n] = {"size": (run / n).stat().st_size, "sha256": sha256_file(run / n)}
        finish(zp, man, "checkpoints")
    return out({"ok": bool(made), "archives": made, "skipped_files": skipped[:20], "n_skipped": len(skipped),
                "warning": "Colab local storage is TEMPORARY: download these archives (or keep them on Drive) before the runtime ends"}, bool(made))


def _verify_adapter(best: Path) -> list[str]:
    from src.training import verify_dir
    return verify_dir(best) if best.exists() else [f"{best} missing"]


def cmd_restore(a) -> int:
    """Extract a checkpoints archive into DEST (a training run dir), verify every hash, then verify checkpoints + best adapter."""
    from src.training import valid_checkpoints
    dest = Path(a.dest)
    errors = []
    with zipfile.ZipFile(a.zip) as z:
        man = json.loads(z.read("ARCHIVE_MANIFEST.json"))
        if man.get("kind") != "checkpoints":
            return out({"ok": False, "error": f"archive kind is {man.get('kind')!r}, expected 'checkpoints'"}, False)
        for name in z.namelist():
            tgt = (dest / name).resolve()
            if name != "ARCHIVE_MANIFEST.json" and (dest.resolve() not in tgt.parents):
                return out({"ok": False, "error": f"unsafe path in archive: {name}"}, False)
        z.extractall(dest)
    for rel, m in man["files"].items():
        f = dest / rel
        if not f.is_file() or sha256_file(f) != m["sha256"]:
            errors.append(f"{rel}: missing or hash mismatch after extraction")
    ok, bad = valid_checkpoints(dest)
    best_problems = _verify_adapter(dest / "best_adapter") if (dest / "best_adapter").exists() else []
    if bad:
        errors.append(f"rejected checkpoints: {sorted(bad)}")
    errors += best_problems
    if not ok:
        errors.append("no intact checkpoint after restore")
    return out({"ok": not errors, "errors": errors, "intact_checkpoints": [p.name for p in ok],
                "next": "re-run the training cell: it resumes automatically from the newest intact checkpoint"}, not errors)


# ------------------------------------------------------------------------------------------------ evidence restore (Phase 06 recovery)
EVIDENCE_KINDS = {
    "phase01": {"required": ["environment_lock.json", "pip_freeze_colab.txt"], "required_glob": ["runs/*/smoke_test.json"]},
    "baseline": {"required": ["inference_approval.json"] + [f"{s}/{f}" for s in ("validation", "test")
                              for f in ("metrics.json", "run_fingerprint.json", "raw_predictions.jsonl", "run_config.json")],
                 "required_glob": []},
}


def _unsafe_member(info: zipfile.ZipInfo) -> str | None:
    n = info.filename
    if n.startswith(("/", "\\")) or "\\" in n or ":" in n or ".." in n.split("/"):
        return "unsafe path"
    if (info.external_attr >> 16) & 0o170000 == 0o120000:
        return "symlink"
    if not n.endswith("/") and _forbidden(n, allow_weights=False):
        return _forbidden(n, allow_weights=False)
    return None


def cmd_restore_evidence(a) -> int:
    """Restore a historical evidence ZIP (phase01 | baseline) into DEST without ever modifying or overwriting evidence.
    Checks: zip sha256 (if expected given), CRCs, member paths, no symlinks/weights/secrets, required files present.
    DEST missing -> extracted via a staging dir; DEST present -> every member must be byte-identical (idempotent),
    otherwise REFUSED. A provenance record is written NEXT TO the evidence (<DEST>.restore_record.json)."""
    zp, dest = Path(a.zip), Path(a.dest)
    spec = EVIDENCE_KINDS[a.kind]
    rep: dict = {"zip": zp.name, "kind": a.kind, "dest": str(dest)}
    if not zp.is_file():
        return out({**rep, "ok": False, "error": "zip not found"}, False)
    rep["zip_sha256"] = sha256_file(zp)
    if a.expect_sha256 and rep["zip_sha256"] != a.expect_sha256.lower():
        return out({**rep, "ok": False, "error": f"zip sha256 != expected {a.expect_sha256}"}, False)
    try:
        z = zipfile.ZipFile(zp)
    except zipfile.BadZipFile as e:
        return out({**rep, "ok": False, "error": f"corrupt archive: {e}"}, False)
    with z:
        try:
            bad_crc = z.testzip()
        except Exception as e:  # noqa: BLE001 - zlib/struct errors on damaged members
            return out({**rep, "ok": False, "error": f"corrupt archive: {type(e).__name__}: {e}"}, False)
        if bad_crc:
            return out({**rep, "ok": False, "error": f"CRC error in member {bad_crc}"}, False)
        problems = [f"{i.filename}: {why}" for i in z.infolist() if (why := _unsafe_member(i))]
        if problems:
            return out({**rep, "ok": False, "error": "refused members", "members": problems[:20]}, False)
        files = {i.filename: i for i in z.infolist() if not i.filename.endswith("/")}
        if sum(i.file_size for i in files.values()) > CAP_EVIDENCE:
            return out({**rep, "ok": False, "error": "evidence archive larger than the evidence cap"}, False)
        import fnmatch
        missing = [r for r in spec["required"] if r not in files]
        missing += [g for g in spec["required_glob"] if not any(fnmatch.fnmatch(n, g) for n in files)]
        if missing:
            return out({**rep, "ok": False, "error": "required evidence files missing", "missing": missing}, False)
        hashes = {n: hashlib.sha256(z.read(n)).hexdigest() for n in sorted(files)}
        if dest.exists() and any(dest.iterdir()):
            conflicts = [n for n, h in hashes.items() if (dest / n).exists() and sha256_file(dest / n) != h]
            absent = [n for n in hashes if not (dest / n).exists()]
            if conflicts or absent:
                return out({**rep, "ok": False, "error": "destination holds DIFFERENT evidence; refusing to overwrite or mix",
                            "conflicts": conflicts[:20], "absent_in_dest": absent[:20]}, False)
            rep["status"] = "already_restored_identical"
        else:
            stage = dest.with_name(dest.name + f".restoring-{secrets.token_hex(3)}")
            z.extractall(stage)
            after = {n: sha256_file(stage / n) for n in hashes}
            if after != hashes:
                shutil.rmtree(stage, ignore_errors=True)
                return out({**rep, "ok": False, "error": "post-extraction hash mismatch"}, False)
            if dest.exists():
                dest.rmdir()
            dest.parent.mkdir(parents=True, exist_ok=True)
            stage.rename(dest)
            rep["status"] = "restored"
    rec = {**rep, "utc": now(), "files": hashes}
    dest.with_name(dest.name + ".restore_record.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return out({**rep, "ok": True, "n_files": len(hashes)})


def _installed(pkg: str) -> str | None:
    import importlib.metadata as md
    try:
        return md.version(pkg).split("+")[0]
    except md.PackageNotFoundError:
        return None


def cmd_check_compat(a) -> int:
    """May the restored smoke + baseline evidence be reused in THIS runtime? Never edits evidence; only decides.
    reuse_smoke: same Python minor + identical locked package versions + production GPU gate passes.
    reuse_baseline: the same, + baseline gate (model/revision/dataset/prompt/thinking, complete runs) + the inference
    approval matches the validation fingerprint and the test run used exactly the approved settings."""
    import yaml
    tr = _load_script("train")
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    if a.smoke_json:
        cfg["gates"]["gpu_smoke_test_json"] = a.smoke_json
    lock = json.loads(Path(a.lock).read_text(encoding="utf-8"))
    env = {"python": platform.python_version(), "lock_python": lock.get("python"),
           "python_match": platform.python_version().rsplit(".", 1)[0] == str(lock.get("python", "")).rsplit(".", 1)[0],
           "packages": {k: {"locked": v, "installed": _installed(k)} for k, v in (lock.get("packages") or {}).items()}}
    env["package_mismatches"] = [k for k, v in env["packages"].items() if v["installed"] != v["locked"]]
    env["ok"] = bool(lock.get("ok")) and env["python_match"] and not env["package_mismatches"]
    smoke_errs = tr.check_gpu_evidence(cfg)
    from src.dataset_io import load_profile
    root = load_profile(cfg["data"]["profile"], None)[3].root
    base_errs = tr.check_baseline_evidence(cfg, root)
    bdir = Path(cfg["gates"]["baseline_dir"])
    bdir = bdir if bdir.is_absolute() else ROOT / bdir
    appr_errs = []
    try:
        appr = json.loads((bdir / "inference_approval.json").read_text(encoding="utf-8"))
        vfp = json.loads((bdir / "validation" / "run_fingerprint.json").read_text(encoding="utf-8"))
        tfp = json.loads((bdir / "test" / "run_fingerprint.json").read_text(encoding="utf-8"))
        if appr.get("approved_split") != "validation" or appr.get("fingerprint") != vfp:
            appr_errs.append("approval does not match the validation run fingerprint")
        strip = lambda f: {k: v for k, v in f.items() if k not in ("split", "split_sha256")}  # noqa: E731
        if strip(tfp) != strip(appr.get("fingerprint", {})):
            appr_errs.append("test run settings differ from the approved validation settings")
        libs = json.loads((bdir / "test" / "run_config.json").read_text(encoding="utf-8")).get("model", {}).get("libraries", {})
        lib_mm = [k for k in ("torch", "transformers", "peft", "tokenizers")
                  if k in libs and (libs[k] or "").split("+")[0] != (_installed(k) or "")]
        if lib_mm:
            appr_errs.append(f"baseline library versions differ from this runtime: {lib_mm}")
    except (OSError, ValueError) as e:
        appr_errs.append(f"approval/fingerprint unreadable: {type(e).__name__}: {e}")
    reuse_smoke = env["ok"] and not smoke_errs
    reuse_baseline = env["ok"] and not base_errs and not appr_errs
    actions = []
    if not env["ok"]:
        actions.append("environment differs from the verified lock: install the locked versions (A5) or re-run B2 smoke + C baseline")
    if not reuse_smoke:
        actions.append("re-run the smoke test (B1-B3); the gate is not weakened")
    if not reuse_baseline:
        actions.append("baseline cannot be reused: re-run validation (C1-C4) and the test baseline (C5) once")
    rep = {"environment": env, "smoke_gate_errors": smoke_errs, "baseline_gate_errors": base_errs, "approval_errors": appr_errs,
           "reuse_smoke": reuse_smoke, "reuse_baseline": reuse_baseline, "actions": actions}
    return out(rep, reuse_smoke and reuse_baseline)


def cmd_backup_check(a) -> int:
    """Prove the external backup destination works BEFORE any GPU time is spent (write/read-back/hash; HF: private repo)."""
    from src.backup import make_backend
    try:
        b = make_backend(a.backup, a.run_name)
        rep = b.check()
        rep["existing_checkpoints_in_backup"] = b.list_dirs("checkpoints")
    except Exception as e:  # noqa: BLE001 - any failure = no verified external storage
        return out({"ok": False, "backup": a.backup.split(":", 1)[0], "error": f"{type(e).__name__}: {str(e)[:400]}"}, False)
    return out({"ok": True, **rep})


# ------------------------------------------------------------------------------------------------ fine-tuned evaluation
def cmd_make_finetuned_config(a) -> int:
    """Evaluation config for the fine-tuned model = the (approved) baseline config + the verified best adapter.
    Generation settings, prompt, dtype and model revision are copied unchanged, so the baseline inference approval
    applies; only adapter_dir / run_name / output_dir differ."""
    import yaml
    from src.training import verify_dir
    cfg = yaml.safe_load(Path(a.baseline_config).read_text(encoding="utf-8"))
    adapter = Path(a.adapter_dir)
    errs = verify_dir(adapter)
    meta: dict = {}
    if not errs:
        try:
            meta = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            errs.append(f"adapter_config.json unreadable: {e}")
        if meta.get("revision") != cfg["model"]["revision"]:
            errs.append(f"adapter was trained on revision {meta.get('revision')!r}, evaluation uses {cfg['model']['revision']!r}")
        if meta.get("base_model_name_or_path") != cfg["model"]["name"]:
            errs.append(f"adapter base model {meta.get('base_model_name_or_path')!r} != {cfg['model']['name']!r}")
    if errs:
        return out({"ok": False, "error": "best adapter is not usable for evaluation", "problems": errs[:5]}, False)
    cfg["model"]["adapter_dir"] = str(adapter)
    cfg["run_name"] = "finetuned-" + str(cfg["run_name"]).removeprefix("baseline-")
    cfg["output_dir"] = str(a.output_dir)
    Path(a.out_config).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_config).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out({"ok": True, "config": str(a.out_config), "adapter_revision": meta.get("revision"), "run_name": cfg["run_name"],
                "output_dir": cfg["output_dir"], "generation": cfg["generation"]})


def cmd_compare_eval(a) -> int:
    """Side-by-side strict headline metrics, base vs fine-tuned, for every split both have complete (no cherry picking)."""
    base, ft = Path(a.baseline_dir), Path(a.finetuned_dir)
    keys = ("valid_json_rate", "schema_valid_rate", "field_f1_micro", "exact_match", "intent_macro_f1", "sentiment_macro_f1")
    rep: dict = {"note": "strict metrics (EVALUATION_SPEC section 10); same frozen inference settings and prompt for both models",
                 "splits": {}}
    problems = []
    for split in a.splits:
        try:
            (mb, fb), (mf, ff) = _load_baseline(base, split), _load_baseline(ft, split)
        except OSError as e:
            problems.append(f"{split}: {e}")
            continue
        if mb["partial_run"] or mf["partial_run"] or mb["n_records"] != mf["n_records"]:
            problems.append(f"{split}: incomplete or differently sized runs")
            continue
        same = all(fb.get(k) == ff.get(k) for k in ("model_revision", "prompt_sha256", "split_sha256", "generation", "dtype"))
        if not same:
            problems.append(f"{split}: runs used different revision/prompt/data/generation settings")
        lang = lambda m: {k: v["exact_match"] for k, v in (m["metrics"]["strict"].get("by_language") or {}).items()}  # noqa: E731
        rep["splits"][split] = {
            "n_records": mf["n_records"], "same_protocol": same,
            "base": {k: mb["headline"][k] for k in keys}, "finetuned": {k: mf["headline"][k] for k in keys},
            "delta": {k: round(mf["headline"][k] - mb["headline"][k], 6) for k in keys},
            "exact_match_by_language": {"base": lang(mb), "finetuned": lang(mf)},
            "finetuned_generation": {k: mf["generation_diagnostics"][k] for k in ("truncation_rate", "eos_completion_rate", "generation_error_rate")}}
    rep["problems"], rep["ok"] = problems, not problems and bool(rep["splits"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return out(rep, rep["ok"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env").set_defaults(fn=cmd_env)
    p = sub.add_parser("storage-check"); p.add_argument("--path", required=True); p.add_argument("--mib", type=int, default=8); p.set_defaults(fn=cmd_storage_check)
    p = sub.add_parser("verify-source"); p.add_argument("--root", required=True); p.add_argument("--zip"); p.add_argument("--expect-zip-sha256")
    p.add_argument("--expect-commit"); p.add_argument("--allow-dirty", action="store_true"); p.set_defaults(fn=cmd_verify_source)
    p = sub.add_parser("verify-github"); p.add_argument("--root", required=True); p.add_argument("--expect-commit", required=True); p.set_defaults(fn=cmd_verify_github)
    p = sub.add_parser("gpu-check"); p.add_argument("--allow-non-t4", action="store_true"); p.set_defaults(fn=cmd_gpu_check)
    p = sub.add_parser("gpu-idle"); p.add_argument("--max-mib", type=float, default=500); p.set_defaults(fn=cmd_gpu_idle)
    p = sub.add_parser("make-config"); p.add_argument("--profile", required=True); p.add_argument("--persist-root", required=True)
    p.add_argument("--out-dir", required=True); p.add_argument("--user-approved-0p6b", action="store_true"); p.set_defaults(fn=cmd_make_config)
    p = sub.add_parser("check-smoke"); p.add_argument("--smoke-json", required=True); p.add_argument("--config", required=True); p.set_defaults(fn=cmd_check_smoke)
    p = sub.add_parser("freeze-env"); p.add_argument("--out-dir", required=True); p.set_defaults(fn=cmd_freeze_env)
    p = sub.add_parser("report-baseline"); p.add_argument("--dir", required=True); p.add_argument("--split", default="validation"); p.set_defaults(fn=cmd_report_baseline)
    p = sub.add_parser("approve-inference"); p.add_argument("--dir", required=True); p.add_argument("--expect-records", type=int, default=240)
    p.add_argument("--accept-truncation", action="store_true"); p.add_argument("--approved-by", default="user (notebook flag)"); p.add_argument("--note", default="")
    p.set_defaults(fn=cmd_approve_inference)
    p = sub.add_parser("export"); p.add_argument("--persist-root", required=True); p.add_argument("--out-dir", required=True)
    p.add_argument("--training-run"); p.add_argument("--kind", choices=["evidence", "adapter", "checkpoints", "all"], default="all")
    p.add_argument("--selected-config-dir"); p.add_argument("--source-manifest"); p.add_argument("--keep-checkpoints", type=int, default=2)
    p.set_defaults(fn=cmd_export)
    p = sub.add_parser("restore"); p.add_argument("--zip", required=True); p.add_argument("--dest", required=True); p.set_defaults(fn=cmd_restore)
    p = sub.add_parser("restore-evidence"); p.add_argument("--zip", required=True); p.add_argument("--kind", required=True, choices=sorted(EVIDENCE_KINDS))
    p.add_argument("--dest", required=True); p.add_argument("--expect-sha256"); p.set_defaults(fn=cmd_restore_evidence)
    p = sub.add_parser("make-finetuned-config"); p.add_argument("--baseline-config", required=True); p.add_argument("--adapter-dir", required=True)
    p.add_argument("--output-dir", required=True); p.add_argument("--out-config", required=True); p.set_defaults(fn=cmd_make_finetuned_config)
    p = sub.add_parser("compare-eval"); p.add_argument("--baseline-dir", required=True); p.add_argument("--finetuned-dir", required=True)
    p.add_argument("--splits", nargs="+", default=["validation", "test"]); p.add_argument("--out", required=True); p.set_defaults(fn=cmd_compare_eval)
    p = sub.add_parser("backup-check"); p.add_argument("--backup", required=True); p.add_argument("--run-name", required=True)
    p.set_defaults(fn=cmd_backup_check)
    p = sub.add_parser("check-compat"); p.add_argument("--config", required=True); p.add_argument("--lock", required=True)
    p.add_argument("--smoke-json"); p.set_defaults(fn=cmd_check_compat)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
