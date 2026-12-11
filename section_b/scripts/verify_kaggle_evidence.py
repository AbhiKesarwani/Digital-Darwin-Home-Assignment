"""Phase 07: import and verify the evidence downloaded from the Kaggle GPU run. No GPU, no inference.

  python scripts/verify_kaggle_evidence.py --kaggle-dir artifacts/kaggle --stamp 20261211T074615Z

Checks (all must pass; the report records every result, nothing is hidden):
  * archive SHA-256 / size equal the values printed by the executed notebook's export cell
  * zip CRCs, safe member paths (no traversal / absolute / symlink), every member listed in ARCHIVE_MANIFEST.json with
    the exact size + SHA-256 (streamed, also for the 467 MiB checkpoint archive)
  * required contents (evidence: base + fine-tuned predictions and metrics, comparison, environment lock, selected configs;
    adapter: COMPLETE + MANIFEST verified, loss curve, training summary; checkpoints: step-300 with COMPLETE)
  * best_adapter files equal their own MANIFEST.json, and the three archives agree on the adapter bytes
  * the executed notebook contains no credential-like strings (nothing is copied from it except a redacted gate log)
Extraction never overwrites: the destination must be absent or byte-identical. Original archives are never modified.
Layout written under --kaggle-dir:
  evidence_<stamp>/       small evidence (committed)    best_adapter_<stamp>/  weights etc. (git-ignored, never committed)
  training_run_<stamp>/   summary, loss curve/history, adapter metadata, train log (committed)
  notebook_gate_log_<stamp>.json   redacted gate/exit-code lines of the executed notebook (committed)
  VERIFICATION_<stamp>.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

SECRET_PATTERNS = {
    "hf_token": r"hf_[A-Za-z0-9]{20,}",
    "bearer": r"(?i)bearer\s+[A-Za-z0-9._\-]{20,}",
    "api_key_assignment": r"(?i)(api[_-]?key|secret|password|token)['\"]?\s*[:=]\s*['\"][A-Za-z0-9._\-]{20,}['\"]",
    "private_key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "windows_user_path": r"[A-Za-z]:\\+Users\\+[^\\\s\"']+",
}
WEIGHT_SUFFIXES = (".pt", ".pth", ".safetensors", ".bin", ".ckpt")
REQUIRED = {
    "evidence": [
        "ARCHIVE_MANIFEST.json", "SOURCE_MANIFEST.json", "configs_selected/training.yaml", "configs_selected/finetuned.yaml",
        "persist/baseline/inference_approval.json", "persist/phase01/environment_lock.json", "persist/finetuned/comparison.json",
        *[f"persist/{m}/{s}/{f}" for m in ("baseline", "finetuned") for s in ("validation", "test")
          for f in ("raw_predictions.jsonl", "parsed_predictions.jsonl", "metrics.json", "per_field_metrics.json",
                    "confusion_matrices.json", "run_config.json", "run_fingerprint.json")],
    ],
    "adapter": ["ARCHIVE_MANIFEST.json", "best_adapter/COMPLETE", "best_adapter/MANIFEST.json", "best_adapter/adapter_model.safetensors",
                "best_adapter/adapter_config.json", "best_adapter/adapter_metadata.json", "run/training_summary.json",
                "run/loss_curve.png", "run/loss_history.json"],
    "checkpoints": ["ARCHIVE_MANIFEST.json", "checkpoints/step-000300/COMPLETE", "checkpoints/step-000300/MANIFEST.json",
                    "checkpoints/step-000300/training_state.pt", "best_adapter/COMPLETE", "train_log.jsonl"],
}


def sha256_stream(fh, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    while block := fh.read(chunk):
        h.update(block)
    return h.hexdigest()


def sha256_file(p: Path) -> str:
    with open(p, "rb") as fh:
        return sha256_stream(fh)


def unsafe_member(info: zipfile.ZipInfo) -> str | None:
    name = info.filename
    p = PurePosixPath(name)
    if name.startswith(("/", "\\")) or ".." in p.parts or re.match(r"^[A-Za-z]:", name) or "\\" in name:
        return f"unsafe path {name!r}"
    if (info.external_attr >> 16) & 0o170000 == 0o120000:
        return f"symlink member {name!r}"
    return None


def check_archive(path: Path, kind: str, expected_sha: str | None, expected_bytes: int | None) -> dict:
    rep: dict = {"file": path.name, "kind": kind, "errors": []}
    err = rep["errors"]
    rep["bytes"] = path.stat().st_size
    rep["sha256"] = sha256_file(path)
    if expected_sha is not None:
        rep["notebook_sha256"] = expected_sha
        rep["sha256_matches_notebook"] = rep["sha256"] == expected_sha
        if not rep["sha256_matches_notebook"]:
            err.append("archive sha256 differs from the executed notebook's export output")
    if expected_bytes is not None and rep["bytes"] != expected_bytes:
        err.append(f"size {rep['bytes']} != notebook {expected_bytes}")
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        rep["crc_ok"] = bad is None
        if bad:
            err.append(f"CRC failure in {bad}")
        infos = [i for i in z.infolist() if not i.is_dir()]
        rep["n_members"] = len(infos)
        for i in infos:
            if (m := unsafe_member(i)):
                err.append(m)
        names = {i.filename for i in infos}
        try:
            manifest = json.loads(z.read("ARCHIVE_MANIFEST.json"))
        except KeyError:
            manifest = {"files": {}}
            err.append("ARCHIVE_MANIFEST.json missing")
        mf = manifest.get("files", {})
        rep["manifest_kind"] = manifest.get("kind")
        listed = set(mf) | {"ARCHIVE_MANIFEST.json"}
        if names - listed:
            err.append(f"members not in manifest: {sorted(names - listed)[:5]}")
        if set(mf) - names:
            err.append(f"manifest files missing from archive: {sorted(set(mf) - names)[:5]}")
        mism = 0
        for i in infos:
            if i.filename == "ARCHIVE_MANIFEST.json" or i.filename not in mf:
                continue
            with z.open(i) as fh:
                got = sha256_stream(fh)
            if i.file_size != mf[i.filename]["size"] or got != mf[i.filename]["sha256"]:
                mism += 1
                err.append(f"hash/size mismatch: {i.filename}")
        rep["manifest_entries_verified"] = len(mf) - mism
        missing = [r for r in REQUIRED[kind] if r not in names]
        rep["required_missing"] = missing
        if missing:
            err.append(f"required contents missing: {missing}")
        rep["weight_like_members"] = sorted(n for n in names if n.lower().endswith(WEIGHT_SUFFIXES))
    rep["ok"] = not err
    return rep


def extract(path: Path, dest: Path, select=lambda name: True) -> dict:
    """No-overwrite extraction: absent -> write via temp then rename; present -> must be byte-identical."""
    written = same = 0
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.is_dir() or not select(info.filename):
                continue
            assert unsafe_member(info) is None, info.filename
            target = dest / info.filename
            data_hash = None
            if target.exists():
                with z.open(info) as fh:
                    data_hash = sha256_stream(fh)
                if sha256_file(target) != data_hash:
                    raise SystemExit(f"REFUSING to overwrite different file: {target}")
                same += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".partial")
            with z.open(info) as src, open(tmp, "wb") as out:
                while block := src.read(1 << 20):
                    out.write(block)
            tmp.replace(target)
            written += 1
    return {"written": written, "already_identical": same}


def parse_notebook_exports(nb: dict) -> dict:
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        out = "".join("".join(o.get("text", [])) for o in c.get("outputs", []) if o.get("output_type") == "stream")
        if '"archives"' in out and "colab_support.py export" in out:
            start = out.index("{")
            obj, _ = json.JSONDecoder().raw_decode(out[start:])
            return obj["archives"]
    raise SystemExit("export output not found in the executed notebook")


GATE_RE = re.compile(r"GATE (PASSED|FAILED)|REUSE_|train exit code|exit code|external backup verified|restore\]|reload check|"
                     r"Traceback|Error", re.I)


def scrub(line: str, repo_names: set[str]) -> str:
    for r in repo_names:
        line = line.replace(r, "<private-hf-repo>")
    line = re.sub(r"(/kaggle/input/datasets/)[^/\s]+", r"\1<owner>", line)
    return line[:300]


def notebook_report(nb: dict) -> tuple[dict, list[str]]:
    txt = json.dumps(nb)
    findings = []
    for name, pat in SECRET_PATTERNS.items():
        hits = sorted(set(re.findall(pat, txt)))
        if hits:
            findings.append(f"{name}: {len(hits)} hit(s)")
    repos = set(re.findall(r"[A-Za-z0-9_.-]+/dd-sectionb-[A-Za-z0-9_.-]+", txt))
    stages = []
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]).strip().splitlines()
        title = src[0].strip("# =").strip()[:90] if src else ""
        out = "".join("".join(o.get("text", [])) for o in c.get("outputs", []) if o.get("output_type") == "stream")
        err_out = [o for o in c.get("outputs", []) if o.get("output_type") == "error"]
        lines = [scrub(ln.strip(), repos) for ln in out.splitlines() if GATE_RE.search(ln)]
        stages.append({"cell": i, "title": scrub(title, repos), "has_error_output": bool(err_out), "key_lines": lines[:12]})
    return {"n_cells": len(nb["cells"]), "stages": stages}, findings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle-dir", default="artifacts/kaggle")
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--notebook", default="kaggle_gpu_execution_executed.ipynb")
    a = ap.parse_args(argv)
    kd, st = Path(a.kaggle_dir), a.stamp
    nb = json.loads((kd / a.notebook).read_text(encoding="utf-8"))
    exports = parse_notebook_exports(nb)
    paths = {"evidence": kd / f"dd_evidence_{st}.zip", "adapter": kd / f"dd_best_adapter_{st}.zip",
             "checkpoints": kd / f"dd_resume_checkpoints_{st}.zip"}
    key = {"evidence": "evidence", "adapter": "adapter", "checkpoints": "checkpoints"}
    before = {k: sha256_file(p) for k, p in paths.items()}
    archives = {k: check_archive(p, k, exports[key[k]]["sha256"], exports[key[k]]["bytes"]) for k, p in paths.items()}

    # cross-archive agreement on the adapter bytes (adapter zip vs resume-checkpoint zip)
    cross = {}
    with zipfile.ZipFile(paths["adapter"]) as za, zipfile.ZipFile(paths["checkpoints"]) as zc:
        ma = json.loads(za.read("ARCHIVE_MANIFEST.json"))["files"]
        mc = json.loads(zc.read("ARCHIVE_MANIFEST.json"))["files"]
        common = sorted(k for k in ma if k.startswith("best_adapter/") and k in mc)
        cross["best_adapter_files_compared"] = len(common)
        cross["best_adapter_identical_in_both_archives"] = all(ma[k]["sha256"] == mc[k]["sha256"] for k in common) and bool(common)
        own = json.loads(za.read("best_adapter/MANIFEST.json"))["files"]
        cross["best_adapter_matches_own_MANIFEST"] = all(
            ma.get(f"best_adapter/{n}", {}).get("sha256") == v["sha256"] for n, v in own.items())
        cross["training_state_checkpoint_manifest"] = json.loads(zc.read("checkpoints/step-000300/MANIFEST.json"))

    nb_info, secret_findings = notebook_report(nb)
    ok = all(r["ok"] for r in archives.values()) and cross["best_adapter_identical_in_both_archives"] \
        and cross["best_adapter_matches_own_MANIFEST"] and not [f for f in secret_findings if not f.startswith(("email", "windows"))]

    ex: dict = {}
    if ok:
        ev, tr, ba = kd / f"evidence_{st}", kd / f"training_run_{st}", kd / f"best_adapter_{st}"
        ex["evidence"] = extract(paths["evidence"], ev)
        ex["training_run"] = {
            "adapter_zip_small": extract(paths["adapter"], tr, lambda n: n.startswith("run/") or n in (
                "best_adapter/COMPLETE", "best_adapter/MANIFEST.json", "best_adapter/adapter_config.json",
                "best_adapter/adapter_metadata.json", "ARCHIVE_MANIFEST.json")),
            "checkpoints_zip_small": extract(paths["checkpoints"], tr, lambda n: n in (
                "train_log.jsonl", "schedule.json", "run_metadata.json", "loss_history.json")
                or (n.startswith("checkpoints/") and n.endswith(("COMPLETE", "MANIFEST.json")))),
        }
        ex["best_adapter_weights_ignored_by_git"] = extract(paths["adapter"], ba, lambda n: n.startswith("best_adapter/"))
        # verify the extracted adapter equals its MANIFEST
        man = json.loads((ba / "best_adapter/MANIFEST.json").read_text(encoding="utf-8"))["files"]
        ex["extracted_adapter_matches_manifest"] = all(sha256_file(ba / "best_adapter" / n) == v["sha256"] for n, v in man.items())
        ok = ok and ex["extracted_adapter_matches_manifest"]
        # extracted evidence text files: secret scan
        leak = []
        for p in ev.rglob("*"):
            if p.is_file() and p.suffix in (".json", ".jsonl", ".yaml", ".txt", ".log"):
                t = p.read_text(encoding="utf-8", errors="replace")
                for name in ("hf_token", "bearer", "api_key_assignment", "private_key"):
                    if re.search(SECRET_PATTERNS[name], t):
                        leak.append(f"{p.name}:{name}")
        ex["secret_scan_extracted_evidence"] = leak
        ok = ok and not leak
        (kd / f"notebook_gate_log_{st}.json").write_text(json.dumps(
            {"note": "redacted extract of the executed notebook (gate/exit lines only); full notebook kept local, not committed",
             "notebook_secret_scan": secret_findings or "no credential-like strings", **nb_info}, indent=1), encoding="utf-8")
    after = {k: sha256_file(p) for k, p in paths.items()}
    report = {"stamp": st, "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "ok": ok,
              "originals_unmodified": before == after, "archives": archives, "cross_checks": cross,
              "notebook": {"file": a.notebook, "sha256": sha256_file(kd / a.notebook), "n_cells": nb_info["n_cells"],
                           "secret_scan_findings": secret_findings,
                           "cells_with_error_output": [s["cell"] for s in nb_info["stages"] if s["has_error_output"]]},
              "extraction": ex}
    (kd / f"VERIFICATION_{st}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("ok", "originals_unmodified")}, indent=1))
    for k, r in archives.items():
        print(k, "ok" if r["ok"] else r["errors"], r["bytes"], r["sha256"][:16], "members", r["n_members"])
    print("notebook secret findings:", secret_findings)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
