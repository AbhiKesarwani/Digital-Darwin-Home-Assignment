"""Build the source snapshot ZIP that is uploaded to Colab (alternative to cloning a pinned GitHub commit).

  python scripts/make_source_zip.py                       # -> dist/dd_sectionb_source_<commit8>.zip
  python scripts/make_source_zip.py --require-clean       # refuse if the working tree has uncommitted changes
  python scripts/make_source_zip.py --verify DIR          # re-check an extracted snapshot against its SOURCE_MANIFEST.json

Contents = files git tracks (or would track: `git ls-files -co --exclude-standard`) minus a deny-list: virtual environments,
caches, model weights/checkpoints, generated artifacts, secrets (.env, keys, tokens), the assignment .docx. Files are scanned for
credential patterns and the build REFUSES if one is found. ZIP members live under `section_b/` with fixed timestamps; the
embedded SOURCE_MANIFEST.json holds the git commit, dirty flag and a SHA-256 for every file (+ a tree hash), so the notebook
can prove it runs exactly this source. Dataset bytes are copied verbatim (frozen-dataset hashes still verify).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "section_b"
MANIFEST_NAME = "SOURCE_MANIFEST.json"
MAX_FILE_BYTES = 25 * 2**20

DENY_DIRS = {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".ipynb_checkpoints",
             "node_modules", "checkpoints", "wandb", "runs", "outputs", "tmp", "dist", "artifacts", ".cache", ".idea", ".vscode"}
DENY_NAME_GLOBS = [".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*", "credentials*", "*secret*", "hf_token*", ".huggingface*",
                   "*.pyc", "*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt", "*.gguf", "*.onnx", "*.zip", "*.tar", "*.tar.gz",
                   "*.docx", "*.log", ".DS_Store", "Thumbs.db"]
ALLOW_NAMES = {".env.example"}
# files that exist only at runtime on Colab and are ignored when verifying an extracted snapshot
RUNTIME_PREFIXES = ("artifacts/", "configs/selected/", "dist/", ".venv/")
SECRET_PATTERNS = [re.compile(p) for p in (r"hf_[A-Za-z0-9]{30,}", r"sk-ant-[A-Za-z0-9_\-]{20,}", r"ghp_[A-Za-z0-9]{30,}",
                                          r"AKIA[0-9A-Z]{16}", r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----")]


class SourceError(RuntimeError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hash(files: dict[str, str]) -> str:
    return sha256_bytes("".join(f"{k}\0{v}\n" for k, v in sorted(files.items())).encode())


def is_denied(rel: str) -> str | None:
    """Reason a relative posix path must not be shipped, else None."""
    parts = rel.split("/")
    if any(p in DENY_DIRS for p in parts[:-1]):
        return "denied directory"
    name = parts[-1]
    if name in ALLOW_NAMES:
        return None
    for g in DENY_NAME_GLOBS:
        if fnmatch.fnmatch(name.lower(), g.lower()):
            return f"denied pattern {g}"
    return None


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True, encoding="utf-8", stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return None


def list_files(root: Path) -> list[str]:
    out = _git(["ls-files", "-co", "--exclude-standard", "-z"], root)
    if out is not None and out != "":
        rels = [x for x in out.split("\0") if x]
    else:  # not a git checkout: walk, relying on the deny-list only
        rels = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    return sorted(r for r in set(rels) if (root / r).is_file())


def scan_secrets(rel: str, data: bytes) -> list[str]:
    if b"\0" in data[:4096]:
        return []
    text = data.decode("utf-8", errors="ignore")
    return [f"{rel}: matches {p.pattern[:24]}…" for p in SECRET_PATTERNS if p.search(text)]


def collect(root: Path) -> tuple[dict[str, bytes], list[str], list[str]]:
    """(files to ship {rel: bytes}, skipped 'rel: reason', secret findings)."""
    ship, skipped, secrets = {}, [], []
    for rel in list_files(root):
        why = is_denied(rel)
        if why:
            skipped.append(f"{rel}: {why}")
            continue
        data = (root / rel).read_bytes()
        if len(data) > MAX_FILE_BYTES:
            raise SourceError(f"{rel} is {len(data) / 2**20:.1f} MiB (> {MAX_FILE_BYTES // 2**20} MiB); refusing to ship it")
        secrets += scan_secrets(rel, data)
        ship[rel] = data
    return ship, skipped, secrets


def build(root: Path, out_dir: Path, require_clean: bool = False) -> dict:
    root = Path(root)
    commit = _git(["rev-parse", "HEAD"], root)
    dirty = bool(_git(["status", "--porcelain", "--", "."], root))
    if require_clean and dirty:
        raise SourceError("working tree has uncommitted changes (--require-clean)")
    ship, skipped, secrets = collect(root)
    if secrets:
        raise SourceError("credential-like content found, refusing to build:\n  " + "\n  ".join(secrets))
    files = {rel: sha256_bytes(b) for rel, b in ship.items()}
    manifest = {"schema": 1, "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "git_commit": commit,
                "git_dirty": dirty, "n_files": len(files), "total_bytes": sum(len(b) for b in ship.values()),
                "tree_sha256": tree_hash(files), "files": files}
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"dd_sectionb_source_{(commit or 'nogit')[:8]}{'_dirty' if dirty else ''}.zip"
    zpath = out_dir / name
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for rel in sorted(ship):
            zi = zipfile.ZipInfo(f"{PREFIX}/{rel}", date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type, zi.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(zi, ship[rel])
        zi = zipfile.ZipInfo(f"{PREFIX}/{MANIFEST_NAME}", date_time=(2026, 1, 1, 0, 0, 0))
        zi.compress_type, zi.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
        z.writestr(zi, json.dumps(manifest, indent=1))
    return {"zip": str(zpath), "zip_sha256": sha256_file(zpath), "zip_bytes": zpath.stat().st_size, "git_commit": commit,
            "git_dirty": dirty, "n_files": len(files), "tree_sha256": manifest["tree_sha256"], "skipped_count": len(skipped),
            "skipped_examples": skipped[:8]}


def verify_dir(root: Path) -> dict:
    """Compare an extracted snapshot with its SOURCE_MANIFEST.json (runtime-created dirs are ignored)."""
    root = Path(root)
    mp = root / MANIFEST_NAME
    if not mp.exists():
        return {"ok": False, "error": f"{MANIFEST_NAME} missing in {root}"}
    m = json.loads(mp.read_text(encoding="utf-8"))
    missing, changed = [], []
    for rel, h in m["files"].items():
        p = root / rel
        if not p.is_file():
            missing.append(rel)
        elif sha256_file(p) != h:
            changed.append(rel)
    extra = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel == MANIFEST_NAME or rel in m["files"] or rel.startswith(RUNTIME_PREFIXES):
            continue
        if any(x in ("__pycache__", ".pytest_cache", ".ruff_cache") for x in rel.split("/")):
            continue
        extra.append(rel)
    ok = not (missing or changed or extra)
    return {"ok": ok, "git_commit": m["git_commit"], "git_dirty": m["git_dirty"], "n_files": m["n_files"],
            "tree_sha256": m["tree_sha256"], "recomputed_tree_sha256": tree_hash({r: h for r, h in m["files"].items() if r not in missing}),
            "missing": missing[:20], "changed": changed[:20], "unexpected_extra": extra[:20]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(ROOT / "dist"))
    ap.add_argument("--require-clean", action="store_true")
    ap.add_argument("--verify", metavar="DIR")
    a = ap.parse_args(argv)
    if a.verify:
        r = verify_dir(Path(a.verify))
        print(json.dumps(r, indent=1))
        return 0 if r["ok"] else 1
    try:
        r = build(ROOT, Path(a.out_dir), a.require_clean)
    except SourceError as e:
        print(f"REFUSING: {e}", file=sys.stderr)
        return 2
    print(json.dumps(r, indent=1))
    print("\nCompare these two values in the notebook (EXPECTED_ZIP_SHA256 / printed tree hash):")
    print("  zip_sha256 :", r["zip_sha256"])
    print("  git_commit :", r["git_commit"], "(DIRTY)" if r["git_dirty"] else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
