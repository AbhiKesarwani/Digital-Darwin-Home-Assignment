"""Apply a source patch ZIP (built by `make_source_zip.py --patch-from BASE.zip`) to an extracted snapshot, in place.

Stdlib only, so it runs with any Python on Colab without touching the venv or the downloaded model weights.

  python apply_source_patch.py --patch dd_sectionb_patch_<base8>_to_<target8>.zip --root /content/section_b \
      --expect-base <40-hex base commit> --expect-target <40-hex target commit> [--expect-zip-sha256 <sha>] [--dry-run]

Refuses unless: the snapshot's SOURCE_MANIFEST.json is the patch's base (commit + tree hash) and every base file is
unmodified; every patched file's bytes match the target hash; nothing escapes the root. Files are replaced atomically
(temp file + os.replace), the target SOURCE_MANIFEST.json (+ an `applied_patch` record) is written last, and the whole
tree is re-verified against it. The result is byte-identical to a fresh extraction of the full source ZIP of the target
commit (same tree_sha256), so `colab_support.py verify-source --expect-commit <target>` passes afterwards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

PREFIX = "section_b/"
MANIFEST_NAME = "SOURCE_MANIFEST.json"
PATCH_MANIFEST = "PATCH_MANIFEST.json"
RUNTIME_PREFIXES = ("artifacts/", "configs/selected/", "dist/", ".venv/")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hash(files: dict) -> str:
    return sha256_bytes("".join(f"{k}\0{v}\n" for k, v in sorted(files.items())).encode())


def _safe(rel: str) -> str:
    if rel.startswith("/") or "\\" in rel or ".." in rel.split("/") or ":" in rel or rel.startswith(RUNTIME_PREFIXES) \
            or rel == MANIFEST_NAME:
        raise ValueError(f"unsafe path in patch: {rel!r}")
    return rel


def check_tree(root: Path, files: dict) -> dict:
    missing = [r for r in files if not (root / r).is_file()]
    changed = [r for r, h in files.items() if r not in missing and sha256_file(root / r) != h]
    return {"missing": missing, "changed": changed}


def apply(patch: Path, root: Path, expect_base: str, expect_target: str, expect_zip_sha256: str | None = None,
          dry_run: bool = False) -> dict:
    rep: dict = {"patch": str(patch), "root": str(root), "patch_zip_sha256": sha256_file(patch), "dry_run": dry_run}
    if expect_zip_sha256 and rep["patch_zip_sha256"] != expect_zip_sha256.lower():
        raise ValueError(f"patch zip sha256 {rep['patch_zip_sha256']} != expected {expect_zip_sha256}")
    with zipfile.ZipFile(patch) as z:
        pm = json.loads(z.read(PATCH_MANIFEST))
        base, target = pm["base"], pm["target"]
        if base["git_commit"] != expect_base or target["git_commit"] != expect_target:
            raise ValueError(f"patch is {base['git_commit']} -> {target['git_commit']}, expected {expect_base} -> {expect_target}")
        if target.get("git_dirty"):
            raise ValueError("patch target was built from a dirty tree")
        if tree_hash(target["files"]) != target["tree_sha256"]:
            raise ValueError("patch target manifest is internally inconsistent")
        # 1. the snapshot on disk must be exactly the base
        cur_p = root / MANIFEST_NAME
        if not cur_p.is_file():
            raise ValueError(f"{cur_p} missing: not an extracted source snapshot")
        cur = json.loads(cur_p.read_text(encoding="utf-8"))
        if cur.get("git_commit") == expect_target and cur.get("tree_sha256") == target["tree_sha256"]:
            st = check_tree(root, target["files"])
            if st["missing"] or st["changed"]:
                raise ValueError(f"snapshot claims the target but differs from it: {st}")
            return {**rep, "ok": True, "already_applied": True, "git_commit": expect_target, "tree_sha256": target["tree_sha256"]}
        if cur.get("git_commit") != base["git_commit"] or cur.get("tree_sha256") != base["tree_sha256"]:
            raise ValueError(f"snapshot is {cur.get('git_commit')} / {cur.get('tree_sha256')}, patch base is "
                             f"{base['git_commit']} / {base['tree_sha256']}")
        st = check_tree(root, base["files"])
        if st["missing"] or st["changed"]:
            raise ValueError(f"snapshot was modified after extraction (refusing to patch): {st}")
        # 2. patched bytes must be the target bytes
        payload = {}
        for rel in pm["changed"]:
            data = z.read(PREFIX + _safe(rel))
            if sha256_bytes(data) != target["files"][rel]:
                raise ValueError(f"patched file {rel} does not match the target hash")
            payload[rel] = data
        deleted = [_safe(r) for r in pm["deleted"]]
        # completeness: base - deleted + changed must equal the target manifest
        expect = {r: h for r, h in base["files"].items() if r not in deleted}
        expect.update({r: target["files"][r] for r in payload})
        if expect != target["files"]:
            raise ValueError("patch does not transform the base into the target (incomplete patch)")
    rep.update({"base_commit": base["git_commit"], "target_commit": target["git_commit"], "changed": sorted(payload),
                "deleted": deleted})
    if dry_run:
        return {**rep, "ok": True}
    for rel, data in payload.items():
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".patchtmp")
        tmp.write_bytes(data)
        os.replace(tmp, dst)
    for rel in deleted:
        (root / rel).unlink(missing_ok=True)
    new_manifest = dict(target)
    new_manifest["applied_patch"] = {"patch_zip_sha256": rep["patch_zip_sha256"], "from_commit": base["git_commit"],
                                     "from_tree_sha256": base["tree_sha256"], "n_changed": len(payload), "n_deleted": len(deleted)}
    tmp = cur_p.with_name(MANIFEST_NAME + ".patchtmp")
    tmp.write_text(json.dumps(new_manifest, indent=1), encoding="utf-8")
    os.replace(tmp, cur_p)
    st = check_tree(root, target["files"])
    ok = not (st["missing"] or st["changed"])
    return {**rep, "ok": ok, "post_check": st, "git_commit": target["git_commit"], "tree_sha256": target["tree_sha256"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patch", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--expect-base", required=True)
    ap.add_argument("--expect-target", required=True)
    ap.add_argument("--expect-zip-sha256")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        r = apply(Path(a.patch), Path(a.root), a.expect_base, a.expect_target, a.expect_zip_sha256, a.dry_run)
    except (ValueError, KeyError, zipfile.BadZipFile) as e:
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}, indent=1))
        return 2
    print(json.dumps(r, indent=1))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
