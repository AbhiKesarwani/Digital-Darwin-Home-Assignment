"""Verified external backup of training state (Phase 06 recovery). The run directory stays on fast local disk; every
verified checkpoint, the best adapter and the small run files are mirrored to EXTERNAL storage and re-verified there.

Backends
  DirBackend  a directory on persistent storage (Google Drive mount). Copy into `.partial-*`, verify every file against
              the directory's own MANIFEST (size + SHA-256), only then rename into place (old copy parked until the
              swap is done). A crash mid-copy leaves only a `.partial-*` folder, which is never restored.
  HFBackend   a PRIVATE Hugging Face model repo. One upload = one atomic commit (a partial upload cannot exist);
              afterwards every remote file's size and SHA-256 (LFS) / git-blob SHA-1 (small files) is checked against
              the local manifest. Refuses public repos. The token is read from the environment and never logged.

Remote layout (both backends): <run>/checkpoints/step-NNNNNN/, <run>/best_adapter/, <run>/run_files/<file>.
Only directories that carry MANIFEST + COMPLETE (written by src.training) are mirrored, so integrity is always checkable.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import time
from pathlib import Path
from typing import Callable

from src.training import COMPLETE_MARK, MANIFEST, verify_dir

RUN_FILES = ("train_log.jsonl", "progress.json", "schedule.json", "run_metadata.json", "trainable_parameters.json",
             "loss_history.json", "training_summary.json", "loss_curve.png")


class BackupError(RuntimeError):
    pass


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(p: Path) -> str:
    data = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def manifest_files(d: Path) -> dict[str, dict]:
    """{rel: {size, sha256}} for every file of a MANIFEST/COMPLETE directory, including the two marker files."""
    d = Path(d)
    files = json.loads((d / MANIFEST).read_text(encoding="utf-8"))["files"]
    for extra in (MANIFEST, COMPLETE_MARK):
        files[extra] = {"size": (d / extra).stat().st_size, "sha256": _sha256(d / extra)}
    return files


# ------------------------------------------------------------------------------------------------ directory backend
class DirBackend:
    kind = "dir"

    def __init__(self, root: Path | str, run_name: str, require_mount: str | None = None):
        self.root, self.run_name, self.require_mount = Path(root), run_name, require_mount

    def describe(self) -> dict:
        return {"kind": self.kind, "root": str(self.root), "run": self.run_name}

    def _run(self) -> Path:
        return self.root / self.run_name

    def check(self, mib: int = 8) -> dict:
        """Real write -> fsync -> read-back -> hash round trip on the destination (not just 'the path exists')."""
        rep: dict = {**self.describe()}
        if self.require_mount and not os.path.ismount(self.require_mount):
            raise BackupError(f"{self.require_mount} is not a mounted filesystem (Drive not mounted)")
        d = self._run() / ".storage_probe"
        d.mkdir(parents=True, exist_ok=True)
        blob = secrets.token_bytes(mib * 2**20)
        f = d / f"probe_{secrets.token_hex(4)}.bin"
        t0 = time.perf_counter()
        with open(f, "wb") as fh:
            fh.write(blob)
            fh.flush()
            os.fsync(fh.fileno())
        ok = _sha256(f) == hashlib.sha256(blob).hexdigest()
        f.unlink()
        shutil.rmtree(d, ignore_errors=True)
        if not ok:
            raise BackupError("storage read-back hash mismatch")
        free = shutil.disk_usage(self.root).free
        if free < 3 * 2**30:
            raise BackupError(f"only {free / 2**30:.1f} GiB free on backup storage (need >= 3)")
        rep.update({"roundtrip_ok": True, "write_mib_per_s": round(mib / max(time.perf_counter() - t0, 1e-6), 1),
                    "free_gib": round(free / 2**30, 2)})
        return rep

    def put_dir(self, local: Path, rel: str) -> dict:
        local, dst = Path(local), self._run() / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".partial-{dst.name}-{secrets.token_hex(3)}"
        shutil.copytree(local, tmp)
        errs = verify_dir(tmp)
        if errs:
            shutil.rmtree(tmp, ignore_errors=True)
            raise BackupError(f"copy of {rel} failed verification on backup storage: {errs[:3]}")
        old = dst.parent / f".old-{dst.name}-{secrets.token_hex(3)}"
        if dst.exists():
            dst.rename(old)
        tmp.rename(dst)
        shutil.rmtree(old, ignore_errors=True)
        return {"rel": rel, "files": len(manifest_files(dst))}

    def put_files(self, files: dict[str, Path], rel: str) -> dict:
        d = self._run() / rel
        d.mkdir(parents=True, exist_ok=True)
        for name, src in files.items():
            tmp = d / f".partial-{name}"
            shutil.copyfile(src, tmp)
            if _sha256(tmp) != _sha256(src):
                tmp.unlink(missing_ok=True)
                raise BackupError(f"run file {name} failed verification on backup storage")
            os.replace(tmp, d / name)
        return {"rel": rel, "files": len(files)}

    def list_dirs(self, rel: str) -> list[str]:
        d = self._run() / rel
        return sorted(p.name for p in d.iterdir() if p.is_dir() and not p.name.startswith(".")) if d.exists() else []

    def delete_dir(self, rel: str) -> None:
        shutil.rmtree(self._run() / rel, ignore_errors=True)

    def get_dir(self, rel: str, dest: Path) -> None:
        shutil.copytree(self._run() / rel, dest)

    def get_files(self, rel: str, dest: Path) -> list[str]:
        d = self._run() / rel
        if not d.exists():
            return []
        dest.mkdir(parents=True, exist_ok=True)
        names = [p.name for p in d.iterdir() if p.is_file() and not p.name.startswith(".")]
        for n in names:
            shutil.copyfile(d / n, dest / n)
        return names


# ------------------------------------------------------------------------------------------------ Hugging Face backend
class HFBackend:
    """Private HF model repo. `api` is injectable (tests use a fake); token comes from HF_TOKEN and is never logged."""
    kind = "hf"

    def __init__(self, repo_id: str, run_name: str, api=None, token: str | None = None):
        self.repo_id, self.run_name = repo_id, run_name
        self._token = token if token is not None else os.environ.get("HF_TOKEN")
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi(token=self._token)
        self.api = api

    def describe(self) -> dict:
        return {"kind": self.kind, "repo_id": self.repo_id, "run": self.run_name}

    def _p(self, rel: str) -> str:
        return f"{self.run_name}/{rel}".rstrip("/")

    def check(self, mib: int = 1) -> dict:
        info = self.api.repo_info(self.repo_id, repo_type="model")
        if getattr(info, "private", None) is not True:
            raise BackupError(f"{self.repo_id} is not a PRIVATE repo: refusing to upload training artifacts")
        probe = secrets.token_bytes(mib * 2**20)
        rel = self._p(f".storage_probe/probe_{secrets.token_hex(4)}.bin")
        self.api.upload_file(path_or_fileobj=probe, path_in_repo=rel, repo_id=self.repo_id, repo_type="model",
                             commit_message="storage probe")
        got = Path(self.api.hf_hub_download(self.repo_id, rel, repo_type="model", force_download=True)).read_bytes()
        self.api.delete_file(rel, repo_id=self.repo_id, repo_type="model", commit_message="remove storage probe")
        if hashlib.sha256(got).hexdigest() != hashlib.sha256(probe).hexdigest():
            raise BackupError("HF read-back hash mismatch")
        return {**self.describe(), "private": True, "roundtrip_ok": True}

    def _verify_remote(self, expected: dict[str, tuple[int, str, str]]) -> None:
        """expected: {repo_path: (size, sha256, git_sha1)}. LFS files carry sha256; small files a git blob id."""
        infos = self.api.get_paths_info(self.repo_id, list(expected), repo_type="model", expand=True)
        seen = {}
        for i in infos:
            lfs = getattr(i, "lfs", None)
            seen[i.path] = (getattr(i, "size", None), getattr(lfs, "sha256", None) if lfs else None, getattr(i, "blob_id", None))
        bad = []
        for path, (size, sha, gsha) in expected.items():
            got = seen.get(path)
            if got is None:
                bad.append(f"{path}: missing remotely")
            elif got[0] != size or (got[1] is not None and got[1] != sha) or (got[1] is None and got[2] != gsha):
                bad.append(f"{path}: size/hash mismatch remotely")
        if bad:
            raise BackupError(f"remote verification failed: {bad[:3]}")

    def put_dir(self, local: Path, rel: str) -> dict:
        local = Path(local)
        self.api.upload_folder(folder_path=str(local), path_in_repo=self._p(rel), repo_id=self.repo_id, repo_type="model",
                               commit_message=f"backup {self._p(rel)}", delete_patterns=["*"])
        files = manifest_files(local)
        self._verify_remote({f"{self._p(rel)}/{r}": (m["size"], m["sha256"], git_blob_sha1(local / r)) for r, m in files.items()})
        return {"rel": rel, "files": len(files)}

    def put_files(self, files: dict[str, Path], rel: str) -> dict:
        from huggingface_hub import CommitOperationAdd
        ops = [CommitOperationAdd(path_in_repo=f"{self._p(rel)}/{n}", path_or_fileobj=str(p)) for n, p in files.items()]
        self.api.create_commit(self.repo_id, operations=ops, repo_type="model", commit_message=f"backup {self._p(rel)}")
        self._verify_remote({f"{self._p(rel)}/{n}": (Path(p).stat().st_size, _sha256(Path(p)), git_blob_sha1(Path(p)))
                             for n, p in files.items()})
        return {"rel": rel, "files": len(files)}

    def _listing(self) -> list[str]:
        return [f for f in self.api.list_repo_files(self.repo_id, repo_type="model") if f.startswith(self.run_name + "/")]

    def list_dirs(self, rel: str) -> list[str]:
        pre = self._p(rel) + "/"
        return sorted({f[len(pre):].split("/")[0] for f in self._listing() if f.startswith(pre) and "/" in f[len(pre):]})

    def delete_dir(self, rel: str) -> None:
        self.api.delete_folder(self._p(rel), repo_id=self.repo_id, repo_type="model", commit_message=f"prune {self._p(rel)}")

    def _download(self, rel: str, dest: Path) -> list[str]:
        pre = self._p(rel) + "/"
        names = [f for f in self._listing() if f.startswith(pre)]
        for f in names:
            src = Path(self.api.hf_hub_download(self.repo_id, f, repo_type="model"))
            out = dest / f[len(pre):]
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, out)
        return names

    def get_dir(self, rel: str, dest: Path) -> None:
        if not self._download(rel, Path(dest)):
            raise BackupError(f"{rel} not found in backup")

    def get_files(self, rel: str, dest: Path) -> list[str]:
        return [Path(n).name for n in self._download(rel, Path(dest))]


# ------------------------------------------------------------------------------------------------ mirror logic
class ExternalBackup:
    """Called by the training loop after every verified checkpoint / best-adapter write. Retries, then raises."""

    def __init__(self, backend, run_dir: Path, keep_checkpoints: int = 2, retries: int = 3, log: Callable[[str], None] = print,
                 sleep: Callable[[float], None] = time.sleep):
        self.b, self.run_dir, self.keep, self.retries, self.log, self.sleep = backend, Path(run_dir), keep_checkpoints, retries, log, sleep
        self.events: list[dict] = []

    def _retry(self, what: str, fn):
        last = None
        for i in range(1, self.retries + 1):
            try:
                t0 = time.perf_counter()
                r = fn()
                ev = {"what": what, "ok": True, "attempt": i, "seconds": round(time.perf_counter() - t0, 2),
                      "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **(r or {})}
                self.events.append(ev)
                self._journal(ev)
                self.log(f"[backup] {what} -> {self.b.kind} verified ({ev.get('files', '?')} files, {ev['seconds']} s)")
                return r
            except Exception as e:  # noqa: BLE001 - reported, retried, then escalated
                last = e
                self.log(f"[backup] {what} attempt {i}/{self.retries} FAILED: {type(e).__name__}: {str(e)[:200]}")
                self.sleep(min(2 ** i, 30))
        ev = {"what": what, "ok": False, "error": f"{type(last).__name__}: {str(last)[:300]}"}
        self.events.append(ev)
        self._journal(ev)
        raise BackupError(f"external backup of {what} failed {self.retries} times: {last}")

    def _journal(self, ev: dict) -> None:
        with open(self.run_dir / "backup_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(ev) + "\n")

    def checkpoint(self, ckpt: Path) -> None:
        self._retry(f"checkpoints/{ckpt.name}", lambda: self.b.put_dir(ckpt, f"checkpoints/{ckpt.name}"))
        self.run_files()
        names = self.b.list_dirs("checkpoints")
        for old in names[:-self.keep] if self.keep else []:
            self.b.delete_dir(f"checkpoints/{old}")          # pruned only after the newer copy verified remotely

    def best_adapter(self, best: Path) -> None:
        self._retry("best_adapter", lambda: self.b.put_dir(best, "best_adapter"))

    def run_files(self) -> None:
        files = {n: self.run_dir / n for n in RUN_FILES + ("backup_log.jsonl",) if (self.run_dir / n).is_file()}
        if files:
            self._retry("run_files", lambda: self.b.put_files(files, "run_files"))


# ------------------------------------------------------------------------------------------------ restore
def restore_run(backend, run_dir: Path, log: Callable[[str], None] = print) -> dict:
    """Fresh runtime: rebuild <run_dir> from the newest backup checkpoint that verifies, plus best adapter + run files.
    Refuses to overwrite a non-empty run_dir. Unverifiable remote copies are skipped, never used."""
    run_dir = Path(run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise BackupError(f"{run_dir} is not empty: refusing to overwrite (restore into a new directory)")
    stage = run_dir.with_name(run_dir.name + f".restoring-{secrets.token_hex(3)}")
    (stage / "checkpoints").mkdir(parents=True)
    rep: dict = {"backend": backend.describe(), "checkpoint": None, "rejected": [], "best_adapter": None}
    for name in reversed(backend.list_dirs("checkpoints")):
        dst = stage / "checkpoints" / name
        try:
            backend.get_dir(f"checkpoints/{name}", dst)
        except Exception as e:  # noqa: BLE001
            rep["rejected"].append({name: f"download failed: {e}"})
            shutil.rmtree(dst, ignore_errors=True)
            continue
        errs = verify_dir(dst)
        if errs:
            rep["rejected"].append({name: errs[:3]})
            shutil.rmtree(dst, ignore_errors=True)
            continue
        rep["checkpoint"] = name
        break
    if "best_adapter" in backend.list_dirs(""):
        backend.get_dir("best_adapter", stage / "best_adapter")
        errs = verify_dir(stage / "best_adapter")
        if errs:
            shutil.rmtree(stage, ignore_errors=True)
            raise BackupError(f"backed-up best adapter does not verify: {errs[:3]}")
        rep["best_adapter"] = "verified"
    rep["run_files"] = backend.get_files("run_files", stage)
    if rep["checkpoint"] is None and rep["best_adapter"] is None:
        shutil.rmtree(stage, ignore_errors=True)
        raise BackupError(f"no verifiable checkpoint or best adapter in backup (rejected: {rep['rejected']})")
    if run_dir.exists():
        run_dir.rmdir()
    stage.rename(run_dir)
    log(f"[restore] {run_dir}: checkpoint {rep['checkpoint']}, best adapter {rep['best_adapter']}, "
        f"{len(rep['run_files'])} run files")
    return rep


def make_backend(spec: str, run_name: str):
    """'dir:/content/drive/MyDrive/dd_backup' or 'hf:<user>/<private-repo>'."""
    kind, _, target = spec.partition(":")
    if kind == "dir" and target:
        mount = "/content/drive" if target.startswith("/content/drive/") else None
        return DirBackend(target, run_name, require_mount=mount)
    if kind == "hf" and target:
        return HFBackend(target, run_name)
    raise BackupError(f"unknown backup spec {spec!r} (use dir:<path> or hf:<user>/<private repo>)")
