"""Phase 06 recovery regression tests (CPU, tiny model; nothing here is GPU evidence).

Covers: inherited invalid MPLBACKEND, line-buffered child output, plotting failure after completed optimization +
finalize-only recovery without retraining, verified external backups (dir + fake HF), restore into a fresh run dir,
evidence-archive restoration (corruption / traversal / conflicts) and the reuse decision on the REAL archived evidence."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

import scripts.colab_support as cs  # noqa: E402
import scripts.train as tr  # noqa: E402
from src import backup as bk  # noqa: E402
from src.tiny_model import make_model, make_tokenizer  # noqa: E402
from src.training import (BEST_DIR, attach_lora, config_fingerprint, train, valid_checkpoints, verify_dir,  # noqa: E402
                          write_manifest)
from src.training_data import prepare_split  # noqa: E402
from tests.training_fixtures import cfg as make_cfg  # noqa: E402
from tests.training_fixtures import synthetic_records  # noqa: E402

ROOT = Path(tr.ROOT)
PY = sys.executable
COLAB_BACKEND = "module://matplotlib_inline.backend_inline"
TOK = make_tokenizer()
TRAIN, _ = prepare_split(TOK, synthetic_records(8, "tr"), 10**6, "train")
VAL, _ = prepare_split(TOK, synthetic_records(3, "va"), 10**6, "validation")


def _env(**kv):
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONUNBUFFERED", "MPLBACKEND")}
    e.update(kv)
    return e


# ------------------------------------------------------------------------------------------------ R.05 matplotlib
def test_inherited_colab_backend_breaks_plain_import():
    """Reproduces the production failure mechanism (if matplotlib_inline is absent, as in the T4 venv)."""
    try:
        import matplotlib_inline  # noqa: F401
        pytest.skip("matplotlib_inline installed: the failure cannot be reproduced here")
    except ImportError:
        pass
    r = subprocess.run([PY, "-c", "import matplotlib"], env=_env(MPLBACKEND=COLAB_BACKEND), capture_output=True, text=True)
    assert r.returncode != 0 and "is not a valid value for backend" in r.stderr


def test_plot_loss_curve_survives_inherited_invalid_backend(tmp_path):
    code = ("import sys; sys.path.insert(0, sys.argv[1]);"
            "from src.training import TrainerState, plot_loss_curve;"
            "s = TrainerState(history=[{'step': 1, 'loss': 1.0}, {'step': 2, 'loss': 0.5}],"
            " eval_history=[{'step': 2, 'val_loss': 0.6}], best_step=2);"
            "p = plot_loss_curve(s, __import__('pathlib').Path(sys.argv[2]), 't');"
            "import matplotlib; print(matplotlib.get_backend())")
    out = tmp_path / "loss_curve.png"
    r = subprocess.run([PY, "-c", code, str(ROOT), str(out)], env=_env(MPLBACKEND=COLAB_BACKEND), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().lower() == "agg"
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.stat().st_size > 5000
    assert not list(tmp_path.glob("*.tmp.png"))


def test_train_cli_overrides_inherited_backend_before_any_import():
    r = subprocess.run([PY, str(ROOT / "scripts" / "train.py"), "--help"],
                       env=_env(MPLBACKEND=COLAB_BACKEND), capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and "--finalize-only" in r.stdout
    code = (f"import runpy, os; m = runpy.run_path({str(ROOT / 'scripts' / 'train.py')!r});"
            "import matplotlib.pyplot; print(os.environ['MPLBACKEND'], m['_INHERITED_MPLBACKEND'])")
    r = subprocess.run([PY, "-c", code], env=_env(MPLBACKEND=COLAB_BACKEND), capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["Agg", COLAB_BACKEND]


# ------------------------------------------------------------------------------------------------ R.06 streaming
def test_progress_lines_stream_through_a_pipe_without_pythonunbuffered():
    """The parent must see the first line long before the child exits, with PYTHONUNBUFFERED unset (block-buffered pipe)."""
    code = (f"import runpy, time; m = runpy.run_path({str(ROOT / 'scripts' / 'train.py')!r});"
            "m['log']('[init] first'); time.sleep(3); m['log']('[init] second')")
    t0 = time.perf_counter()
    p = subprocess.Popen([PY, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
                         env=_env(), cwd=ROOT)
    first = p.stdout.readline()
    t_first = time.perf_counter() - t0
    second = p.stdout.readline()
    t_second = time.perf_counter() - t0
    p.wait()
    assert "[init] first" in first and "[init] second" in second
    assert t_second - t_first > 2.0, (t_first, t_second)          # first line arrived ~3 s before the second


def test_control_plain_print_is_block_buffered_in_a_pipe():
    """Control experiment: without the fix the first line only appears when the child exits."""
    code = "import time; print('first'); time.sleep(2); print('second')"
    t0 = time.perf_counter()
    p = subprocess.Popen([PY, "-c", code], stdout=subprocess.PIPE, text=True, bufsize=1, env=_env())
    p.stdout.readline()
    t_first = time.perf_counter() - t0
    p.wait()
    assert t_first > 1.5


# ------------------------------------------------------------------------------------------------ R.07 finalization
def _build(c, seed=0):
    torch.manual_seed(seed)
    return attach_lora(make_model(TOK, seed=seed), c)


def _fp(c):
    return config_fingerprint(c, {"train": "x"})


def _hashes(d: Path) -> dict:
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()}


def test_plot_failure_after_optimization_then_finalize_only_without_retraining(tmp_path, monkeypatch):
    import src.training as T
    c = make_cfg()
    out = tmp_path / "run"
    model, _ = _build(c)

    def boom(*a, **k):
        raise ValueError("Key backend: 'module://matplotlib_inline.backend_inline' is not a valid value for backend")
    monkeypatch.setattr(T, "plot_loss_curve", boom)
    s1 = train(c, model, TOK, TRAIN, VAL, out, fingerprint=_fp(c), device="cpu", base_factory=lambda: make_model(TOK, seed=0),
               log=lambda m: None)
    assert s1["finished"] and s1["complete"] is False
    assert s1["finalization"]["loss_curve"]["ok"] is False and "not a valid value" in s1["finalization"]["loss_curve"]["error"]
    assert s1["adapter_reload_check"]["ok"] is True                     # reload check still ran after the plot failure
    summary_on_disk = json.loads((out / "training_summary.json").read_text(encoding="utf-8"))
    assert summary_on_disk["complete"] is False and summary_on_disk["global_step"] == s1["global_step"]
    ok, bad = valid_checkpoints(out)
    assert ok and not bad and verify_dir(out / BEST_DIR) == []
    best_before, log_before = _hashes(out / BEST_DIR), (out / "train_log.jsonl").read_text(encoding="utf-8")
    monkeypatch.undo()

    model2, _ = _build(c, seed=123)                                    # a fresh process would start from a new model
    msgs = []
    s2 = train(c, model2, TOK, TRAIN, VAL, out, fingerprint=_fp(c), device="cpu", base_factory=lambda: make_model(TOK, seed=0),
               log=msgs.append, finalize_only=True)
    assert s2["complete"] is True and s2["finalization"]["loss_curve"]["ok"] is True
    assert s2["global_step"] == s1["global_step"] and s2["best_step"] == s1["best_step"]
    assert s2["train_seconds_total"] == s1["train_seconds_total"]                # no optimizer step ran
    assert any("no optimizer steps will run" in m for m in msgs)
    assert _hashes(out / BEST_DIR) == best_before                              # the trained adapter was never rewritten
    assert (out / "train_log.jsonl").read_text(encoding="utf-8") == log_before
    assert (out / "loss_curve.png").read_bytes()[:4] == b"\x89PNG"
    s3 = train(c, _build(c)[0], TOK, TRAIN, VAL, out, fingerprint=_fp(c), device="cpu",
               base_factory=lambda: make_model(TOK, seed=0), log=lambda m: None, finalize_only=True)
    assert s3["complete"] is True and _hashes(out / BEST_DIR) == best_before   # idempotent


def test_finalize_only_refuses_unfinished_or_missing_run(tmp_path):
    from src.training import TrainingAbort
    c = make_cfg()
    with pytest.raises(TrainingAbort, match="no intact checkpoint"):
        train(c, _build(c)[0], TOK, TRAIN, VAL, tmp_path / "empty", fingerprint=_fp(c), device="cpu", log=lambda m: None,
              finalize_only=True)
    out = tmp_path / "run"
    train(c, _build(c)[0], TOK, TRAIN, VAL, out, fingerprint=_fp(c), device="cpu", log=lambda m: None)
    ok, _ = valid_checkpoints(out)
    st = json.loads((ok[-1] / "trainer_state.json").read_text(encoding="utf-8"))
    st["state"]["finished"] = False                                      # simulate an interrupted (unfinished) run
    (ok[-1] / "trainer_state.json").write_text(json.dumps(st), encoding="utf-8")
    write_manifest(ok[-1])
    with pytest.raises(TrainingAbort, match="not a finished run"):
        train(c, _build(c)[0], TOK, TRAIN, VAL, out, fingerprint=_fp(c), device="cpu", log=lambda m: None, finalize_only=True)


# ------------------------------------------------------------------------------------------------ R.08 backups
def _complete_dir(d: Path, files: dict[str, bytes]) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for n, b in files.items():
        (d / n).write_bytes(b)
    write_manifest(d)
    return d


def test_dir_backend_verifies_prunes_and_restores(tmp_path):
    run = tmp_path / "local"
    run.mkdir()
    (run / "train_log.jsonl").write_text('{"step": 1}\n')
    b = bk.DirBackend(tmp_path / "ext", "r1")
    assert b.check(mib=1)["roundtrip_ok"]
    eb = bk.ExternalBackup(b, run, keep_checkpoints=2, sleep=lambda s: None, log=lambda m: None)
    for step in (25, 50, 75):
        eb.checkpoint(_complete_dir(run / "checkpoints" / f"step-{step:06d}", {"training_state.pt": bytes([step]) * 100}))
    eb.best_adapter(_complete_dir(run / BEST_DIR, {"adapter_model.safetensors": b"w" * 50}))
    assert b.list_dirs("checkpoints") == ["step-000050", "step-000075"]          # bounded: older copies pruned after verify
    assert (tmp_path / "ext" / "r1" / "run_files" / "train_log.jsonl").exists()
    assert all(e["ok"] for e in eb.events)
    # a crash mid-copy leaves a .partial dir: never listed, never restored; a corrupt newest copy is skipped
    (tmp_path / "ext" / "r1" / "checkpoints" / ".partial-step-000100-abc").mkdir()
    (tmp_path / "ext" / "r1" / "checkpoints" / "step-000075" / "training_state.pt").write_bytes(b"corrupt")
    rep = bk.restore_run(b, tmp_path / "fresh" / "r1", log=lambda m: None)
    assert rep["checkpoint"] == "step-000050" and rep["rejected"] and rep["best_adapter"] == "verified"
    assert verify_dir(tmp_path / "fresh" / "r1" / "checkpoints" / "step-000050") == []
    with pytest.raises(bk.BackupError, match="not empty"):
        bk.restore_run(b, tmp_path / "fresh" / "r1", log=lambda m: None)


def test_backup_failure_is_retried_then_raised(tmp_path):
    class Broken(bk.DirBackend):
        def put_dir(self, local, rel):
            raise OSError("Transport endpoint is not connected")
    run = tmp_path / "local"
    eb = bk.ExternalBackup(Broken(tmp_path / "ext", "r"), run, retries=3, sleep=lambda s: None, log=lambda m: None)
    run.mkdir()
    with pytest.raises(bk.BackupError, match="failed 3 times"):
        eb.checkpoint(_complete_dir(run / "checkpoints" / "step-000001", {"a": b"1"}))
    assert [e["ok"] for e in eb.events] == [False]
    assert "Transport endpoint" in (run / "backup_log.jsonl").read_text()


def test_training_stops_when_backup_fails_and_local_state_stays_resumable(tmp_path):
    class Broken(bk.DirBackend):
        def put_dir(self, local, rel):
            raise OSError("drive gone")
    c = make_cfg()
    out = tmp_path / "run"
    out.mkdir()
    eb = bk.ExternalBackup(Broken(tmp_path / "ext", "r"), out, retries=1, sleep=lambda s: None, log=lambda m: None)
    with pytest.raises(bk.BackupError):
        train(c, _build(c)[0], TOK, TRAIN, VAL, out, fingerprint=_fp(c), device="cpu", log=lambda m: None, backup=eb)
    assert valid_checkpoints(out)[0] or (out / BEST_DIR).exists()     # what was written locally is intact


def test_full_training_with_dir_backup_then_restore_and_finalize(tmp_path):
    c = make_cfg()
    out = tmp_path / "local" / "run"
    out.mkdir(parents=True)
    b = bk.DirBackend(tmp_path / "drive", "run")
    eb = bk.ExternalBackup(b, out, keep_checkpoints=2, sleep=lambda s: None, log=lambda m: None)
    s = train(c, _build(c)[0], TOK, TRAIN, VAL, out, fingerprint=_fp(c), device="cpu",
              base_factory=lambda: make_model(TOK, seed=0), log=lambda m: None, backup=eb)
    assert s["complete"] is True
    ext = tmp_path / "drive" / "run"
    assert verify_dir(ext / BEST_DIR) == [] and len(b.list_dirs("checkpoints")) == 2
    assert json.loads((ext / "run_files" / "training_summary.json").read_text())["complete"] is True
    assert (ext / "run_files" / "loss_curve.png").exists()
    shutil.rmtree(tmp_path / "local")                                  # the runtime reset
    rep = bk.restore_run(b, tmp_path / "new" / "run", log=lambda m: None)
    assert rep["best_adapter"] == "verified" and rep["checkpoint"]
    new = tmp_path / "new" / "run"
    assert _hashes(new / BEST_DIR) == _hashes(ext / BEST_DIR)
    s2 = train(c, _build(c, seed=5)[0], TOK, TRAIN, VAL, new, fingerprint=_fp(c), device="cpu",
               base_factory=lambda: make_model(TOK, seed=0), log=lambda m: None, finalize_only=True)
    assert s2["complete"] and s2["global_step"] == s["global_step"] and s2["best_step"] == s["best_step"]


class FakeHf:
    """Minimal in-memory stand-in for huggingface_hub.HfApi (atomic commits, LFS sha256 for large files)."""
    def __init__(self, private=True, corrupt=False):
        self.files, self.private, self.corrupt = {}, private, corrupt

    def repo_info(self, repo_id, repo_type):
        return type("I", (), {"private": self.private})()

    def upload_file(self, path_or_fileobj, path_in_repo, **k):
        self.files[path_in_repo] = path_or_fileobj

    def hf_hub_download(self, repo_id, filename, **k):
        p = Path(os.environ["FAKE_HF_CACHE"]) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.files[filename])
        return str(p)

    def delete_file(self, path, **k):
        self.files.pop(path)

    def upload_folder(self, folder_path, path_in_repo, delete_patterns=None, **k):
        for f in [x for x in self.files if x.startswith(path_in_repo + "/")]:
            del self.files[f]
        for p in Path(folder_path).rglob("*"):
            if p.is_file():
                data = p.read_bytes()
                self.files[f"{path_in_repo}/{p.relative_to(folder_path).as_posix()}"] = data + (b"!" if self.corrupt else b"")

    def get_paths_info(self, repo_id, paths, **k):
        out = []
        for p in paths:
            if p in self.files:
                d = self.files[p]
                lfs = type("L", (), {"sha256": hashlib.sha256(d).hexdigest()})() if len(d) > 64 else None
                out.append(type("P", (), {"path": p, "size": len(d), "lfs": lfs,
                                          "blob_id": hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()})())
        return out

    def list_repo_files(self, repo_id, **k):
        return sorted(self.files)

    def delete_folder(self, path, **k):
        for f in [x for x in self.files if x.startswith(path + "/")]:
            del self.files[f]


def test_hf_backend_refuses_public_repo_and_detects_bad_upload(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_HF_CACHE", str(tmp_path / "cache"))
    with pytest.raises(bk.BackupError, match="PRIVATE"):
        bk.HFBackend("u/r", "run", api=FakeHf(private=False), token="x").check()
    assert bk.HFBackend("u/r", "run", api=FakeHf(), token="x").check()["roundtrip_ok"]
    d = _complete_dir(tmp_path / "ckpt" / "step-000001", {"training_state.pt": b"x" * 200, "small.json": b"{}"})
    good = bk.HFBackend("u/r", "run", api=FakeHf(), token="x")
    assert good.put_dir(d, "checkpoints/step-000001")["files"] == 4
    assert good.list_dirs("checkpoints") == ["step-000001"]
    good.get_dir("checkpoints/step-000001", tmp_path / "back")
    assert verify_dir(tmp_path / "back") == []
    with pytest.raises(bk.BackupError, match="remote verification failed"):
        bk.HFBackend("u/r", "run", api=FakeHf(corrupt=True), token="x").put_dir(d, "checkpoints/step-000001")


def test_make_backend_specs():
    assert isinstance(bk.make_backend("dir:/tmp/x", "r"), bk.DirBackend)
    assert bk.make_backend("dir:/content/drive/MyDrive/b", "r").require_mount == "/content/drive"
    with pytest.raises(bk.BackupError):
        bk.make_backend("s3:bucket", "r")


# ------------------------------------------------------------------------------------------------ train.py storage policy
def _gates_pass(monkeypatch):
    monkeypatch.setattr(tr, "production_gates", lambda cfg, root: {"passed": True})


def test_production_refuses_without_external_backup(monkeypatch, capsys):
    _gates_pass(monkeypatch)
    assert tr.main(["--config", str(ROOT / "configs/training.yaml")]) == 5
    assert "without verified external backup" in capsys.readouterr().err


def test_production_refuses_unusable_backup_and_backup_with_foreign_checkpoints(monkeypatch, tmp_path, capsys):
    _gates_pass(monkeypatch)
    cfg = tr.load_yaml(ROOT / "configs/training.yaml")
    assert tr.main(["--config", str(ROOT / "configs/training.yaml"), "--backup", "s3:nope", "--output-dir", str(tmp_path / "o")]) == 10
    ext = tmp_path / "ext"
    _complete_dir(ext / cfg["run_name"] / "checkpoints" / "step-000025", {"training_state.pt": b"x"})
    rc = tr.main(["--config", str(ROOT / "configs/training.yaml"), "--backup", f"dir:{ext}", "--output-dir", str(tmp_path / "o")])
    assert rc == 10 and "already holds checkpoints" in capsys.readouterr().err


def test_cli_end_to_end_recovery_diagnostic(tmp_path):
    """Tiny-model CLI: train with backup -> lose local disk -> --restore-backup -> --finalize-only (no retraining)."""
    cfgp = str(ROOT / "configs/training.yaml")
    run_name = tr.load_yaml(ROOT / "configs/training.yaml")["run_name"]
    common = ["--config", cfgp, "--diagnostic", "--tiny-model", "--max-steps", "2", "--limit-train", "8", "--limit-val", "2"]
    ext = tmp_path / "ext"
    assert tr.main(common + ["--output-dir", str(tmp_path / "a"), "--backup", f"dir:{ext}"]) == 0
    s1 = json.loads((tmp_path / "a" / run_name / "training_summary.json").read_text(encoding="utf-8"))
    assert s1["complete"] is True and s1["finished"]
    shutil.rmtree(tmp_path / "a")
    assert tr.main(["--restore-backup", f"dir:{ext}", "--run-name", run_name, "--output-dir", str(tmp_path / "b")]) == 0
    assert tr.main(common + ["--output-dir", str(tmp_path / "b"), "--backup", f"dir:{ext}", "--finalize-only"]) == 0
    s2 = json.loads((tmp_path / "b" / run_name / "training_summary.json").read_text(encoding="utf-8"))
    assert s2["complete"] and s2["global_step"] == s1["global_step"] and s2["finalize_only_session"] is True
    assert s2["train_seconds_total"] == s1["train_seconds_total"]


# ------------------------------------------------------------------------------------------------ R.09 evidence restore
P01 = ROOT / "artifacts" / "phase01" / "verified_20261210T203816Z_2x8"
BASE = ROOT / "artifacts" / "baseline" / "evidence_20261210"


def _zip_phase01(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for n in ("environment_lock.json", "pip_freeze_colab.txt"):
            z.write(P01 / n, n)
        for f in sorted(P01.iterdir()):
            if f.name not in ("environment_lock.json", "pip_freeze_colab.txt"):
                z.write(f, f"runs/20261210T203816Z_qwen3-1.7b_2x8/{f.name}")
    return path


def _zip_baseline(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for f in sorted(BASE.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(BASE).as_posix())
    return path


def _cs(capsys, args):
    capsys.readouterr()
    rc = cs.main(args)
    return rc, json.loads(capsys.readouterr().out)


@pytest.mark.skipif(not P01.exists() or not BASE.exists(), reason="archived evidence not in this checkout")
def test_restore_real_evidence_is_idempotent_and_reuse_decision_passes_gates(tmp_path, capsys):
    p01, base = _zip_phase01(tmp_path / "p01.zip"), _zip_baseline(tmp_path / "base.zip")
    P = tmp_path / "persist"
    rc, r = _cs(capsys, ["restore-evidence", "--zip", str(p01), "--kind", "phase01", "--dest", str(P / "phase01")])
    assert rc == 0 and r["status"] == "restored"
    rc, r = _cs(capsys, ["restore-evidence", "--zip", str(base), "--kind", "baseline", "--dest", str(P / "baseline")])
    assert rc == 0 and r["status"] == "restored"
    rc, r = _cs(capsys, ["restore-evidence", "--zip", str(base), "--kind", "baseline", "--dest", str(P / "baseline")])
    assert rc == 0 and r["status"] == "already_restored_identical"
    assert (P / "baseline.restore_record.json").exists() and not (P / "baseline" / "baseline.restore_record.json").exists()
    rc, sel = _cs(capsys, ["make-config", "--profile", "2x8", "--persist-root", str(P), "--out-dir", str(tmp_path / "sel")])
    assert rc == 0
    smoke = P / "phase01" / "runs" / "20261210T203816Z_qwen3-1.7b_2x8" / "smoke_test.json"
    rc, r = _cs(capsys, ["check-compat", "--config", sel["training_config"], "--lock", str(P / "phase01" / "environment_lock.json"),
                         "--smoke-json", str(smoke)])
    assert r["smoke_gate_errors"] == [] and r["baseline_gate_errors"] == []
    assert not [e for e in r["approval_errors"] if "library versions" not in e]      # local libs may legitimately differ
    # the FAILED first smoke run must never be accepted as GPU evidence
    failed = ROOT / "artifacts" / "phase01" / "failed_20261210T195131Z_2x8" / "smoke_test.json"
    rc, r = _cs(capsys, ["check-compat", "--config", sel["training_config"], "--lock", str(P / "phase01" / "environment_lock.json"),
                         "--smoke-json", str(failed)])
    assert r["reuse_smoke"] is False and r["smoke_gate_errors"]


def _tamper(src: Path, dst: Path, member: str, data: bytes | None = None, extra: tuple | None = None) -> Path:
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w") as zo:
        for n in zi.namelist():
            zo.writestr(n, data if (n == member and data is not None) else zi.read(n))
        if extra:
            zo.writestr(*extra)
    return dst


@pytest.mark.skipif(not BASE.exists(), reason="archived evidence not in this checkout")
def test_restore_evidence_rejections(tmp_path, capsys):
    good = _zip_baseline(tmp_path / "base.zip")
    P = tmp_path / "P"
    # wrong expected hash
    rc, r = _cs(capsys, ["restore-evidence", "--zip", str(good), "--kind", "baseline", "--dest", str(P / "b1"), "--expect-sha256", "0" * 64])
    assert rc == 1 and "expected" in r["error"] and not (P / "b1").exists()
    # truncated (corrupt) archive
    bad = tmp_path / "trunc.zip"
    bad.write_bytes(good.read_bytes()[: good.stat().st_size // 2])
    rc, r = _cs(capsys, ["restore-evidence", "--zip", str(bad), "--kind", "baseline", "--dest", str(P / "b2")])
    assert rc == 1 and "corrupt" in r["error"] and not (P / "b2").exists()
    # flipped bytes inside a member -> CRC failure
    raw = bytearray(good.read_bytes())
    i = raw.find(b"validation/metrics.json") + 200
    raw[i:i + 8] = b"XXXXXXXX"
    crc = tmp_path / "crc.zip"
    crc.write_bytes(bytes(raw))
    rc, r = _cs(capsys, ["restore-evidence", "--zip", str(crc), "--kind", "baseline", "--dest", str(P / "b3")])
    assert rc == 1 and not (P / "b3").exists()
    # path traversal / weights / missing required files
    for extra, why in ((("../evil.json", "{}"), "refused"), (("w/adapter_model.safetensors", "x"), "refused")):
        z = _tamper(good, tmp_path / "t.zip", "", extra=extra)
        rc, r = _cs(capsys, ["restore-evidence", "--zip", str(z), "--kind", "baseline", "--dest", str(P / "b4")])
        assert rc == 1 and why in r["error"] and not (P / "b4").exists()
    rc, r = _cs(capsys, ["restore-evidence", "--zip", str(good), "--kind", "phase01", "--dest", str(P / "b5")])
    assert rc == 1 and "missing" in r["error"]
    # destination already holds DIFFERENT evidence -> refused, nothing overwritten
    rc, _ = _cs(capsys, ["restore-evidence", "--zip", str(good), "--kind", "baseline", "--dest", str(P / "b6")])
    assert rc == 0
    edited = _tamper(good, tmp_path / "edited.zip", "test/metrics.json", data=b'{"headline": "better"}')
    before = (P / "b6" / "test" / "metrics.json").read_bytes()
    rc, r = _cs(capsys, ["restore-evidence", "--zip", str(edited), "--kind", "baseline", "--dest", str(P / "b6")])
    assert rc == 1 and r["conflicts"] == ["test/metrics.json"]
    assert (P / "b6" / "test" / "metrics.json").read_bytes() == before
