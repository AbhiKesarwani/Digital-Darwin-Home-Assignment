import json
import subprocess
import zipfile
from pathlib import Path

import pytest

import scripts.make_source_zip as msz

ROOT = Path(msz.ROOT)


def fake_token() -> str:
    return "hf_" + "A1b2C3d4" * 5          # built at runtime so this test file itself contains no credential-like literal


def make_tree(root: Path, files: dict[str, bytes]) -> None:
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def test_deny_rules():
    deny = ["x/.venv/lib/a.py", "src/__pycache__/m.pyc", "m.safetensors", "ckpt/model.bin", "a/b/weights.pt", ".env", ".env.local",
            "keys/server.pem", "creds/credentials.json", "my_secret_notes.txt", "hf_token.txt", "artifacts/training/x.json",
            "dist/a.zip", "notes.docx", "run/checkpoints/step-1/x.txt", "wandb/run.txt"]
    for rel in deny:
        assert msz.is_denied(rel), rel
    for rel in ["src/training.py", "data/train.jsonl", ".env.example", "configs/training.yaml", "docs/README.md", "tests/test_x.py"]:
        assert msz.is_denied(rel) is None, rel


def test_build_excludes_denied_and_verifies(tmp_path):
    src = tmp_path / "src_tree"
    make_tree(src, {"a.py": b"print(1)\n", "data/x.jsonl": b'{"a":1}\n', ".env": b"HF_TOKEN=abc\n", ".env.example": b"HF_TOKEN=\n",
                    ".venv/bin/python": b"x", "w.safetensors": b"\0" * 10, "__pycache__/a.pyc": b"x", "n.docx": b"x"})
    r = msz.build(src, tmp_path / "dist")
    names = zipfile.ZipFile(r["zip"]).namelist()
    assert sorted(names) == ["section_b/.env.example", "section_b/SOURCE_MANIFEST.json", "section_b/a.py", "section_b/data/x.jsonl"]
    out = tmp_path / "extract"
    zipfile.ZipFile(r["zip"]).extractall(out)
    assert msz.verify_dir(out / "section_b")["ok"]
    assert r["zip_sha256"] == msz.sha256_file(Path(r["zip"]))


def test_verify_detects_change_missing_and_extra(tmp_path):
    src = tmp_path / "s"
    make_tree(src, {"a.py": b"1", "b.py": b"2", "data/t.jsonl": b"3"})
    z = msz.build(src, tmp_path / "d")["zip"]
    for case in ("changed", "missing", "extra", "clean", "runtime_ok"):
        out = tmp_path / case
        zipfile.ZipFile(z).extractall(out)
        root = out / "section_b"
        if case == "changed":
            (root / "a.py").write_bytes(b"tampered")
        elif case == "missing":
            (root / "b.py").unlink()
        elif case == "extra":
            (root / "evil.py").write_bytes(b"x")
        elif case == "runtime_ok":
            make_tree(root, {"artifacts/x.json": b"{}", "configs/selected/t.yaml": b"a", "src/__pycache__/m.pyc": b"x"})
        r = msz.verify_dir(root)
        assert r["ok"] == (case in ("clean", "runtime_ok")), (case, r)
        if case == "changed":
            assert r["changed"] == ["a.py"]
        if case == "missing":
            assert r["missing"] == ["b.py"]
        if case == "extra":
            assert r["unexpected_extra"] == ["evil.py"]


def test_secret_content_refuses_build(tmp_path):
    src = tmp_path / "s"
    make_tree(src, {"ok.py": b"x = 1\n", "notes.md": f"token = {fake_token()}\n".encode()})
    with pytest.raises(msz.SourceError, match="credential-like"):
        msz.build(src, tmp_path / "d")
    assert not (tmp_path / "d").exists() or not list((tmp_path / "d").glob("*.zip"))
    make_tree(src, {"notes.md": b"clean\n", "k.txt": b"-----BEGIN " + b"OPENSSH PRIVATE KEY-----\nabc\n"})
    with pytest.raises(msz.SourceError):
        msz.build(src, tmp_path / "d2")


def test_oversized_file_refused(tmp_path):
    src = tmp_path / "s"
    make_tree(src, {"big.dat": b"0" * (msz.MAX_FILE_BYTES + 1)})
    with pytest.raises(msz.SourceError, match="refusing to ship"):
        msz.build(src, tmp_path / "d")


def test_git_tracking_is_respected_and_dirty_flagged(tmp_path):
    src = tmp_path / "g"
    make_tree(src, {"a.py": b"1\n", "ignored.txt": b"x\n", ".gitignore": b"ignored.txt\n"})
    run = lambda *a: subprocess.run(["git", *a], cwd=src, check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("add", ".")
    run("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "x")
    r = msz.build(src, tmp_path / "d", require_clean=True)
    assert "section_b/ignored.txt" not in zipfile.ZipFile(r["zip"]).namelist() and r["git_dirty"] is False and len(r["git_commit"]) == 40
    (src / "a.py").write_bytes(b"2\n")
    with pytest.raises(msz.SourceError, match="uncommitted"):
        msz.build(src, tmp_path / "d3", require_clean=True)
    assert msz.build(src, tmp_path / "d4")["git_dirty"] is True


def test_real_repo_snapshot_is_complete_and_clean_of_junk(tmp_path):
    r = msz.build(ROOT, tmp_path / "dist")
    z = zipfile.ZipFile(r["zip"])
    names = set(z.namelist())
    must = ["train.jsonl", "validation.jsonl", "test.jsonl", "DATASET_MANIFEST.json"]
    assert all(f"section_b/data/{m}" in names for m in must)
    for rel in ["scripts/train.py", "scripts/evaluate.py", "scripts/gpu_smoke_test.py", "scripts/colab_support.py", "src/training.py",
                "configs/training.yaml", "configs/baseline.yaml", "requirements.txt", "notebooks/master_gpu_execution.ipynb"]:
        assert f"section_b/{rel}" in names, rel
    bad = [n for n in names if any(x in n for x in (".venv", "__pycache__", ".safetensors", ".env", "checkpoints/", ".docx", "/dist/"))
           and not n.endswith(".env.example")]
    assert bad == [] and r["zip_bytes"] < 25 * 2**20
    out = tmp_path / "x"
    z.extractall(out)
    assert msz.verify_dir(out / "section_b")["ok"]
    # the frozen dataset is byte-identical inside the snapshot (every file in the dataset manifest still hashes correctly)
    man = json.loads((out / "section_b/data/DATASET_MANIFEST.json").read_text(encoding="utf-8"))
    assert all(msz.sha256_file(out / "section_b/data" / k) == h for k, h in man["sha256"].items())
    # no credential-like content in anything shipped
    for n in names:
        if n.endswith((".py", ".md", ".yaml", ".json", ".ipynb", ".txt")):
            assert not msz.scan_secrets(n, z.read(n)), n


def test_cli_refuses_on_secret(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(msz, "collect", lambda root: ({}, [], ["x.py: matches hf_"]))
    monkeypatch.setattr(msz, "ROOT", tmp_path)
    assert msz.main(["--out-dir", str(tmp_path / "d")]) == 2
    assert "REFUSING" in capsys.readouterr().err


# ------------------------------------------------------------------ minimal patch ZIP (Phase 01B fix delivery, GPU.F05)
import scripts.apply_source_patch as asp  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.autocrlf=false",
                                    *args], cwd=repo, text=True).strip()


def _commit_tree(repo: Path, files: dict[str, bytes], delete: tuple[str, ...] = ()) -> str:
    make_tree(repo, files)
    for rel in delete:
        (repo / rel).unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "c")
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture()
def patch_setup(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    tool = (ROOT / "scripts" / "apply_source_patch.py").read_bytes()
    base_commit = _commit_tree(repo, {"scripts/apply_source_patch.py": tool, "src/a.py": b"old\n", "src/gone.py": b"x\n",
                                      "data/t.jsonl": b'{"a":1}\n'})
    base_zip = msz.build(repo, tmp_path / "dist")["zip"]
    colab = tmp_path / "colab"
    zipfile.ZipFile(base_zip).extractall(colab)
    (colab / "section_b" / "artifacts").mkdir()                   # runtime output is never touched by a patch
    (colab / "section_b" / "artifacts" / "evidence.json").write_text("{}")
    target_commit = _commit_tree(repo, {"src/a.py": b"new\n", "src/added.py": b"added\n"}, delete=("src/gone.py",))
    patch = msz.build_patch(repo, tmp_path / "dist", Path(base_zip))
    return {"repo": repo, "root": colab / "section_b", "patch": Path(patch["patch_zip"]), "info": patch,
            "base": base_commit, "target": target_commit, "tmp": tmp_path}


def test_patch_contains_only_changes_and_applies_to_identical_tree(patch_setup):
    s = patch_setup
    assert s["info"]["changed"] == ["src/a.py", "src/added.py"] and s["info"]["deleted"] == ["src/gone.py"]
    names = set(zipfile.ZipFile(s["patch"]).namelist())
    assert names == {"PATCH_MANIFEST.json", "apply_source_patch.py", "section_b/src/a.py", "section_b/src/added.py"}
    r = asp.apply(s["patch"], s["root"], s["base"], s["target"], s["info"]["patch_zip_sha256"])
    assert r["ok"] and r["git_commit"] == s["target"]
    assert not (s["root"] / "src" / "gone.py").exists() and (s["root"] / "src" / "a.py").read_bytes() == b"new\n"
    assert (s["root"] / "artifacts" / "evidence.json").exists()
    v = msz.verify_dir(s["root"])
    full = msz.build(s["repo"], s["tmp"] / "dist2")                 # same tree as a fresh full ZIP of the target commit
    assert v["ok"] and v["git_commit"] == s["target"] and v["tree_sha256"] == full["tree_sha256"]
    man = json.loads((s["root"] / "SOURCE_MANIFEST.json").read_text())
    assert man["applied_patch"]["from_commit"] == s["base"]
    again = asp.apply(s["patch"], s["root"], s["base"], s["target"])  # idempotent
    assert again["ok"] and again["already_applied"]


@pytest.mark.parametrize("case", ["tampered_base", "wrong_expected", "bad_zip_sha", "corrupt_payload"])
def test_patch_refusals(patch_setup, case):
    s = patch_setup
    patch, exp_base = s["patch"], s["base"]
    zsha = None
    if case == "tampered_base":
        (s["root"] / "data" / "t.jsonl").write_bytes(b"edited\n")
    elif case == "wrong_expected":
        exp_base = "f" * 40
    elif case == "bad_zip_sha":
        zsha = "0" * 64
    elif case == "corrupt_payload":
        bad = s["tmp"] / "bad.zip"
        with zipfile.ZipFile(patch) as zi, zipfile.ZipFile(bad, "w") as zo:
            for n in zi.namelist():
                zo.writestr(n, b"evil\n" if n == "section_b/src/a.py" else zi.read(n))
        patch = bad
    before = (s["root"] / "src" / "a.py").read_bytes()
    with pytest.raises(ValueError):
        asp.apply(patch, s["root"], exp_base, s["target"], zsha)
    assert (s["root"] / "src" / "a.py").read_bytes() == before       # nothing written on refusal


def test_patch_rejects_unsafe_paths():
    for rel in ["../x.py", "/etc/passwd", "a/../../b", "artifacts/x.json", "SOURCE_MANIFEST.json", "C:/x"]:
        with pytest.raises(ValueError):
            asp._safe(rel)
