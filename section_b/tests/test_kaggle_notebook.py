"""Kaggle notebook: derived from the Colab master notebook with only platform cells changed; new fine-tuned evaluation cells.
Nothing here runs on Kaggle or a GPU -- structure/contract tests plus in-process execution of the platform-specific cells
(source import, evidence restore) against real repository artifacts, and the new evaluation helper commands."""
import ast
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import scripts.build_kaggle_notebook as kb
import scripts.build_master_notebook as bm
import scripts.colab_support as cs
import scripts.make_source_zip as msz

ROOT = Path(kb.ROOT)
NB = ROOT / "notebooks" / "kaggle_gpu_execution.ipynb"
nb = json.loads(NB.read_text(encoding="utf-8"))
CODE = [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
ALL = "\n".join("".join(c["source"]) for c in nb["cells"])
ALL_CODE = "\n".join(t for _, t in CODE)
CELL = {re.match(r"# ===== (\w+)\.", t).group(1): t for _, t in CODE}
MASTER = {re.match(r"# ===== (\w+)\.", t).group(1): t for k, t in bm.CELLS if k == "code"}


def test_generated_from_builder_and_valid():
    assert json.loads(json.dumps(kb.build())) == nb, "edit scripts/build_kaggle_notebook.py and regenerate"
    nbformat = pytest.importorskip("nbformat")
    nbformat.validate(nbformat.reads(NB.read_text(encoding="utf-8"), as_version=4))
    assert nb["metadata"]["kaggle"]["accelerator"] == "nvidiaTeslaT4" and nb["metadata"]["kaggle"]["isInternetEnabled"] is True
    for _, t in CODE:
        ast.parse(t)


def test_stage_order_and_fine_tuned_evaluation_before_export():
    labels = list(CELL)
    assert labels == ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "B1", "R1", "R2", "B2", "B3", "B4", "C1", "C2", "C3", "C4", "C5",
                      "C6", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "E1", "E2", "E3"]


def test_only_platform_cells_differ_from_the_colab_master():
    changed = {k for k in MASTER if MASTER[k].strip() != CELL[k].strip()}
    assert changed == {"A0", "A1", "A2", "A3", "A4", "A5", "R1", "B2", "B3", "C6", "D1", "E1", "E2", "E3"}, changed   # B3: one comment word
    for shared in ("A6", "A7", "B1", "R2", "B4", "C1", "C2", "C3", "C4", "C5", "D2", "D3"):
        assert MASTER[shared].strip() == CELL[shared].strip(), shared      # gates / training / baseline logic is shared verbatim


def test_no_colab_or_drive_specifics_remain():
    assert not re.search(r"google\.colab|files\.upload|files\.download|drive\.mount|userdata|/content\b", ALL)
    assert "kaggle_secrets" in ALL and "/kaggle/working" in ALL and "/kaggle/input" in ALL


def test_exactly_one_t4_and_internet_gate():
    a1 = CELL["A1"]
    assert "CUDA_VISIBLE_DEVICES'] = '0'" in a1 and "T4' in smi.stdout" in a1 and "urlopen('https://huggingface.co'" in a1
    assert a1.index("CUDA_VISIBLE_DEVICES") < a1.index("subprocess.run(['nvidia-smi'")


def test_safe_defaults_and_no_secret_printing():
    ns: dict = {}
    exec(CELL["A0"], ns)
    assert (ns["PROFILE"], ns["ALLOW_NON_T4"], ns["ALLOW_NON_311"], ns["APPROVED_QWEN3_0_6B"], ns["ALLOW_TEMPORARY_STORAGE"],
            ns["ALLOW_DIRTY_SOURCE"], ns["HF_BACKUP_REPO"], ns["RESTORE_EVIDENCE"], ns["EVALUATE_FINETUNED"]) == ("2x8", False, False, False, False, False, "", True, True)
    assert len(ns["PHASE01_EVIDENCE_SHA256"]) == 64 and len(ns["BASELINE_EVIDENCE_SHA256"]) == 64
    assert "APPROVE_INFERENCE_SETTINGS = False" in CELL["C4"] and "ACCEPT_TRUNCATION = False" in CELL["C4"]
    assert not re.search(r"hf_[A-Za-z0-9]{20,}|sk-ant-|ghp_|BEGIN .*PRIVATE KEY", json.dumps(nb))
    for line in ALL_CODE.splitlines():
        assert not re.search(r"print\(.*(os\.environ|get_secret|UserSecretsClient)", line), line
    gate_line = "gate(BACKUP_SPEC is not None or ALLOW_TEMPORARY_STORAGE"
    assert gate_line in CELL["A2"] and "hf:" in CELL["A2"]


def test_production_gates_preserved_and_test_split_use():
    assert "--backup" in CELL["D1"] and "--allow-temporary-storage" in CELL["D1"] and "--gpu-evidence" in CELL["D1"]
    assert "S.get('complete') is True" in CELL["D3"] and "pg['passed']" in CELL["C6"]
    lines = [ln for _, t in CODE for ln in t.splitlines() if "evaluate.py" in ln and "'--split', 'test'" in ln]
    assert len(lines) == 2 and all("--confirm-test" in ln and "--approval" in ln and "inference_approval.json" in ln for ln in lines)
    first_test = next(i for i, t in CODE if "'--split', 'test'" in t and "evaluate.py" in t)
    assert next(i for i, t in CODE if t.startswith("# ===== C4")) < first_test < next(i for i, t in CODE if t.startswith("# ===== D6")) + 1
    d6 = CELL["D6"]
    assert "FT_CFG" in d6 and "BASE_DIR / 'inference_approval.json'" in d6        # same frozen approval as the baseline
    assert CELL["D4"].index("make-finetuned-config") < CELL["D4"].index("gate(")
    assert list(CELL).index("D6") > list(CELL).index("D5") > list(CELL).index("D4") > list(CELL).index("D3")


def test_flags_and_subcommands_exist():
    sources = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "scripts").glob("*.py")}
    external = {"--python", "--index-url", "--version", "--no-checkout", "--detach", "--query-gpu", "--format"}
    own = "\n".join(sources[n] for n in ("train.py", "evaluate.py", "gpu_smoke_test.py", "colab_support.py"))
    for flag in set(re.findall(r"'(--[a-z0-9][a-z0-9-]+)'", ALL_CODE)) - external:
        assert f'"{flag}"' in own, flag
    for sub in set(re.findall(r"CS \+ \['([a-z-]+)'", ALL_CODE)) | {"verify-source"}:
        assert f'"{sub}"' in sources["colab_support.py"], sub


def test_only_scripts_run_in_the_notebook_kernel_and_venv_is_outside_working_dir():
    for forbidden in ("get_peft_model", "AdamW", "model.generate", "AutoModel", "loss.backward"):
        assert forbidden not in ALL_CODE
    assert "VENV = pathlib.Path('/tmp/venv311')" in CELL["A4"] and "RUN_ROOT = pathlib.Path('/tmp/train_runs')" in CELL["D1"]


# ------------------------------------------------------------------------------------------------ execute platform cells
def _ns(tmp_path, input_root, extra=None):
    def sh(cmd, check=True, cwd=None, env=None):
        r = subprocess.run([str(c) for c in cmd], cwd=cwd or os.getcwd(), capture_output=True, text=True)
        return r.returncode

    def gate(ok, name, hint=""):
        if not ok:
            raise SystemExit("GATE FAILED: " + name)
    import datetime, hashlib, json as _json, pathlib, shutil, time, zipfile as _zf  # noqa: E401
    ns = {"sh": sh, "gate": gate, "os": os, "sys": sys, "json": _json, "pathlib": pathlib, "shutil": shutil, "zipfile": _zf,
          "INPUT_ROOT": str(input_root), "SOURCE_ZIP": None, "EXPECTED_ZIP_SHA256": "", "EXPECTED_COMMIT": "", "ALLOW_DIRTY_SOURCE": True,
          "hashlib": hashlib, "time": time, "datetime": datetime}
    ns.update(extra or {})
    return ns


@pytest.fixture(scope="module")
def source_zip(tmp_path_factory):
    d = tmp_path_factory.mktemp("srcbuild")
    return msz.build(ROOT, d)


@pytest.mark.parametrize("form", ["zip", "extracted"])
def test_a3_imports_and_verifies_source_in_both_kaggle_forms(tmp_path, source_zip, form, monkeypatch):
    inp, work = tmp_path / "input" / "ds", tmp_path / "working"
    inp.mkdir(parents=True)
    work.mkdir()
    if form == "zip":
        (inp / Path(source_zip["zip"]).name).write_bytes(Path(source_zip["zip"]).read_bytes())
    else:
        zipfile.ZipFile(source_zip["zip"]).extractall(inp)               # what Kaggle does with an uploaded ZIP
    code = CELL["A3"].replace("/kaggle/working", str(work).replace("\\", "/"))
    cwd = os.getcwd()
    ns = _ns(tmp_path, tmp_path / "input", {"EXPECTED_ZIP_SHA256": source_zip["zip_sha256"] if form == "zip" else "",
                                            "EXPECTED_COMMIT": source_zip["git_commit"] or ""})
    try:
        monkeypatch.setattr(sys, "executable", sys.executable)
        # the cell runs scripts/colab_support.py relative to the extracted repo, exactly as on Kaggle
        exec(code, ns)
    finally:
        os.chdir(cwd)
    assert (work / "section_b" / "SOURCE_MANIFEST.json").exists() and (work / "section_b" / "data" / "DATASET_MANIFEST.json").exists()


def test_a3_refuses_wrong_expected_hash_and_wrong_commit(tmp_path, source_zip):
    inp, work = tmp_path / "input", tmp_path / "working"
    inp.mkdir()
    work.mkdir()
    (inp / Path(source_zip["zip"]).name).write_bytes(Path(source_zip["zip"]).read_bytes())
    code = CELL["A3"].replace("/kaggle/working", str(work).replace("\\", "/"))
    cwd = os.getcwd()
    try:
        with pytest.raises(SystemExit, match="source identity"):
            exec(code, _ns(tmp_path, inp, {"EXPECTED_ZIP_SHA256": "0" * 64}))
        os.chdir(cwd)                                   # A3 chdirs into the repo it deletes on the next run (Windows lock)
        with pytest.raises(SystemExit, match="source identity"):
            exec(code, _ns(tmp_path, inp, {"EXPECTED_COMMIT": "f" * 40}))
    finally:
        os.chdir(cwd)


P01 = ROOT / "artifacts" / "phase01" / "verified_20261210T203816Z_2x8"
BASE = ROOT / "artifacts" / "baseline" / "evidence_20261210"


@pytest.mark.skipif(not P01.exists() or not BASE.exists(), reason="archived evidence not in this checkout")
@pytest.mark.parametrize("form", ["zip", "extracted"])
def test_r1_restores_real_evidence_from_kaggle_inputs(tmp_path, form):
    from tests.test_recovery import _zip_baseline, _zip_phase01
    inp = tmp_path / "input" / "evidence"
    inp.mkdir(parents=True)
    pz, bz = _zip_phase01(tmp_path / "phase01_verified_evidence.zip"), _zip_baseline(tmp_path / "phase04_baseline_evidence.zip")
    if form == "zip":
        (inp / pz.name).write_bytes(pz.read_bytes())
        (inp / bz.name).write_bytes(bz.read_bytes())
    else:
        zipfile.ZipFile(pz).extractall(inp / "p01")
        zipfile.ZipFile(bz).extractall(inp / "p04")
    work, persist = tmp_path / "working", tmp_path / "persist"
    work.mkdir()
    code = CELL["R1"].replace("/kaggle/working", str(work).replace("\\", "/"))
    ns = _ns(tmp_path, tmp_path / "input", {
        "WORK": work, "PERSIST": persist, "RESTORE_EVIDENCE": True, "PHASE01_EVIDENCE_ZIP": None, "BASELINE_EVIDENCE_ZIP": None,
        "PHASE01_EVIDENCE_SHA256": cs.sha256_file(pz), "BASELINE_EVIDENCE_SHA256": cs.sha256_file(bz),
        "CS": [sys.executable, str(ROOT / "scripts" / "colab_support.py")]})
    exec(code, ns)
    assert (persist / "phase01" / "environment_lock.json").exists() and (persist / "baseline" / "test" / "metrics.json").exists()
    assert (persist / "phase01" / "runs" / "20261210T203816Z_qwen3-1.7b_2x8" / "smoke_test.json").exists()


# ------------------------------------------------------------------------------------------------ new helper commands
def _cs(capsys, args):
    capsys.readouterr()
    rc = cs.main(args)
    return rc, json.loads(capsys.readouterr().out)


def _adapter(tmp_path, revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", base="Qwen/Qwen3-1.7B"):
    from src.training import write_manifest
    d = tmp_path / "best_adapter"
    d.mkdir()
    (d / "adapter_model.safetensors").write_bytes(b"w" * 64)
    (d / "adapter_config.json").write_text(json.dumps({"revision": revision, "base_model_name_or_path": base}), encoding="utf-8")
    write_manifest(d)
    return d


def _baseline_cfg(tmp_path):
    import yaml
    p = tmp_path / "baseline.yaml"
    c = yaml.safe_load((ROOT / "configs" / "baseline.yaml").read_text(encoding="utf-8"))
    c["run_name"] = "baseline-qwen3-1.7b"
    p.write_text(yaml.safe_dump(c), encoding="utf-8")
    return p, c


def test_make_finetuned_config_keeps_protocol_and_refuses_bad_adapters(tmp_path, capsys):
    import yaml
    cfgp, base = _baseline_cfg(tmp_path)
    ad = _adapter(tmp_path)
    out = tmp_path / "ft.yaml"
    rc, r = _cs(capsys, ["make-finetuned-config", "--baseline-config", str(cfgp), "--adapter-dir", str(ad), "--output-dir", str(tmp_path / "o"), "--out-config", str(out)])
    assert rc == 0
    ft = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert ft["model"]["adapter_dir"] == str(ad) and ft["run_name"] == "finetuned-qwen3-1.7b" and ft["output_dir"] == str(tmp_path / "o")
    for k in ("generation", "data"):
        assert ft[k] == base[k]
    assert {k: v for k, v in ft["model"].items() if k != "adapter_dir"} == {k: v for k, v in base["model"].items() if k != "adapter_dir"}
    # unpinned / wrong-revision adapter, corrupted adapter, missing adapter
    bad_rev = _adapter(tmp_path / "x", revision=None) if (tmp_path / "x").mkdir() is None else None
    assert _cs(capsys, ["make-finetuned-config", "--baseline-config", str(cfgp), "--adapter-dir", str(bad_rev), "--output-dir", "o", "--out-config", str(tmp_path / "n.yaml")])[0] == 1
    (ad / "adapter_model.safetensors").write_bytes(b"corrupt")
    assert _cs(capsys, ["make-finetuned-config", "--baseline-config", str(cfgp), "--adapter-dir", str(ad), "--output-dir", "o", "--out-config", str(tmp_path / "n.yaml")])[0] == 1
    assert _cs(capsys, ["make-finetuned-config", "--baseline-config", str(cfgp), "--adapter-dir", str(tmp_path / "none"), "--output-dir", "o", "--out-config", str(tmp_path / "n.yaml")])[0] == 1
    assert not (tmp_path / "n.yaml").exists()


@pytest.mark.skipif(not BASE.exists(), reason="archived evidence not in this checkout")
def test_compare_eval_reports_deltas_and_flags_protocol_or_completeness_problems(tmp_path, capsys):
    import shutil
    ft = tmp_path / "ft"
    shutil.copytree(BASE, ft)
    for split in ("validation", "test"):                       # a "fine-tuned" copy with a perturbed headline metric
        p = ft / split / "metrics.json"
        m = json.loads(p.read_text(encoding="utf-8"))
        m["headline"]["exact_match"] = round(m["headline"]["exact_match"] + 0.25, 6)
        p.write_text(json.dumps(m), encoding="utf-8")
    rc, r = _cs(capsys, ["compare-eval", "--baseline-dir", str(BASE), "--finetuned-dir", str(ft), "--out", str(tmp_path / "cmp.json")])
    assert rc == 0 and r["splits"]["test"]["delta"]["exact_match"] == 0.25 and r["splits"]["test"]["same_protocol"] is True
    assert r["splits"]["test"]["base"]["field_f1_micro"] == 0.8208616780045351
    assert json.loads((tmp_path / "cmp.json").read_text(encoding="utf-8"))["ok"] is True
    fp = ft / "test" / "run_fingerprint.json"
    f = json.loads(fp.read_text(encoding="utf-8"))
    f["generation"]["max_new_tokens"] = 64
    fp.write_text(json.dumps(f), encoding="utf-8")
    rc, r = _cs(capsys, ["compare-eval", "--baseline-dir", str(BASE), "--finetuned-dir", str(ft), "--out", str(tmp_path / "cmp2.json")])
    assert rc == 1 and any("different" in p for p in r["problems"])
    shutil.rmtree(ft / "validation")
    rc, r = _cs(capsys, ["compare-eval", "--baseline-dir", str(BASE), "--finetuned-dir", str(ft), "--splits", "validation", "--out", str(tmp_path / "cmp3.json")])
    assert rc == 1 and r["problems"]
