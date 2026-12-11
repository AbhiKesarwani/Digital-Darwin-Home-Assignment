"""Structure/contract tests for notebooks/master_gpu_execution.ipynb (no Colab, no GPU: these only prove the notebook is
well-formed, only orchestrates repository scripts, and uses flags the scripts actually accept)."""
import ast
import json
import re
from pathlib import Path

import pytest

import scripts.build_master_notebook as bm

ROOT = Path(bm.ROOT)
NB = ROOT / "notebooks" / "master_gpu_execution.ipynb"
nb = json.loads(NB.read_text(encoding="utf-8"))
CODE = [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
ALL_CODE = "\n".join(t for _, t in CODE)
LABELS = [re.match(r"# ===== ([A-ER]\d)\.", t).group(1) for _, t in CODE]


def test_notebook_is_generated_from_builder_and_valid():
    assert json.loads(json.dumps(bm.build())) == nb, "notebook was edited by hand: change scripts/build_master_notebook.py and regenerate"
    nbformat = pytest.importorskip("nbformat")
    nbformat.validate(nbformat.reads(NB.read_text(encoding="utf-8"), as_version=4))
    assert all(c["outputs"] == [] and c["execution_count"] is None for _, c in [(0, x) for x in nb["cells"] if x["cell_type"] == "code"])


def test_stage_cells_present_in_order():
    assert LABELS == ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "B1", "R1", "R2", "B2", "B3", "B4", "C1", "C2", "C3", "C4", "C5",
                      "C6", "D1", "D2", "D3", "E1", "E2", "E3"]


def test_every_code_cell_is_valid_python():
    for i, t in CODE:
        ast.parse(t, filename=f"cell{i}")           # no magics/shell escapes are used


def test_safe_defaults():
    ns: dict = {}
    exec(CODE[0][1], ns)
    assert (ns["SOURCE_MODE"], ns["PROFILE"], ns["BACKUP"], ns["ALLOW_NON_T4"], ns["ALLOW_NON_311"], ns["APPROVED_QWEN3_0_6B"],
            ns["ALLOW_DIRTY_SOURCE"], ns["GITHUB_COMMIT"], ns["ALLOW_TEMPORARY_STORAGE"]) == ("zip", "2x8", "drive", False, False, False, False, "", False)
    assert len(ns["PHASE01_EVIDENCE_SHA256"]) == 64 and len(ns["BASELINE_EVIDENCE_SHA256"]) == 64
    c4 = dict(CODE)[next(i for i, t in CODE if t.startswith("# ===== C4"))]
    assert "APPROVE_INFERENCE_SETTINGS = False" in c4 and "ACCEPT_TRUNCATION = False" in c4        # approval is never pre-granted
    assert "RESTORE_ZIP = None" in ALL_CODE


def test_notebook_only_orchestrates():
    # it never loads a model, trains, or evaluates in its own kernel (which would also hold GPU memory)
    for forbidden in ("get_peft_model", "AdamW", "torch.amp.GradScaler(", "model.generate", "AutoModel", "apply_chat_template", "loss.backward"):
        assert forbidden not in ALL_CODE, forbidden
    assert not re.search(r"^\s*(import torch|from torch|from transformers|import transformers|from peft)", ALL_CODE, re.M)
    # every project script is run through the 3.11 venv interpreter (PY / CS) -- only the stdlib-only source check in A3 uses system python
    for i, t in CODE:
        for line in t.splitlines():
            if "scripts/" in line and "sys.executable" in line:
                assert t.startswith("# ===== A3") and "colab_support.py" in line, (i, line)
    for needed in ("scripts/train.py", "scripts/evaluate.py", "scripts/gpu_smoke_test.py", "scripts/colab_support.py"):
        assert needed in ALL_CODE, needed
    assert "VENV / 'bin' / 'python'" in ALL_CODE and "'-m', 'venv'" in ALL_CODE and "uv" in ALL_CODE


def test_referenced_scripts_exist_and_accept_the_flags_used():
    sources = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "scripts").glob("*.py")}
    for ref in set(re.findall(r"scripts/([A-Za-z0-9_]+\.py)", ALL_CODE)):
        assert ref in sources, ref
    external = {"--python", "--index-url", "--version", "--no-checkout", "--detach", "--query-gpu", "--format"}   # pip/uv/git/nvidia-smi flags
    used = set(re.findall(r"'(--[a-z0-9][a-z0-9-]+)'", ALL_CODE)) - external
    own_sources = "\n".join(sources[n] for n in ("train.py", "evaluate.py", "gpu_smoke_test.py", "colab_support.py"))
    for flag in used:
        assert f'"{flag}"' in own_sources, f"{flag} is not accepted by any repository script"
    # subcommand names used by the notebook exist in colab_support
    for sub in set(re.findall(r"CS \+ \['([a-z-]+)'", ALL_CODE)) | {"verify-source", "verify-github", "freeze-env"}:
        assert f'"{sub}"' in sources["colab_support.py"], sub


def test_gates_stop_the_notebook_and_cover_every_stage():
    gates = {t[:20]: t.count("gate(") for _, t in CODE}
    assert all("gate(" in t for _, t in CODE if t.split("\n")[0][10:12] in ("A1", "A2", "A3", "A4", "A6", "A7", "B1", "R1", "B3", "B4", "C1",
                                                                            "C2", "C4", "C5", "C6", "D1", "D3", "E1", "E2")), gates
    assert "raise SystemExit('Stopped: ' + name)" in ALL_CODE                                  # a failed gate halts "Run all"
    b3 = next(t for _, t in CODE if t.startswith("# ===== B3"))
    assert "SMOKE_RC == 0" in b3 and "check-smoke" in b3
    d1 = next(t for _, t in CODE if t.startswith("# ===== D1"))
    assert "--gpu-evidence" in d1 and "--resume" in d1 and "--verify-checkpoints" in d1           # resume path verifies before resuming
    assert "--backup" in d1 and "--restore-backup" in d1 and "--allow-temporary-storage" in d1
    d3 = next(t for _, t in CODE if t.startswith("# ===== D3"))
    assert "S.get('complete') is True" in d3 and "TRAIN_RC == 0" in d3
    d2 = next(t for _, t in CODE if t.startswith("# ===== D2"))
    assert "--finalize-only" in d2 and "TRAIN_RC == 11" in d2
    c5 = next(t for _, t in CODE if t.startswith("# ===== C5"))
    assert "--confirm-test" in c5 and "--approval" in c5 and "inference_approval.json" in c5
    c6 = next(t for _, t in CODE if t.startswith("# ===== C6"))
    assert "gpu-idle" in c6 and "--check-config" in c6 and "pg['passed']" in c6


def test_test_split_is_only_touched_after_approval_cell():
    first_test_use = next(i for i, t in CODE if "'--split', 'test'" in t)
    approval = next(i for i, t in CODE if t.startswith("# ===== C4"))
    assert approval < first_test_use
    runs = [ln for _, t in CODE for ln in t.splitlines() if "evaluate.py" in ln and "'--split', 'test'" in ln]
    assert len(runs) == 1 and "--confirm-test" in runs[0] and "--approval" in runs[0]            # exactly one test GENERATION command


def test_nothing_secret_is_embedded_or_printed():
    assert not re.search(r"hf_[A-Za-z0-9]{20,}|sk-ant-|ghp_|BEGIN .*PRIVATE KEY", json.dumps(nb))
    for line in ALL_CODE.splitlines():
        assert not re.search(r"print\(.*(os\.environ|userdata)", line), line                   # the token value is never printed
    assert "userdata.get('HF_TOKEN')" in ALL_CODE


def test_github_mode_never_retries_credentials():
    a3 = next(t for _, t in CODE if t.startswith("# ===== A3"))
    assert a3.count("git', 'clone'") == 1 and "while" not in a3 and "retry" not in a3.lower().replace("no credential retries", "")
    assert "len(GITHUB_COMMIT) == 40" in a3


def test_all_three_python311_options_and_drive_alternatives_documented():
    a4 = next(t for _, t in CODE if t.startswith("# ===== A4"))
    assert "Option A" in a4 and "Option B" in a4 and "Option C" in a4 and "apt-get" in a4
    a2 = next(t for _, t in CODE if t.startswith("# ===== A2"))
    assert "'force_remount': True" in a2 and "credential propagation" in a2 and "BACKUP = 'hf'" in a2
    assert "ALLOW_TEMPORARY_STORAGE" in a2 and "os.path.ismount('/content/drive')" in a2   # no silent fallback


def test_export_cell_downloads_three_archives_and_external_copy_is_verified():
    e1 = next(t for _, t in CODE if t.startswith("# ===== E1"))
    assert "files.download" in e1 and "--kind', 'all'" in e1
    e2 = next(t for _, t in CODE if t.startswith("# ===== E2"))
    assert "--restore-backup" in e2 and "--verify-checkpoints" in e2
    assert "TEMPORARY" in "\n".join("".join(c["source"]) for c in nb["cells"])


def test_children_are_unbuffered_and_headless():
    a1 = next(t for _, t in CODE if t.startswith("# ===== A1"))
    assert "'PYTHONUNBUFFERED': '1'" in a1 and "'MPLBACKEND': 'Agg'" in a1 and "flush=True" in a1


def test_recovery_reuses_evidence_only_through_gates():
    r1 = next(t for _, t in CODE if t.startswith("# ===== R1"))
    assert "restore-evidence" in r1 and "--expect-sha256" in r1
    r2 = next(t for _, t in CODE if t.startswith("# ===== R2"))
    assert "check-compat" in r2 and "'overall') == 'pass'" in r2
    b3 = next(t for _, t in CODE if t.startswith("# ===== B3"))
    assert "if REUSE_SMOKE" not in b3                    # gate B runs on reused evidence too
    for lab in ("C1", "C2", "C4", "C5"):
        assert "if REUSE_BASELINE:" in next(t for _, t in CODE if t.startswith(f"# ===== {lab}"))
