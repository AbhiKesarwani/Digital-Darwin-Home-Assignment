"""Generate notebooks/kaggle_gpu_execution.ipynb from the Colab master notebook (build_master_notebook.py).

Only platform-specific cells change (uploads -> Kaggle datasets, paths, secrets, GPU selection, exports); every other cell is
byte-identical to the master notebook, so training / recovery / backup / baseline logic and all production gates are shared.
Every substitution is asserted, so a change to the master notebook that breaks one fails loudly here.
New cells D4-D7 evaluate the fine-tuned model (validation, then the frozen test split once) and compare it with the base model.

    python scripts/build_kaggle_notebook.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "kaggle_gpu_execution.ipynb"

_spec = importlib.util.spec_from_file_location("dd_master_nb", ROOT / "scripts" / "build_master_notebook.py")
_master = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_master)
MASTER_CELLS: list[tuple[str, str]] = list(_master.CELLS)


def label(text: str) -> str | None:
    first = text.split("\n", 1)[0]
    return first[len("# ===== "):].split(".")[0] if first.startswith("# ===== ") else None


def sub(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, f"substitution target not found exactly once: {old[:70]!r}"
    return text.replace(old, new)


# ---------------------------------------------------------------------------------------------------- replaced cells
A0 = """
# ===== A0. SETTINGS (the only cell you normally edit) =================================================================
# Kaggle: Add Data > upload (1) the source ZIP and (2) the two evidence archives as datasets (or one dataset with all three).
# Kaggle may EXTRACT uploaded .zip files; both forms are handled below. Search root for all uploads: /kaggle/input.
INPUT_ROOT = '/kaggle/input'
SOURCE_ZIP = None              # exact path of dd_sectionb_source_*.zip, or None -> auto-detect under INPUT_ROOT
EXPECTED_ZIP_SHA256 = ''       # zip_sha256 printed by make_source_zip.py (checked when the upload is still a .zip)
EXPECTED_COMMIT = ''           # FULL 40-hex git commit printed by make_source_zip.py (checked in both forms; recommended)
ALLOW_DIRTY_SOURCE = False     # True only if you knowingly built the ZIP from a dirty working tree

PROFILE = '2x8'                # '2x8' (micro-batch 2 x accum 8) | '1x16' | '1x16_gc' (1x16 + gradient checkpointing) | '0.6b'
APPROVED_QWEN3_0_6B = False    # the 0.6b profile is refused unless the USER explicitly set this to True

HF_BACKUP_REPO = ''            # '<your-hf-user>/<existing PRIVATE model repo>' -- the verified external backup (required)
HF_SECRET_NAME = 'HF_TOKEN'    # Kaggle secret (Add-ons > Secrets) holding a Hugging Face WRITE token; attach it to this notebook
ALLOW_TEMPORARY_STORAGE = False  # True ONLY as an explicit decision: no external copy, losing the session loses the run

RESTORE_EVIDENCE = True        # False = fresh smoke test + fresh baseline (only if the compatibility check refuses reuse)
PHASE01_EVIDENCE_ZIP = None    # None -> auto-detect phase01_verified_evidence*.zip (or its extracted folder) under INPUT_ROOT
PHASE01_EVIDENCE_SHA256 = '894eb0a23d0f0d182df72ba6743f8dc821c09a8cd005bc12f6a2e4cedc37ad7b'
BASELINE_EVIDENCE_ZIP = None   # None -> auto-detect phase04_baseline_evidence*.zip (or its extracted folder)
BASELINE_EVIDENCE_SHA256 = 'de5b7e02bab3316351719a668e6081044d9a7ea6fd9e5364e113e44caf0dc5ea'

EVALUATE_FINETUNED = True      # D4-D7: evaluate the best adapter on validation, then ONCE on the frozen test split
PY311_METHOD = 'auto'          # 'auto' | 'uv' | 'deadsnakes'  (how to obtain Python 3.11)
TORCH_INDEX_URL = ''           # e.g. a CUDA 12.x wheel index if A6 reports a too-old NVIDIA driver; '' = default PyPI wheel
ALLOW_NON_T4 = False           # diagnostic only: results are then labelled NON-COMPLIANT
ALLOW_NON_311 = False          # diagnostic only (Option C): skip the Python 3.11 requirement -> NON-COMPLIANT evidence
"""

A2 = """
# ===== A2. External storage: PRIVATE Hugging Face repo (token from the Kaggle secret). NO silent fallback ============
PERSIST, BACKUP_SPEC, STORAGE_NOTE = pathlib.Path('/kaggle/working/dd_persist'), None, ''
HF_HELP = \"\"\"Hugging Face backup is not usable. Check: (1) Add-ons > Secrets: a secret named HF_TOKEN (WRITE scope) exists and is
ATTACHED to this notebook; (2) HF_BACKUP_REPO = '<user>/<repo>' names an EXISTING PRIVATE model repo; (3) Notebook settings >
Internet is ON. Only as an explicit decision: ALLOW_TEMPORARY_STORAGE = True (a lost session loses everything again).\"\"\"
if HF_BACKUP_REPO:
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ['HF_TOKEN'] = UserSecretsClient().get_secret(HF_SECRET_NAME)      # the value is never printed
    except Exception as e:
        print('Kaggle secret not available:', type(e).__name__)
    if os.environ.get('HF_TOKEN') and HF_BACKUP_REPO.count('/') == 1:
        BACKUP_SPEC = 'hf:' + HF_BACKUP_REPO
        STORAGE_NOTE = 'private HF repo ' + HF_BACKUP_REPO + ' (training state); evidence in /kaggle/working (export in E1)'
    else:
        print(HF_HELP)
gate(BACKUP_SPEC is not None or ALLOW_TEMPORARY_STORAGE, 'external storage selected for production training',
     'see the options above; nothing is trained without it unless ALLOW_TEMPORARY_STORAGE = True')
PERSIST.mkdir(parents=True, exist_ok=True)
print('PERSIST =', PERSIST, '|', STORAGE_NOTE or 'TEMPORARY local disk (explicitly allowed)', '| backup:', BACKUP_SPEC)
"""

A3 = """
# ===== A3. Import the source from a Kaggle dataset (ZIP or already-extracted) and verify its identity ================
WORK = pathlib.Path('/kaggle/working')
REPO = WORK / 'section_b'
zp = None
zips = [pathlib.Path(SOURCE_ZIP)] if SOURCE_ZIP else sorted(pathlib.Path(INPUT_ROOT).rglob('dd_sectionb_source_*.zip'))
if REPO.exists():
    shutil.rmtree(REPO)                           # a fresh, unmodified snapshot every time
if zips:
    zp = zips[-1]
    print('source ZIP:', zp, '(' + str(len(zips)) + ' candidate(s))')
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():                    # refuse path traversal
            assert not n.startswith('/') and '..' not in n.split('/'), n
        z.extractall(WORK)
else:                                             # Kaggle extracted the uploaded ZIP into the dataset folder
    found = sorted(pathlib.Path(INPUT_ROOT).rglob('SOURCE_MANIFEST.json'))
    gate(bool(found), 'source snapshot found under ' + INPUT_ROOT, 'Add Data: upload dd_sectionb_source_<commit>.zip as a dataset and attach it')
    print('source (extracted by Kaggle):', found[-1].parent)
    shutil.copytree(found[-1].parent, REPO)
gate(REPO.exists(), 'source directory ready')
os.chdir(REPO)
print('REPO =', REPO)
args = ['verify-source', '--root', str(REPO)]
if zp is not None:
    args += ['--zip', str(zp)] + (['--expect-zip-sha256', EXPECTED_ZIP_SHA256] if EXPECTED_ZIP_SHA256 else [])
if EXPECTED_COMMIT:
    args += ['--expect-commit', EXPECTED_COMMIT]
args += ['--allow-dirty'] if ALLOW_DIRTY_SOURCE else []
rc = sh([sys.executable, 'scripts/colab_support.py'] + args, check=False)     # stdlib-only subcommands: system python is fine here
gate(rc == 0, 'source identity + frozen dataset hashes verified',
     'wrong/modified upload or a changed data file: rebuild the ZIP locally (scripts/make_source_zip.py) and re-upload')
if not (EXPECTED_ZIP_SHA256 if zp is not None else EXPECTED_COMMIT):
    print('NOTE: no expected ZIP hash / commit given - the source is consistent with its own manifest but was not compared with what you built.')
"""

R1 = """
# ===== R1. Restore the earlier T4 evidence (phase01 smoke + env lock, phase04 baseline). Never overwrites evidence ====
def _find_archive(path, pattern, marker, kind):
    \"\"\"(zip path, expected sha or None). Kaggle may have extracted the upload: then re-zip the folder that holds `marker`.\"\"\"
    if path:
        return pathlib.Path(path), True
    root = pathlib.Path(INPUT_ROOT)
    zips = sorted(root.rglob(pattern))
    if zips:
        return zips[-1], True
    hits = sorted(root.rglob(marker))
    gate(bool(hits), f'{kind} evidence found under {INPUT_ROOT}', f'Add Data: upload {pattern} as a dataset and attach it')
    folder, out = hits[-1].parent, WORK / f'_evidence_{kind}.zip'
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.rglob('*')):
            if f.is_file():
                z.write(f, f.relative_to(folder).as_posix())
    print(f'{kind}: upload was extracted by Kaggle; re-zipped {folder} (original ZIP hash cannot be checked; contents are still verified)')
    return out, False

if RESTORE_EVIDENCE:
    for kind, zp_, sha, dest, pat, marker in (
            ('phase01', PHASE01_EVIDENCE_ZIP, PHASE01_EVIDENCE_SHA256, PERSIST / 'phase01', 'phase01_verified_evidence*.zip', 'environment_lock.json'),
            ('baseline', BASELINE_EVIDENCE_ZIP, BASELINE_EVIDENCE_SHA256, PERSIST / 'baseline', 'phase04_baseline_evidence*.zip', 'inference_approval.json')):
        z, is_orig = _find_archive(zp_, pat, marker, kind)
        rc = sh(CS + ['restore-evidence', '--zip', str(z), '--kind', kind, '--dest', str(dest)] + (['--expect-sha256', sha] if is_orig else []), check=False)
        gate(rc == 0, f'{kind} evidence restored and verified (identical re-restore is fine; different evidence is refused)')
else:
    print('RESTORE_EVIDENCE = False: smoke test and baseline will be produced fresh in this session.')
"""

D4 = """
# ===== D4. Fine-tuned model config: the approved baseline config + the verified best adapter (same generation settings) ====
FT_OUT = PERSIST / 'finetuned'
FT_CFG = str(SEL_DIR / 'finetuned.yaml')
if EVALUATE_FINETUNED:
    rc = sh(CS + ['make-finetuned-config', '--baseline-config', BASE_CFG, '--adapter-dir', str(RUN_DIR / 'best_adapter'),
                  '--output-dir', str(FT_OUT), '--out-config', FT_CFG], check=False)
    gate(rc == 0, 'best adapter intact, trained on the pinned revision; evaluation config written (prompt, dtype, generation settings unchanged)')
else:
    print('EVALUATE_FINETUNED = False: skipped')
"""

D5 = """
# ===== D5. Fine-tuned model on VALIDATION (240 records; resumable) ===================================================
if EVALUATE_FINETUNED:
    rc = sh([PY, 'scripts/evaluate.py', '--config', FT_CFG, '--split', 'validation'], check=False)
    gate(rc == 0, 'fine-tuned validation evaluation finished (240 records)')
    sh(CS + ['report-baseline', '--dir', str(FT_OUT), '--split', 'validation'])
"""

D6 = """
# ===== D6. Fine-tuned model on the frozen TEST split -- runs once, under the SAME approval as the baseline ==============
if EVALUATE_FINETUNED:
    rc = sh([PY, 'scripts/evaluate.py', '--config', FT_CFG, '--split', 'test', '--confirm-test', '--approval', str(BASE_DIR / 'inference_approval.json')], check=False)
    gate(rc == 0, 'fine-tuned test evaluation finished (240 records)', 'exit 2/4 = approval missing or settings differ; never change settings after seeing test results')
    sh(CS + ['report-baseline', '--dir', str(FT_OUT), '--split', 'test'])
"""

D7 = """
# ===== D7. Base vs fine-tuned (strict headline metrics, same protocol; nothing is selected or tuned on test) ===========
if EVALUATE_FINETUNED:
    rc = sh(CS + ['compare-eval', '--baseline-dir', str(BASE_DIR), '--finetuned-dir', str(FT_OUT), '--out', str(FT_OUT / 'comparison.json')], check=False)
    gate(rc == 0, 'comparison written (finetuned/comparison.json)', 'runs differ in protocol or are incomplete: see the problems printed above')
"""

E1 = """
# ===== E1. Export NOW: three archives + all evidence land in /kaggle/working (Output tab) ===========================
EXPORT_DIR = pathlib.Path('/kaggle/working/exports')
cmd = CS + ['export', '--persist-root', str(PERSIST), '--out-dir', str(EXPORT_DIR), '--training-run', str(RUN_DIR), '--kind', 'all',
            '--selected-config-dir', str(SEL_DIR), '--source-manifest', str(REPO / 'SOURCE_MANIFEST.json')]
rc = sh(cmd, check=False)
gate(rc == 0, 'archives built (evidence incl. fine-tuned eval, best adapter, resume checkpoints)')
for z in sorted(EXPORT_DIR.glob('dd_*.zip'), key=os.path.getmtime)[-3:]:
    print(z.name, round(z.stat().st_size / 2**20, 1), 'MiB')
print('Download from the notebook Output tab (right sidebar > Output) after the session, or use Save Version to keep /kaggle/working.')
"""

TITLE = """
# Digital Darwin — Section B: GPU execution notebook (Kaggle, one T4)
Kaggle edition of `master_gpu_execution.ipynb`: **setup → restore + reuse verified evidence → LoRA fine-tuning with verified Hugging Face backups → finalization → fine-tuned evaluation (validation, then the frozen test split once) → export**, all in one session, strictly by calling the repository scripts (shared with the Colab notebook; all production gates unchanged).

**Before running** (Notebook settings): Accelerator = **GPU T4 x2** (only GPU 0 is used) · Internet = **On** · Add-ons > Secrets: `HF_TOKEN` (write scope) attached · Add Data: the source ZIP + the two evidence archives. Then edit only **A0** (`HF_BACKUP_REPO`, `EXPECTED_COMMIT`/`EXPECTED_ZIP_SHA256`) and run top to bottom; a `GATE FAILED` stops the run — see `docs/KAGGLE_RUNBOOK.md`.

⚠ `/kaggle/working` and `/tmp` disappear with the session. Production training REFUSES to start without a verified external backup (private Hugging Face repo, A2 + A7); temporary-only storage needs an explicit `ALLOW_TEMPORARY_STORAGE = True`.
"""

STAGE_D4 = """
## Stage D (continued) — Fine-tuned model evaluation (D4–D7)
The best adapter (selected by validation loss) is evaluated with the **frozen** inference protocol approved on the base model's validation results (prompt, batch size 8, 128 new tokens, greedy, thinking off, fp16). Validation first; the test split is generated **once**, only with the baseline approval file, and is never used to choose anything.
"""


def transform() -> list[tuple[str, str]]:
    cells: list[tuple[str, str]] = []
    for i, (kind, text) in enumerate(MASTER_CELLS):
        if kind == "markdown":
            if i == 0:
                text = TITLE.strip("\n")
            else:
                text = text.replace("Colab", "Kaggle").replace("COLAB_RUNBOOK", "KAGGLE_RUNBOOK").replace("/content/train_runs", "/tmp/train_runs")
            if text.startswith("## Stage E"):
                cells.append(("markdown", STAGE_D4.strip("\n")))
                for body in (D4, D5, D6, D7):
                    cells.append(("code", body.strip("\n")))
            cells.append((kind, text))
            continue
        lab = label(text)
        if lab == "A0":
            text = A0
        elif lab == "A1":
            text = sub(text, "smi = subprocess.run(", "os.environ['CUDA_VISIBLE_DEVICES'] = '0'      # Kaggle offers 2 x T4: use exactly ONE (children inherit this)\n"
                       "smi = subprocess.run(")
            text = sub(text, "'a GPU is attached', 'Runtime > Change runtime type > T4 GPU')",
                       "'a GPU is attached', 'Notebook settings > Accelerator > GPU T4 x2')")
            text = sub(text, "the assignment requires a T4; set ALLOW_NON_T4=True only for a clearly non-compliant diagnostic')",
                       "the assignment requires a T4 (not a P100); set ALLOW_NON_T4=True only for a clearly non-compliant diagnostic')\n"
                       "import urllib.request\n"
                       "try:\n    urllib.request.urlopen('https://huggingface.co', timeout=20); NET = True\n"
                       "except Exception as e:\n    NET = False; print('no internet:', type(e).__name__)\n"
                       "gate(NET, 'internet is enabled (model download, uv, Hugging Face backup)', 'Notebook settings > Internet > On (needs a phone-verified account)')\n"
                       "print('GPUs used by this run: 1 (index 0) | NVIDIA driver / CUDA are in the nvidia-smi line above; if the driver is older than the torch build needs, A6 fails -> set TORCH_INDEX_URL')")
        elif lab == "A2":
            text = A2
        elif lab == "A3":
            text = A3
        elif lab == "A4":
            text = sub(text, "VENV = pathlib.Path('/content/venv311')", "VENV = pathlib.Path('/tmp/venv311')      # outside /kaggle/working: not part of the saved output")
            text = sub(text, "using Colab python", "using Kaggle python")
        elif lab == "A5":
            i0 = text.index("try:                                                                             # optional HF token")
            text = text[:i0] + "# the Hugging Face token (Kaggle secret) was already placed in the environment by A2; it is never printed\n"
        elif lab == "R1":
            text = R1
        elif lab == "B2":
            text = sub(text, "'/content/smoke_work/'", "'/tmp/smoke_work/'")
        elif lab == "C6":
            text = sub(text, "'Runtime > Restart session (venv and files persist), then continue from B1'",
                       "'Run > Restart session (the venv in /tmp persists within the session), then continue from B1'")
        elif lab == "D1":
            text = sub(text, "RUN_ROOT = pathlib.Path('/content/train_runs')", "RUN_ROOT = pathlib.Path('/tmp/train_runs')      # fast local disk; the external backup is the durable copy")
        elif lab == "E1":
            text = E1
        elif lab == "E2":
            text = sub(text, "pathlib.Path('/content/backup_restore_probe')", "pathlib.Path('/tmp/backup_restore_probe')")
        elif lab == "E3":
            text = sub(text, "pathlib.Path('/content/train_runs')", "pathlib.Path('/tmp/train_runs')")
            text = sub(text, "Fresh runtime:", "Fresh session:")
        for a, b in (("Colab exports", "the notebook kernel exports"), ("Colab's default Python", "the platform's default Python"),
                     ("system Colab python", "system python")):                    # comments only
            text = text.replace(a, b)
        cells.append((kind, text.strip("\n")))
    return cells


def build() -> dict:
    cells = []
    for i, (kind, text) in enumerate(transform()):
        c = {"cell_type": kind, "metadata": {}, "id": f"k{i:03d}", "source": text.splitlines(keepends=True)}
        if kind == "code":
            c.update({"execution_count": None, "outputs": []})
        cells.append(c)
    return {"cells": cells,
            "metadata": {"kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True,
                                    "language": "python", "sourceType": "notebook"},
                         "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    nb = build()
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(nb['cells'])} cells)")
