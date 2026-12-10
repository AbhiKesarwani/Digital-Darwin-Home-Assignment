"""Generate notebooks/master_gpu_execution.ipynb (cells are authored here as plain text so they can be reviewed and tested).

The notebook ONLY orchestrates: every training/evaluation/verification step is a call to a script in scripts/ through the
Python 3.11 venv interpreter. Run:  python scripts/build_master_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "master_gpu_execution.ipynb"
CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("markdown", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


# =====================================================================================================================
md("""
# Digital Darwin — Section B: master GPU execution notebook (Colab T4)
Runs **Phase 01B/01C smoke test → Phase 04 baseline → Phase 06 LoRA fine-tuning → export**, strictly by calling the repository scripts.
Nothing is trained or evaluated inside the notebook, and **no stage continues if its acceptance gate fails**.

**How to use:** run the cells top to bottom. Every stage has *GATE* cells: if one prints `GATE FAILED`, stop and use the recovery table in `docs/COLAB_RUNBOOK.md` (do not edit around a failed gate).
Edit only the **settings cell** (A0) and the two approval flags in C4. Runtime must be **GPU = T4** (Runtime → Change runtime type).

⚠ **Local Colab storage (`/content`) is temporary.** Prefer Google Drive (A2). If Drive is unavailable the notebook falls back to local storage and tells you to download archives (stage E) regularly.
""")

# ----------------------------------------------------------------------------------------------------- STAGE A
md("## Stage A — Setup")
code('''
# ===== A0. SETTINGS (the only cell you normally edit) =================================================================
SOURCE_MODE = 'zip'            # 'zip' (upload dist/dd_sectionb_source_*.zip built by scripts/make_source_zip.py) | 'github'
SOURCE_ZIP = None              # path of the ZIP already on this runtime / Drive, or None -> an upload dialog opens
EXPECTED_ZIP_SHA256 = ''       # paste the zip_sha256 printed by make_source_zip.py (strongly recommended)
ALLOW_DIRTY_SOURCE = False     # True only if you knowingly built the ZIP from a dirty working tree
GITHUB_URL = 'https://github.com/AbhiKesarwani/Digital-Darwin-Home-Assignment.git'
GITHUB_COMMIT = ''             # FULL 40-hex pinned commit (only valid if that commit has actually been pushed)

PROFILE = '2x8'                # '2x8' (micro-batch 2 x accum 8) | '1x16' | '1x16_gc' (1x16 + gradient checkpointing) | '0.6b'
APPROVED_QWEN3_0_6B = False    # the 0.6b profile is refused unless the USER explicitly set this to True

STORAGE = 'auto'               # 'drive' | 'local' | 'auto' (try Drive, fall back to local with a warning)
DRIVE_DIR = 'MyDrive/dd_sectionb'
PY311_METHOD = 'auto'          # 'auto' | 'uv' | 'deadsnakes'  (how to obtain Python 3.11)
TORCH_INDEX_URL = ''           # optional, e.g. 'https://download.pytorch.org/whl/cu126'; '' = default PyPI wheel
ALLOW_NON_T4 = False           # diagnostic only: results are then labelled NON-COMPLIANT
ALLOW_NON_311 = False          # diagnostic only (documented Option C): skip the Python 3.11 requirement -> NON-COMPLIANT evidence
''')

code('''
# ===== A1. Detect GPU / driver / Python (inline: the repository is not imported yet) ==================================
import json, os, platform, subprocess, sys, shutil, hashlib, time, datetime, pathlib, zipfile, secrets

def sh(cmd, check=True, cwd=None, env=None):
    """Run a command (list, never a shell string) and stream its output. Raises on failure when check=True."""
    assert isinstance(cmd, (list, tuple)), 'pass a list'
    cmd = [str(c) for c in cmd]
    print('$', ' '.join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=cwd,
                         env={**os.environ, **(env or {})})
    for line in p.stdout:
        print(line, end='')
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f'command failed with exit code {rc}: {" ".join(cmd[:6])} ...')
    return rc

def gate(ok, name, hint=''):
    print(('GATE PASSED: ' if ok else 'GATE FAILED: ') + name + (('  -> ' + hint) if (hint and not ok) else ''))
    if not ok:
        raise SystemExit('Stopped: ' + name)

smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,compute_cap', '--format=csv,noheader'],
                     capture_output=True, text=True)
print('system python :', sys.version.split()[0], '|', platform.platform())
print('nvidia-smi    :', smi.stdout.strip() or smi.stderr.strip() or 'NOT AVAILABLE')
gate(smi.returncode == 0 and bool(smi.stdout.strip()), 'a GPU is attached', 'Runtime > Change runtime type > T4 GPU')
gate(('T4' in smi.stdout) or ALLOW_NON_T4, 'GPU is a T4', 'the assignment requires a T4; set ALLOW_NON_T4=True only for a clearly non-compliant diagnostic')
''')

code('''
# ===== A2. Persistent storage (Drive when possible, local fallback with a warning) ===================================
PERSIST = None
STORAGE_NOTE = ''
if STORAGE in ('drive', 'auto'):
    try:
        from google.colab import drive
        try:
            drive.mount('/content/drive')
        except Exception as e1:
            print('drive.mount failed:', type(e1).__name__, e1, '- retrying once with force_remount=True')
            drive.mount('/content/drive', force_remount=True)
        PERSIST = pathlib.Path('/content/drive') / DRIVE_DIR
        STORAGE_NOTE = 'Google Drive'
    except Exception as e:
        print('Google Drive unavailable:', type(e).__name__, e)
        print('Alternatives: (1) Runtime > Disconnect and delete runtime, then retry; (2) sign in to the SAME Google account in this browser;')
        print('              (3) set STORAGE = "local" and rely on stage E downloads; (4) mount manually in a new cell: drive.mount("/content/drive", force_remount=True)')
        if STORAGE == 'drive':
            raise SystemExit('STORAGE="drive" was requested but Drive could not be mounted')
if PERSIST is None:
    PERSIST = pathlib.Path('/content/dd_persist')
    STORAGE_NOTE = 'LOCAL Colab disk (TEMPORARY)'
PERSIST.mkdir(parents=True, exist_ok=True)
print('PERSIST =', PERSIST, '|', STORAGE_NOTE)
if 'LOCAL' in STORAGE_NOTE:
    print('\\n' + '!' * 78 + '\\n! WARNING: everything below is lost when the runtime ends. Run the stage-E export cell after each stage\\n! and download the archives, otherwise a disconnect costs you the whole run.\\n' + '!' * 78)
''')

code('''
# ===== A3. Import the source (ZIP upload OR pinned GitHub commit) and verify its identity ===========================
WORK = pathlib.Path('/content')
if SOURCE_MODE == 'zip':
    zp = SOURCE_ZIP
    if not zp:
        from google.colab import files
        up = files.upload()                       # choose dist/dd_sectionb_source_<commit>.zip
        zp = '/content/' + next(iter(up))
    zp = pathlib.Path(zp)
    gate(zp.exists(), f'source ZIP exists: {zp}')
    if (WORK / 'section_b').exists():
        shutil.rmtree(WORK / 'section_b')         # a fresh, unmodified snapshot every time
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():                    # refuse path traversal
            assert not n.startswith('/') and '..' not in n.split('/'), n
        z.extractall(WORK)
    REPO = WORK / 'section_b'
else:
    assert len(GITHUB_COMMIT) == 40, 'GITHUB_COMMIT must be a full 40-hex sha (and must have been pushed)'
    if not (WORK / 'dd_repo').exists():
        sh(['git', 'clone', '--no-checkout', GITHUB_URL, str(WORK / 'dd_repo')])   # single attempt; no credential retries
    sh(['git', '-C', str(WORK / 'dd_repo'), 'checkout', '--detach', GITHUB_COMMIT])
    REPO = WORK / 'dd_repo' / 'section_b'
os.chdir(REPO)
print('REPO =', REPO)
if SOURCE_MODE == 'zip':
    args = ['verify-source', '--root', str(REPO), '--zip', str(zp)] + (['--expect-zip-sha256', EXPECTED_ZIP_SHA256] if EXPECTED_ZIP_SHA256 else []) + (['--allow-dirty'] if ALLOW_DIRTY_SOURCE else [])
else:
    args = ['verify-github', '--root', str(REPO.parent), '--expect-commit', GITHUB_COMMIT]
rc = sh([sys.executable, 'scripts/colab_support.py'] + args, check=False)     # stdlib-only subcommands: system python is fine here
gate(rc == 0, 'source identity + frozen dataset hashes verified',
     'wrong/modified ZIP or a changed data file: rebuild the ZIP locally (scripts/make_source_zip.py) and re-upload')
if not EXPECTED_ZIP_SHA256 and SOURCE_MODE == 'zip':
    print('NOTE: EXPECTED_ZIP_SHA256 is empty - the ZIP is consistent with its own manifest, but was not compared with what you built.')
''')

code('''
# ===== A4. Python 3.11 virtual environment (independent of Colab's default Python) ===================================
VENV = pathlib.Path('/content/venv311')
PY = str(VENV / 'bin' / 'python')

def have_py311():
    return os.path.exists(PY) and subprocess.run([PY, '-c', 'import sys; raise SystemExit(sys.version_info[:2] != (3, 11))']).returncode == 0

if not have_py311() and not ALLOW_NON_311:
    errors = []
    if PY311_METHOD in ('auto', 'uv'):
        try:                                                       # Option A: uv downloads a standalone CPython 3.11
            sh([sys.executable, '-m', 'pip', 'install', '-q', 'uv'])
            sh([sys.executable, '-m', 'uv', 'venv', '--python', '3.11', str(VENV)])
        except Exception as e:
            errors.append(f'uv: {e}')
    if not have_py311() and PY311_METHOD in ('auto', 'deadsnakes'):
        try:                                                       # Option B: system python3.11 from the Ubuntu/deadsnakes repos
            sh(['apt-get', 'update', '-qq'])
            sh(['apt-get', 'install', '-y', '-qq', 'software-properties-common'])
            sh(['add-apt-repository', '-y', 'ppa:deadsnakes/ppa'], check=False)   # Ubuntu LTS has no python3.11 without this PPA
            sh(['apt-get', 'update', '-qq'])
            sh(['apt-get', 'install', '-y', '-qq', 'python3.11', 'python3.11-venv'])
            sh(['python3.11', '-m', 'venv', str(VENV)])
        except Exception as e:
            errors.append(f'deadsnakes/apt: {e}')
    if not have_py311():
        print('\\n'.join(errors))
        print('Option C (documented deviation): set ALLOW_NON_311 = True. The smoke test then records python_is_3_11=False and the evidence is NON-COMPLIANT.')
if ALLOW_NON_311 and not have_py311():
    PY = sys.executable
    print('WARNING: using Colab python', sys.version.split()[0], '- assignment requires 3.11 (non-compliant diagnostic)')
gate(have_py311() or ALLOW_NON_311, 'Python 3.11 interpreter ready', 'see the options printed above / docs/COLAB_RUNBOOK.md')
print('PY =', PY); sh([PY, '--version'])
''')

code('''
# ===== A5. Install pinned dependencies into the 3.11 venv (every later command uses PY) ==============================
if subprocess.run([sys.executable, '-m', 'uv', '--version'], capture_output=True).returncode != 0:
    sh([sys.executable, '-m', 'pip', 'install', '-q', 'uv'])
UV = [sys.executable, '-m', 'uv']
sh(UV + ['pip', 'install', '--python', PY, 'torch'] + (['--index-url', TORCH_INDEX_URL] if TORCH_INDEX_URL else []))   # torch is deliberately not pinned in requirements.txt (Phase 01C pins the verified one)
sh(UV + ['pip', 'install', '--python', PY, '-r', 'requirements.txt', 'pip'])      # pip itself is only needed for `pip freeze` in B4
sh([PY, '-c', 'import transformers, peft, tokenizers, pydantic, yaml, torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "| transformers", transformers.__version__, "| peft", peft.__version__)'])
try:                                                                             # optional HF token (public models do not need it); never printed
    from google.colab import userdata
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
except Exception:
    print('No HF_TOKEN secret (fine: both models are public).')
''')

code('''
# ===== A6. GATE A: real CUDA work on the T4 (compute capability 7.5), configuration + dataset re-verified via the venv ===
CS = [PY, 'scripts/colab_support.py']
rc1 = sh(CS + ['gpu-check'] + (['--allow-non-t4'] if ALLOW_NON_T4 else []), check=False)
gate(rc1 == 0, 'torch CUDA works on the T4 (fp16 matmul, autocast+GradScaler step, sm_75 kernels)',
     'CPU-only torch or no sm_75 kernels: set TORCH_INDEX_URL to a CUDA wheel index and re-run A5 (docs/COLAB_RUNBOOK.md, dependency failures)')
rc2 = sh([PY, 'scripts/train.py', '--config', 'configs/training.yaml', '--check-config'], check=False)
print('(the production_gates block above is EXPECTED to show failures here: smoke test / baseline do not exist yet)')
gate(rc2 == 0, 'config valid, dataset hashes verified, no train/val/test leakage')
sh(CS + ['storage-check', '--path', str(PERSIST)])
print('\\nSTAGE A COMPLETE')
''')

# ----------------------------------------------------------------------------------------------------- STAGE B
md("""
## Stage B — Phase 01B (GPU smoke test) and 01C (environment freeze)
The smoke test runs the **actual training shape** (profile from A0: fp16, max length 768, micro-batch × accumulation) on the pinned model and **must pass fully** before anything else. The training gate later compares its evidence with the training config field by field, so do not change the profile afterwards without re-running it.

Memory fallbacks, in order — change `PROFILE` in A0, re-run **B1 and B2** (each run gets a new directory):
1. `2x8` → 2. `1x16` (micro-batch 1 × accumulation 16, same effective batch 16) → 3. `1x16_gc` (+ gradient checkpointing) → 4. `0.6b` **only after you explicitly set `APPROVED_QWEN3_0_6B = True`**.
""")

code('''
# ===== B1. Select the configuration profile (writes configs/selected/{training,baseline}.yaml) =========================
SEL_DIR = REPO / 'configs' / 'selected'
cmd = CS + ['make-config', '--profile', PROFILE, '--persist-root', str(PERSIST), '--out-dir', str(SEL_DIR)] + (['--user-approved-0p6b'] if APPROVED_QWEN3_0_6B else [])
rc = sh(cmd, check=False)
gate(rc == 0, f'profile {PROFILE} selected and its training config validates')
SEL = json.load(open(SEL_DIR / 'selection.json'))
TRAIN_CFG, BASE_CFG = SEL['training_config'], SEL['baseline_config']
print('model:', SEL['model'], '@', SEL['revision'][:12], '| micro x accum:', SEL['micro_batch'], 'x', SEL['grad_accum'], '| grad ckpt:', SEL['gradient_checkpointing'], '| run:', SEL['run_name'])
''')

code('''
# ===== B2. Phase 01B: run the smoke test with the SELECTED training shape (new evidence directory every run) =========
RUN_ID = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + SEL['model'].split('/')[-1].lower() + '_' + PROFILE.replace('.', 'p')
SMOKE_DIR = PERSIST / 'phase01' / 'runs' / RUN_ID
cmd = [PY, 'scripts/gpu_smoke_test.py', '--run-dir', str(SMOKE_DIR), '--work-dir', '/content/smoke_work/' + RUN_ID] + SEL['smoke_args'] + (['--allow-non-t4'] if ALLOW_NON_T4 else [])
SMOKE_RC = sh(cmd, check=False)
SMOKE_DIR.mkdir(parents=True, exist_ok=True)
json.dump({'run_id': RUN_ID, 'exit_code': SMOKE_RC, 'command': cmd, 'profile': PROFILE}, open(SMOKE_DIR / 'exit_code.json', 'w'), indent=2)
print('smoke exit code:', SMOKE_RC, '(0 = pass, 1 = a stage failed, 2 = partial: natural OK but max-length shape NOT proven)')
''')

code('''
# ===== B3. GATE B: smoke evidence must be a FULL pass and match the training configuration ============================
rc = sh(CS + ['check-smoke', '--smoke-json', str(SMOKE_DIR / 'smoke_test.json'), '--config', TRAIN_CFG], check=False)
gate(rc == 0 and SMOKE_RC == 0, 'smoke test fully passed for the selected training shape (memory, finite loss/grads, params, adapter reload)',
     'OOM/partial -> switch PROFILE to the next fallback in A0 and re-run B1+B2; other failures -> docs/COLAB_RUNBOOK.md')
import yaml                                       # available in system Colab python; the venv copy is used by the scripts
t = yaml.safe_load(open(TRAIN_CFG)); t['gates']['gpu_smoke_test_json'] = str(SMOKE_DIR / 'smoke_test.json')
open(TRAIN_CFG, 'w').write(yaml.safe_dump(t, sort_keys=False))     # the production gate re-checks this evidence field by field
''')

code('''
# ===== B4. Phase 01C: freeze the verified environment (pip freeze + version lock; pins checked against requirements.txt) ====
rc = sh(CS + ['freeze-env', '--out-dir', str(PERSIST / 'phase01')], check=False)
gate(rc == 0, 'environment frozen; every requirements.txt pin matches the installed version; Python is 3.11',
     'a pin differs from what pip installed: do NOT edit around it - record it and decide in a reviewed commit (Phase 01C)')
print('Artifacts: phase01/pip_freeze_colab.txt and phase01/environment_lock.json in', PERSIST)
print('Promoting these versions into requirements.txt is a separate, reviewed local commit (Phase 01C) - not done here.')
print('\\nSTAGE B COMPLETE (01.10-01.15 stay PENDING until you review this evidence and the repo docs are updated)')
''')

# ----------------------------------------------------------------------------------------------------- STAGE C
md("""
## Stage C — Actual baseline (Phase 04)
Order: **pilot (16 validation records)** → **full validation (240)** → **report** → **your approval of the inference settings** → **frozen test baseline (240)**.
Settings (`max_new_tokens`, `batch_size`) are tuned on **validation only**. The test split cannot be generated without an approval file whose settings match, and every test run is logged in `test_run_log.jsonl`.
""")

code('''
# ===== C1. Validation pilot (16 records, separate output dir; a smoke check of the real model + parsing) ================
PILOT = PERSIST / 'baseline_pilot'
rc = sh([PY, 'scripts/evaluate.py', '--config', BASE_CFG, '--split', 'validation', '--limit', '16', '--output-dir', str(PILOT)], check=False)
gate(rc == 0, 'pilot ran on the real model')
sh(CS + ['report-baseline', '--dir', str(PILOT), '--split', 'validation'])
print('Look at truncation_rate and eos_completion_rate: if truncation_rate > 0 raise generation.max_new_tokens in configs/selected/baseline.yaml (and use a NEW PERSIST subfolder).')
''')

code('''
# ===== C2. Full validation baseline (240 records; resumable - re-run this cell after a disconnect) ===================
BASE_DIR = PERSIST / 'baseline'
rc = sh([PY, 'scripts/evaluate.py', '--config', BASE_CFG, '--split', 'validation'], check=False)   # output_dir = PERSIST/baseline (set by make-config)
gate(rc == 0, 'full validation baseline finished (240 records, none dropped)',
     'if it says settings differ from saved raw predictions you changed the config mid-run: delete baseline/validation or use a new PERSIST subfolder')
''')

code('''
# ===== C3. Report: JSON validity, schema validity, truncation, EOS completion, inference speed =====================
sh(CS + ['report-baseline', '--dir', str(BASE_DIR), '--split', 'validation'])
''')

code('''
# ===== C4. MANUAL APPROVAL GATE: freeze the inference settings (decided on VALIDATION results only) ================
# Read the report above. Only set this True if you accept max_new_tokens / batch_size / prompt as the FINAL baseline protocol.
# If the settings must change: edit configs/selected/baseline.yaml, delete the validation folder (or use a new PERSIST subfolder), re-run C2-C3.
APPROVE_INFERENCE_SETTINGS = False
ACCEPT_TRUNCATION = False        # only if you accept that some outputs hit max_new_tokens
APPROVAL_NOTE = ''
gate(APPROVE_INFERENCE_SETTINGS, 'you approved the inference settings (set APPROVE_INFERENCE_SETTINGS = True in this cell)')
rc = sh(CS + ['approve-inference', '--dir', str(BASE_DIR), '--note', APPROVAL_NOTE] + (['--accept-truncation'] if ACCEPT_TRUNCATION else []), check=False)
gate(rc == 0, 'approval record written (settings fingerprint + validation snapshot)')
''')

code('''
# ===== C5. Frozen TEST baseline (240 records; runs once; refuses unless the approval matches these exact settings) ====
rc = sh([PY, 'scripts/evaluate.py', '--config', BASE_CFG, '--split', 'test', '--confirm-test', '--approval', str(BASE_DIR / 'inference_approval.json')], check=False)
gate(rc == 0, 'test baseline finished (240 records)', 'exit 2/4 = approval missing or settings differ; never change settings after seeing test results')
sh(CS + ['report-baseline', '--dir', str(BASE_DIR), '--split', 'test'])
''')

code('''
# ===== C6. GATE C: complete baseline evidence for the same model/dataset/prompt; GPU memory released ================
rc = sh(CS + ['gpu-idle', '--max-mib', '500'], check=False)        # evaluation ran in subprocesses, so the model process is gone
gate(rc == 0, 'GPU memory is free before training', 'Runtime > Restart session (venv and files persist), then continue from B1')
res = subprocess.run([PY, 'scripts/train.py', '--config', TRAIN_CFG, '--check-config'], capture_output=True, text=True)
pg = json.loads(res.stdout)['production_gates']
print({k: ('OK' if not v else v) for k, v in pg.items() if k != 'passed'})
gate(pg['passed'], 'ALL production training gates pass (dataset, GPU evidence for this shape, complete baseline, runtime)')
print('\\nSTAGE C COMPLETE')
''')

# ----------------------------------------------------------------------------------------------------- STAGE D
md("""
## Stage D — Actual LoRA fine-tuning (Phase 06)
Calls `scripts/train.py` with the selected config (3 epochs, effective batch 16, 1,600 train / 240 validation records). The log shows loss, learning rate, seconds/step, an ETA from the first steps (and a `[projection]` line at step 5) and peak GPU memory.
Checkpoints (SHA-256 verified) and the best adapter are written **directly to `PERSIST`**. **If the session dies: re-run A0–A6 and B1, then this cell — it resumes automatically.**
""")

code('''
# ===== D1. Train (resumes automatically from the newest INTACT checkpoint if the run folder already exists) ==========
RUN_DIR = PERSIST / 'training' / SEL['run_name']
has_ckpt = (RUN_DIR / 'checkpoints').exists() and any((RUN_DIR / 'checkpoints').iterdir())
resume = RUN_DIR.exists() and any(RUN_DIR.iterdir())      # also covers a crash before the first checkpoint (train.py then restarts cleanly)
if has_ckpt:
    print('Existing checkpoints found - verifying them before resuming ...')
    rcv = sh([PY, 'scripts/train.py', '--verify-checkpoints', str(RUN_DIR)], check=False)
    gate(rcv == 0, 'checkpoints + best adapter verified intact', 'corrupt/partial copy: restore a good archive (E3) or delete the damaged step-* folder')
cmd = [PY, 'scripts/train.py', '--config', TRAIN_CFG, '--gpu-evidence', str(SMOKE_DIR / 'smoke_test.json')] + (['--resume'] if resume else [])
TRAIN_RC = sh(cmd, check=False)
print('train exit code:', TRAIN_RC, '(0 = finished and adapter reload verified; 5 = a production gate refused; 7 = training aborted; 8 = reload check failed)')
''')

code('''
# ===== D2. GATE D: finished run, finite training, best adapter intact and reloadable ==================================
gate((RUN_DIR / 'training_summary.json').exists(), 'training produced a summary (see the log above for the abort reason)')
S = json.load(open(RUN_DIR / 'training_summary.json'))
print({k: S.get(k) for k in ('global_step', 'total_steps', 'finished', 'best_step', 'best_val_loss', 'skipped_steps', 'nonfinite_losses',
                             'train_seconds_total', 'tokens_per_second', 'peak_gpu_memory_gib', 'best_adapter_integrity_errors')})
print('adapter reload check:', S.get('adapter_reload_check'))
gate(TRAIN_RC == 0 and S.get('finished') and not S.get('best_adapter_integrity_errors') and S.get('adapter_reload_check', {}).get('ok') is True,
     'training finished, best adapter intact and reproduces its logits after reload')
from IPython.display import Image, display
display(Image(filename=str(RUN_DIR / 'loss_curve.png')))
''')

# ----------------------------------------------------------------------------------------------------- STAGE E
md("""
## Stage E — Persistence, export and recovery
Three archives are produced (no full model weights, no caches, no credentials; every file hashed in `ARCHIVE_MANIFEST.json`):
`dd_evidence_*.zip` (JSON/log/PNG/predictions, smoke + baseline + training evidence, selected configs, source manifest), `dd_best_adapter_*.zip` (best LoRA adapter + tokenizer + run summary), `dd_resume_checkpoints_*.zip` (newest intact checkpoints, for resuming on a new runtime).
""")

code('''
# ===== E1. Verify what is stored (checkpoints + best adapter re-hashed) ==============================================
rc = sh([PY, 'scripts/train.py', '--verify-checkpoints', str(RUN_DIR)], check=False)
print('checkpoint verification exit code:', rc, '(0 = resumable and intact)')
''')

code('''
# ===== E2. Export + download archives (run after every stage; essential if STORAGE fell back to local) ===============
EXPORT_DIR = PERSIST / 'exports'
cmd = CS + ['export', '--persist-root', str(PERSIST), '--out-dir', str(EXPORT_DIR), '--training-run', str(RUN_DIR), '--kind', 'all',
            '--selected-config-dir', str(SEL_DIR), '--source-manifest', str(REPO / 'SOURCE_MANIFEST.json')]
rc = sh(cmd, check=False)
gate(rc == 0, 'archives built (evidence, best adapter, resume checkpoints)')
try:
    from google.colab import files
    for z in sorted(EXPORT_DIR.glob('dd_*.zip'), key=os.path.getmtime)[-3:]:
        print('downloading', z.name, round(z.stat().st_size / 2**20, 1), 'MiB'); files.download(str(z))
except Exception as e:
    print('Automatic download unavailable (', e, '). Download the files from the Colab file browser:', EXPORT_DIR)
print('REMINDER: storage was', STORAGE_NOTE)
''')

code('''
# ===== E3. RECOVERY on a fresh runtime: restore checkpoints from an archive, then re-run D1 (it resumes) ==============
# Run A0-A6 and B1 first (same PROFILE). Then set RESTORE_ZIP to the dd_resume_checkpoints_*.zip you downloaded / kept on Drive.
RESTORE_ZIP = None      # e.g. '/content/dd_resume_checkpoints_20261212T101500Z.zip'
if RESTORE_ZIP:
    RUN_DIR = PERSIST / 'training' / SEL['run_name']
    rc = sh(CS + ['restore', '--zip', RESTORE_ZIP, '--dest', str(RUN_DIR)], check=False)
    gate(rc == 0, 'checkpoints restored and verified; now re-run D1 to resume')
else:
    print('Nothing to restore (RESTORE_ZIP is None).')
''')

md("""
### Final checklist (what this notebook proves — and what it does not)
After a full run you hold: Phase 01B smoke-test evidence for the training shape, the frozen environment (`pip_freeze_colab.txt`), validation + test baselines with the approval record, and the trained adapter with its loss curve.
Updating `docs/` (01.10–01.15, 04.14/04.15, 05.17), reviewing the numbers and committing the evidence are **local follow-up steps** — the notebook does not mark anything VERIFIED.
""")


def build() -> dict:
    cells = []
    for i, (kind, text) in enumerate(CELLS):
        c = {"cell_type": kind, "metadata": {}, "id": f"c{i:03d}", "source": text.splitlines(keepends=True)}
        if kind == "code":
            c.update({"execution_count": None, "outputs": []})
        cells.append(c)
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(CELLS)} cells)")
