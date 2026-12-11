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
Runs **setup → evidence restore + compatibility checks (smoke test / baseline reused only if every gate agrees) → Phase 06 LoRA fine-tuning with verified external backups → finalization → export**, strictly by calling the repository scripts.
Nothing is trained or evaluated inside the notebook, and **no stage continues if its acceptance gate fails**.

**How to use:** run the cells top to bottom. Every stage has *GATE* cells: if one prints `GATE FAILED`, stop and use the recovery table in `docs/COLAB_RUNBOOK.md` (do not edit around a failed gate).
Edit only the **settings cell** (A0) and the two approval flags in C4. Runtime must be **GPU = T4** (Runtime → Change runtime type).

⚠ **Local Colab storage (`/content`) is temporary — the first production run was lost this way.** Production training REFUSES to start without a verified external backup (Google Drive folder or a PRIVATE Hugging Face repo; A2 + A7). Temporary-only storage needs an explicit `ALLOW_TEMPORARY_STORAGE = True`.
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

BACKUP = 'drive'               # 'drive' (Google Drive folder) | 'hf' (PRIVATE Hugging Face repo; HF_TOKEN secret with write scope)
DRIVE_DIR = 'MyDrive/dd_sectionb'
HF_BACKUP_REPO = ''            # '<your-hf-user>/dd-sectionb-backup' (must exist and be PRIVATE) when BACKUP == 'hf'
ALLOW_TEMPORARY_STORAGE = False  # True ONLY as an explicit decision: no external copy, a runtime reset loses the run

# Evidence from the earlier T4 sessions (None -> an upload dialog opens). Expected hashes: docs/COLAB_RUNBOOK.md.
RESTORE_EVIDENCE = True        # False = fresh smoke test + fresh baseline (only if the compatibility check refuses reuse)
PHASE01_EVIDENCE_ZIP = None
PHASE01_EVIDENCE_SHA256 = '894eb0a23d0f0d182df72ba6743f8dc821c09a8cd005bc12f6a2e4cedc37ad7b'
BASELINE_EVIDENCE_ZIP = None
BASELINE_EVIDENCE_SHA256 = 'de5b7e02bab3316351719a668e6081044d9a7ea6fd9e5364e113e44caf0dc5ea'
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
    # unbuffered + headless children: Colab exports MPLBACKEND=module://matplotlib_inline... which the venv cannot load,
    # and a piped child block-buffers its stdout unless told otherwise (the scripts also line-buffer themselves)
    child_env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'MPLBACKEND': 'Agg', 'USE_HUB_KERNELS': 'NO', **(env or {})}
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=cwd, env=child_env)
    for line in p.stdout:
        print(line, end='', flush=True)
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
# ===== A2. External storage: Google Drive folder or PRIVATE HF repo. NO silent fallback to temporary disk ============
PERSIST, BACKUP_SPEC, STORAGE_NOTE = None, None, ''
DRIVE_HELP = """Google Drive could not be mounted (e.g. 'credential propagation was unsuccessful'). Options:
 1. Runtime > Disconnect and delete runtime. Open the notebook with the SAME Google account that owns the Drive, allow
    third-party cookies for colab.research.google.com, run A0-A2 again and accept every consent screen.
 2. Mount from the file browser (folder icon > 'Mount Drive'), then re-run A2.
 3. Private Hugging Face repo instead: create a PRIVATE model repo, add a WRITE token as the Colab secret HF_TOKEN
    (key icon, notebook access ON), set BACKUP = 'hf' and HF_BACKUP_REPO in A0, re-run A0-A2.
 4. Only as an explicit decision: ALLOW_TEMPORARY_STORAGE = True (a runtime reset loses everything again)."""
if BACKUP == 'drive':
    from google.colab import drive
    for attempt, kw in enumerate(({}, {'force_remount': True}), 1):
        try:
            drive.mount('/content/drive', **kw)
            break
        except Exception as e:
            print(f'drive.mount attempt {attempt} failed:', type(e).__name__, str(e)[:200])
    if os.path.ismount('/content/drive'):
        PERSIST = pathlib.Path('/content/drive') / DRIVE_DIR
        BACKUP_SPEC = 'dir:' + str(PERSIST / 'backups')
        STORAGE_NOTE = 'Google Drive'
    else:
        print(DRIVE_HELP)
elif BACKUP == 'hf':
    assert HF_BACKUP_REPO.count('/') == 1, 'set HF_BACKUP_REPO = "<user>/<private repo>" in A0'
    BACKUP_SPEC = 'hf:' + HF_BACKUP_REPO
    STORAGE_NOTE = 'private HF repo for training state; evidence on local disk (export + download in E2)'
if PERSIST is None:
    PERSIST = pathlib.Path('/content/dd_persist')
gate(BACKUP_SPEC is not None or ALLOW_TEMPORARY_STORAGE, 'external storage selected for production training',
     'see the options above; nothing is trained without it unless ALLOW_TEMPORARY_STORAGE = True')
PERSIST.mkdir(parents=True, exist_ok=True)
print('PERSIST =', PERSIST, '|', STORAGE_NOTE or 'TEMPORARY local disk (explicitly allowed)', '| backup:', BACKUP_SPEC)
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
if TORCH_INDEX_URL:                                                              # normally empty: the default PyPI wheel worked on the T4
    sh(UV + ['pip', 'install', '--python', PY, 'torch==2.15.0', '--index-url', TORCH_INDEX_URL])
sh(UV + ['pip', 'install', '--python', PY, '-r', 'requirements.txt', 'pip'])      # = the T4-verified lock (torch==2.15.0 ...); pip only for `pip freeze`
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
''')

code('''
# ===== A7. GATE A-storage: real write -> read-back -> hash on the EXTERNAL backup destination ========================
if BACKUP_SPEC:
    rc = sh(CS + ['backup-check', '--backup', BACKUP_SPEC, '--run-name', 'storage-probe'], check=False)
    gate(rc == 0, 'external backup storage verified (write -> read back -> hash)',
         'see the A2 options; HF: the repo must exist and be PRIVATE, and the token needs write scope')
else:
    print('!' * 78 + '\\n! NO EXTERNAL BACKUP (ALLOW_TEMPORARY_STORAGE=True): a runtime reset loses the run.\\n' + '!' * 78)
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
REUSE_SMOKE = REUSE_BASELINE = False
SMOKE_DIR = None
''')

code('''
# ===== R1. Restore the earlier T4 evidence (phase01 smoke + env lock, phase04 baseline). Never overwrites evidence ====
def _get_zip(path, label):
    if path:
        return pathlib.Path(path)
    from google.colab import files
    print('Upload', label); up = files.upload()
    return pathlib.Path('/content/' + next(iter(up)))

if RESTORE_EVIDENCE:
    for kind, zp, sha, dest in (('phase01', PHASE01_EVIDENCE_ZIP, PHASE01_EVIDENCE_SHA256, PERSIST / 'phase01'),
                                ('baseline', BASELINE_EVIDENCE_ZIP, BASELINE_EVIDENCE_SHA256, PERSIST / 'baseline')):
        z = _get_zip(zp, f'{kind} evidence ZIP')
        rc = sh(CS + ['restore-evidence', '--zip', str(z), '--kind', kind, '--dest', str(dest), '--expect-sha256', sha], check=False)
        gate(rc == 0, f'{kind} evidence restored and hash-verified (identical re-restore is fine; different evidence is refused)')
else:
    print('RESTORE_EVIDENCE = False: smoke test and baseline will be produced fresh in this runtime.')
''')

code('''
# ===== R2. Compatibility decision: may the restored evidence be REUSED here? (no gate is weakened) ===================
if RESTORE_EVIDENCE:
    passing = []
    for sj in sorted((PERSIST / 'phase01' / 'runs').glob('*/smoke_test.json')):
        st = json.load(open(sj))
        if st.get('overall') == 'pass' and (st.get('compliance') or {}).get('assignment_compliance') == 'full':
            passing.append(sj)
    if passing:
        res = subprocess.run(CS + ['check-compat', '--config', TRAIN_CFG, '--lock', str(PERSIST / 'phase01' / 'environment_lock.json'),
                                   '--smoke-json', str(passing[-1])], capture_output=True, text=True)
        print(res.stdout[-4000:], res.stderr[-2000:])
        rep = json.loads(res.stdout)
        REUSE_SMOKE, REUSE_BASELINE = rep['reuse_smoke'], rep['reuse_baseline']
        if REUSE_SMOKE:
            SMOKE_DIR = passing[-1].parent
            import yaml
            t = yaml.safe_load(open(TRAIN_CFG)); t['gates']['gpu_smoke_test_json'] = str(passing[-1])
            open(TRAIN_CFG, 'w').write(yaml.safe_dump(t, sort_keys=False))
    else:
        print('no fully passing smoke run in the restored evidence')
print('REUSE_SMOKE =', REUSE_SMOKE, '| REUSE_BASELINE =', REUSE_BASELINE,
      '-> cells B2-B4 / C1-C5 run only for what cannot be reused')
''')

code('''
# ===== B2. Phase 01B smoke test with the SELECTED shape -- SKIPPED when R2 verified the restored evidence ============
if REUSE_SMOKE:
    print('skipped: verified smoke evidence reused ->', SMOKE_DIR); SMOKE_RC = 0
else:
    RUN_ID = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + SEL['model'].split('/')[-1].lower() + '_' + PROFILE.replace('.', 'p')
    SMOKE_DIR = PERSIST / 'phase01' / 'runs' / RUN_ID
    cmd = [PY, 'scripts/gpu_smoke_test.py', '--run-dir', str(SMOKE_DIR), '--work-dir', '/content/smoke_work/' + RUN_ID] + SEL['smoke_args'] + (['--allow-non-t4'] if ALLOW_NON_T4 else [])
    SMOKE_RC = sh(cmd, check=False)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    json.dump({'run_id': RUN_ID, 'exit_code': SMOKE_RC, 'command': cmd, 'profile': PROFILE}, open(SMOKE_DIR / 'exit_code.json', 'w'), indent=2)
    print('smoke exit code:', SMOKE_RC, '(0 = pass, 1 = a stage failed, 2 = partial: natural OK but max-length shape NOT proven)')
''')

code('''
# ===== B3. GATE B: smoke evidence must be a FULL pass and match the training configuration (also for reused evidence) ===
rc = sh(CS + ['check-smoke', '--smoke-json', str(SMOKE_DIR / 'smoke_test.json'), '--config', TRAIN_CFG], check=False)
gate(rc == 0 and SMOKE_RC == 0, 'smoke test fully passed for the selected training shape (memory, finite loss/grads, params, adapter reload)',
     'OOM/partial -> switch PROFILE to the next fallback in A0 and re-run B1+B2; other failures -> docs/COLAB_RUNBOOK.md')
import yaml                                       # available in system Colab python; the venv copy is used by the scripts
t = yaml.safe_load(open(TRAIN_CFG)); t['gates']['gpu_smoke_test_json'] = str(SMOKE_DIR / 'smoke_test.json')
open(TRAIN_CFG, 'w').write(yaml.safe_dump(t, sort_keys=False))     # the production gate re-checks this evidence field by field
''')

code('''
# ===== B4. Phase 01C environment record for THIS runtime (new folder; the restored lock is never overwritten) ===========
rc = sh(CS + ['freeze-env', '--out-dir', str(PERSIST / ('phase01_runtime_' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')))], check=False)
gate(rc == 0, 'environment frozen; every requirements.txt pin matches the installed version; Python is 3.11',
     'a pin differs from what pip installed: do NOT edit around it - record it and decide in a reviewed commit')
print('\\nSTAGE B COMPLETE')
''')

# ----------------------------------------------------------------------------------------------------- STAGE C
md("""
## Stage C — Actual baseline (Phase 04) — skipped automatically when R2 reused the verified baseline
Order: **pilot (16 validation records)** → **full validation (240)** → **report** → **your approval of the inference settings** → **frozen test baseline (240)**.
Settings (`max_new_tokens`, `batch_size`) are tuned on **validation only**. The test split cannot be generated without an approval file whose settings match, and every test run is logged in `test_run_log.jsonl`.
""")

code('''
# ===== C1. Validation pilot (16 records, separate output dir; a smoke check of the real model + parsing) ================
BASE_DIR = PERSIST / 'baseline'
if REUSE_BASELINE:
    print('skipped: verified baseline reused (no pilot needed)')
else:
    PILOT = PERSIST / 'baseline_pilot'
    rc = sh([PY, 'scripts/evaluate.py', '--config', BASE_CFG, '--split', 'validation', '--limit', '16', '--output-dir', str(PILOT)], check=False)
    gate(rc == 0, 'pilot ran on the real model')
    sh(CS + ['report-baseline', '--dir', str(PILOT), '--split', 'validation'])
    print('Look at truncation_rate and eos_completion_rate: if truncation_rate > 0 raise generation.max_new_tokens in configs/selected/baseline.yaml (and use a NEW PERSIST subfolder).')
''')

code('''
# ===== C2. Full validation baseline (240 records; resumable - re-run this cell after a disconnect) ===================
BASE_DIR = PERSIST / 'baseline'
if REUSE_BASELINE:
    print('skipped: verified validation baseline reused')
else:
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
BASE_DIR = PERSIST / 'baseline'
if REUSE_BASELINE:
    print('skipped: approval record restored with the baseline evidence (inference_approval.json)')
else:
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
BASE_DIR = PERSIST / 'baseline'
if REUSE_BASELINE:
    print('skipped: verified frozen TEST baseline reused - the test split is NOT run again')
else:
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
`scripts/train.py` with the approved config (3 epochs, effective batch 16, 1,600 train / 240 validation, validation-loss best-checkpoint selection). The run directory lives on fast local disk (`/content/train_runs`); **every verified checkpoint (every 25 steps), the best adapter and the run files are mirrored to the external backup and re-verified there**. A backup failure stops training (exit 10) instead of continuing unprotected.
Progress streams live: `[init]` milestones, a line every 10 steps with s/step + ETA + peak GPU memory, `[eval]`, `[ckpt]`, `[best]`, `[backup]`, `[finalize]`.
**After a runtime reset:** run A0–A7, B1, R1–R2, B3, C6, then D1 — it restores the newest verified backup and resumes (or only finalizes if optimization had finished).
""")

code('''
# ===== D1. Train with verified external backups (auto-restore + resume; never retrains a finished run) ==============
RUN_ROOT = pathlib.Path('/content/train_runs')
RUN_DIR = RUN_ROOT / SEL['run_name']
SMOKE_JSON = str(SMOKE_DIR / 'smoke_test.json')
if BACKUP_SPEC and not (RUN_DIR.exists() and any(RUN_DIR.iterdir())):
    rc = sh([PY, 'scripts/train.py', '--restore-backup', BACKUP_SPEC, '--run-name', SEL['run_name'], '--output-dir', str(RUN_ROOT)], check=False)
    print('restore from backup:', 'restored - training resumes from it' if rc == 0 else 'nothing restorable (fresh run; train.py refuses if the backup holds checkpoints it cannot use)')
has_ckpt = (RUN_DIR / 'checkpoints').exists() and any((RUN_DIR / 'checkpoints').glob('step-*'))
resume = RUN_DIR.exists() and any(RUN_DIR.iterdir())
if has_ckpt:
    rcv = sh([PY, 'scripts/train.py', '--verify-checkpoints', str(RUN_DIR)], check=False)
    gate(rcv == 0, 'local checkpoints + best adapter verified intact before resuming', 'docs/COLAB_RUNBOOK.md (recovery)')
cmd = [PY, 'scripts/train.py', '--config', TRAIN_CFG, '--gpu-evidence', SMOKE_JSON, '--output-dir', str(RUN_ROOT)]
cmd += ['--backup', BACKUP_SPEC] if BACKUP_SPEC else ['--allow-temporary-storage']
TRAIN_RC = sh(cmd + (['--resume'] if resume else []), check=False)
print('train exit code:', TRAIN_RC, '| 0 complete | 5 gate refused | 7 aborted | 8 reload check failed | 10 backup failed | 11 finalization incomplete -> run D2')
''')

code('''
# ===== D2. Finalization ONLY (no optimizer steps): run if D1 ended with 11, or to redo the loss curve / reload check ===
FINALIZE_ONLY = TRAIN_RC == 11
if FINALIZE_ONLY:
    cmd = [PY, 'scripts/train.py', '--config', TRAIN_CFG, '--gpu-evidence', SMOKE_JSON, '--output-dir', str(RUN_ROOT), '--finalize-only']
    cmd += ['--backup', BACKUP_SPEC] if BACKUP_SPEC else ['--allow-temporary-storage']
    TRAIN_RC = sh(cmd, check=False)
    print('finalize-only exit code:', TRAIN_RC)
else:
    print('not needed (D1 exit code', TRAIN_RC, ')')
''')

code('''
# ===== D3. GATE D: optimization finished, loss curve written, best adapter intact and reproduces its logits ===========
gate((RUN_DIR / 'training_summary.json').exists(), 'training produced a summary (see the log above for the abort reason)')
S = json.load(open(RUN_DIR / 'training_summary.json'))
print({k: S.get(k) for k in ('global_step', 'total_steps', 'finished', 'best_step', 'best_val_loss', 'skipped_steps', 'nonfinite_losses',
                             'train_seconds_total', 'tokens_per_second', 'peak_gpu_memory_gib', 'best_adapter_integrity_errors')})
print('finalization:', S.get('finalization')); print('adapter reload check:', S.get('adapter_reload_check'))
gate(TRAIN_RC == 0 and S.get('complete') is True,
     'training finished, loss curve written, best adapter intact and reproduces its logits after reload',
     'exit 11: re-run D2 (finalize only, no retraining); 8: reload check failed - stop and report')
from IPython.display import Image, display
display(Image(filename=str(RUN_DIR / 'loss_curve.png')))
''')

# ----------------------------------------------------------------------------------------------------- STAGE E
md("""
## Stage E — Export immediately (then verify the external copy)
Archives (no full model weights, caches or credentials; every file hashed in `ARCHIVE_MANIFEST.json`): `dd_evidence_*.zip` (smoke + baseline + training evidence, configs, source manifest), `dd_best_adapter_*.zip` (best LoRA adapter + tokenizer + summary), `dd_resume_checkpoints_*.zip`. They are written to `PERSIST/exports` and downloaded to your computer.
""")

code('''
# ===== E1. Export + download NOW (the external backup already holds checkpoints + best adapter) =====================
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
''')

code('''
# ===== E2. Verify the EXTERNAL copy restores on its own (into a scratch dir; nothing is overwritten) =================
if BACKUP_SPEC:
    probe = pathlib.Path('/content/backup_restore_probe')
    shutil.rmtree(probe, ignore_errors=True)
    rc = sh([PY, 'scripts/train.py', '--restore-backup', BACKUP_SPEC, '--run-name', SEL['run_name'], '--output-dir', str(probe)], check=False)
    gate(rc == 0, 'external backup restores: newest checkpoint + best adapter hash-verified')
    rcv = sh([PY, 'scripts/train.py', '--verify-checkpoints', str(probe / SEL['run_name'])], check=False)
    gate(rcv == 0, 'restored backup is resumable and intact')
    shutil.rmtree(probe, ignore_errors=True)
else:
    print('no external backup configured - only the downloaded archives protect this run')
''')

code('''
# ===== E3. RECOVERY from a downloaded archive (only if the external backup is unavailable) ==========================
# Fresh runtime: A0-A7, B1, R1-R2, B3, C6; set RESTORE_ZIP to the dd_resume_checkpoints_*.zip, run this cell, then D1.
RESTORE_ZIP = None
if RESTORE_ZIP:
    RUN_DIR = pathlib.Path('/content/train_runs') / SEL['run_name']
    rc = sh(CS + ['restore', '--zip', RESTORE_ZIP, '--dest', str(RUN_DIR)], check=False)
    gate(rc == 0, 'checkpoints restored and verified; now re-run D1 to resume / finalize')
else:
    print('Nothing to restore (RESTORE_ZIP is None).')
''')

md("""
### Final checklist (what this notebook proves — and what it does not)
After a full run you hold: the restored (or fresh) Phase 01B smoke evidence and environment lock, the validation + test baselines with their approval record, the trained adapter with its loss curve and reload check, a verified external backup and downloaded archives.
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
