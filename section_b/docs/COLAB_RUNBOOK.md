# COLAB RUNBOOK — `notebooks/master_gpu_execution.ipynb`

Status: **prepared and locally tested only. Nothing in this file has been executed on Colab or a T4.** Every GPU-dependent claim below is a plan, not evidence (Phase 01B/01C, 04.14/04.15 and 05.17 remain PENDING/DEFERRED until you run it and the evidence is reviewed).

## 0. Before you open Colab (on your PC, in `section_b`)
1. Commit everything you want to run (the ZIP records the commit and whether the tree was dirty).
2. Build the snapshot: `python scripts/make_source_zip.py --require-clean` → `dist/dd_sectionb_source_<commit8>.zip`.
   It prints **`zip_sha256`** and the **git commit** — copy both. The build refuses on credential-like content or files > 25 MiB and silently leaves out `.venv`, caches, weights/checkpoints, `.env`, keys, generated `artifacts/`, `*.docx`.
3. Open `notebooks/master_gpu_execution.ipynb` in Colab (File → Upload notebook). Runtime → Change runtime type → **T4 GPU**.
4. (Optional) add a Colab secret `HF_TOKEN` (notebook access on). Both models are public, so it is not required; it is never printed.

GitHub import (`SOURCE_MODE = 'github'`) only works for commits that are actually pushed. Phase 04/05 commits are currently **local only** (GitHub sync deferred), so use the ZIP. The notebook never retries credentials.

## 1. Cell-by-cell
| Cell | What it does | Pass criterion (printed as `GATE PASSED`) | If it fails |
|---|---|---|---|
| **A0** settings | variables only. Defaults: ZIP source, profile `2x8`, storage `auto`, nothing approved, non-T4/non-3.11 disabled | — | paste `EXPECTED_ZIP_SHA256` from step 0.2 |
| **A1** detect | `nvidia-smi`, system Python, defines `sh()`/`gate()` | a GPU is attached and is a T4 | wrong runtime type → switch to T4 and re-run from A1 |
| **A2** storage | mounts Drive (retry with `force_remount`), else local `/content/dd_persist` with a loud TEMPORARY warning | `PERSIST` created | Drive options in §3.2 |
| **A3** source | upload ZIP (or pinned GitHub commit), extract fresh to `/content/section_b`, run `verify-source` | ZIP sha256 matches (if given), every file matches `SOURCE_MANIFEST.json`, clean tree (unless allowed), **all 18 frozen-dataset SHA-256 match** | rebuild + re-upload the ZIP; never edit files on Colab |
| **A4** Python 3.11 | creates `/content/venv311` with 3.11 via **uv** → else **apt/deadsnakes** → else tells you about Option C | interpreter `PY` is 3.11 | §3.1 |
| **A5** install | `uv pip install torch` (+ optional `TORCH_INDEX_URL`), then `requirements.txt` (pinned), into the venv | imports print versions | §3.3 |
| **A6** GATE A | `gpu-check` = real CUDA ops in the venv (fp16 matmul, autocast + GradScaler step, T4 capability 7.5, sm_75 kernels); `train.py --check-config` (config, hashes, no leakage); storage round-trip | all pass | §3.3 |
| **B1** profile | `make-config` writes `configs/selected/{training,baseline}.yaml` for `PROFILE` (paths point into `PERSIST`) | config validates | `0.6b` refused unless `APPROVED_QWEN3_0_6B = True` |
| **B2** smoke test | `scripts/gpu_smoke_test.py` with the **selected** shape: fp16, max length 768, micro-batch × accumulation, pinned revision | exit 0 (1 = failed stage, 2 = partial) | §3.4 |
| **B3** GATE B | `check-smoke`: overall `pass`, assignment compliance `full`, and evidence equals the training config (micro-batch, accumulation, checkpointing, LoRA, max length ≥ 768). Prints memory, finite loss/grads, parameter counts, adapter-reload result, throughput | all true | §3.4 |
| **B4** 01C freeze | `freeze-env`: `pip_freeze_colab.txt`, `environment_lock.json`; every `==` pin in `requirements.txt` must equal the installed version | `ok` | a mismatch is recorded, not patched: decide in a reviewed commit |
| **C1** pilot | 16 validation records into `baseline_pilot/` + report | runs | §3.5 |
| **C2** validation | all 240 validation records (resumable) | 240 records, none dropped | re-run after disconnect; settings changed mid-run ⇒ refused by design |
| **C3** report | JSON validity (raw, strict), schema validity, strict field-F1/exact match, **truncation rate, EOS completion, inference speed**, per-language | read it | raise `max_new_tokens` if truncation > 0 |
| **C4** approval | **you** set `APPROVE_INFERENCE_SETTINGS = True` (and `ACCEPT_TRUNCATION` only knowingly). Writes `baseline/inference_approval.json` (settings fingerprint + validation snapshot) | file written | refused for partial runs, generation errors, or truncation without acceptance |
| **C5** test baseline | 240 frozen test records, **once**; refused (exit 2/4) unless the approval matches model, dtype, prompt hash and generation settings; logged in `test_run_log.jsonl` | 240 records | never change settings after seeing test numbers |
| **C6** GATE C | GPU memory free (`gpu-idle`), then all production gates incl. complete baseline for the same model/dataset/prompt | `passed: true` | restart the session if GPU memory is held, then continue from B1 |
| **D1** train | `scripts/train.py` (3 epochs, effective batch 16, 1,600 train / 240 validation). Resumes automatically (verifying checkpoints first). Early log lines give s/step, ETA and a `[projection]` at step 5 | exit 0 | §3.6 |
| **D2** GATE D | finished, best adapter intact, reload reproduces logits, loss curve shown | true | §3.6 |
| **E1** verify | re-hash every checkpoint and the best adapter | exit 0 | restore from an archive (E3) |
| **E2** export | three archives (evidence / best adapter / resume checkpoints) to `PERSIST/exports` and browser download | archives built | — |
| **E3** restore | on a new runtime: `RESTORE_ZIP = ...` then re-run D1 | restored + verified | — |

Run order after a **disconnect**: A0 → A1 → A2 → A3 → A4 → A5 → A6 → B1 (same `PROFILE`), then jump to the stage you were in (C2, C5 and D1 resume; B2 is only re-run if no smoke evidence survived on `PERSIST`, otherwise set `SMOKE_DIR` to the surviving run folder before D1).

## 2. What is evidence and what is not
* GPU evidence = files under `PERSIST/phase01/runs/<run>/` (smoke test) and `PERSIST/training/<run>/` produced **by Colab**. The notebook never writes any status to the repo docs; after a run you review the archives locally and only then update 01.10–01.15, 04.14/04.15, 05.17.
* The smoke test's *natural-length* timing uses its short diagnostic prompt, so it understates real step time; trust the training log's ETA (step 1–5) and the max-length (2×768) timing as an upper bound.
* Strict metrics are the baseline headline (EVALUATION_SPEC §10).

## 3. Recovery
### 3.1 Python 3.11 is unavailable (Colab runs 3.13)
1. Default (`PY311_METHOD='auto'`): `pip install uv` then `uv venv --python 3.11 /content/venv311` (downloads a standalone CPython; needs internet).
2. Fails → `PY311_METHOD = 'deadsnakes'` (adds the deadsnakes PPA, installs `python3.11` + `python3.11-venv`).
3. Both fail → **Option C**: `ALLOW_NON_311 = True`. The run continues on Colab's Python but the smoke test records `python_is_3_11 = False`, `assignment_compliance` stays `incomplete`, and `check-smoke` (gate B) **will refuse** it. This is a diagnostic path only; report the deviation in the README instead of hiding it.
Never mix interpreters: every command in the notebook uses `PY`.

### 3.2 Google Drive will not mount
Re-run A2 (it retries once with `force_remount`) → Runtime → Disconnect and delete runtime → use the same Google account in the browser → mount manually in a scratch cell (`drive.mount('/content/drive', force_remount=True)`) → or set `STORAGE = 'local'`. **Local storage is temporary**: run E2 after every stage and keep the downloaded archives; resume later with E3.

### 3.3 Dependency / CUDA failures
* `gpu-check` says CPU-only or no `sm_75`: set `TORCH_INDEX_URL` (e.g. a CUDA wheel index) and re-run A5–A6; torch is deliberately unpinned until Phase 01C records the working version.
* A pin cannot be installed: stop. Record the error text; do not loosen `requirements.txt` on Colab (decide locally, Phase 01C).
* `uv` cannot reach the network: restart the runtime and re-run A4–A5.

### 3.4 Smoke test failures
| Symptom | Action |
|---|---|
| OOM / exit 2 (max-length shape unproven) | `PROFILE = '1x16'` → B1, B2, B3. Still OOM → `'1x16_gc'`. Each profile needs its **own** smoke run (the gate compares micro-batch, accumulation, gradient checkpointing). |
| Only `0.6b` fits | Needs your explicit decision: `APPROVED_QWEN3_0_6B = True`, `PROFILE = '0.6b'`; it also changes the baseline model (baseline must be re-run for it). |
| `model_revision_verified` unresolved | Hub API unreachable: retry; do not bypass. |
| non-finite loss/grad, adapter reload mismatch | stop; keep `smoke_test.json` and `smoke_test.log`; report. |

### 3.5 Baseline problems
Truncation > 0 → raise `generation.max_new_tokens` in `configs/selected/baseline.yaml` and use a new `PERSIST` subfolder (or delete `baseline/validation`). OOM in generation → lower `generation.batch_size` (settings stay provisional until C4 approval). Settings are fixed from C4 on; the test run cannot be generated otherwise.

### 3.6 Training problems / runtime disconnection
* **Disconnect during D1**: re-run A0–A6, B1 (same profile), set `SMOKE_DIR` to the surviving smoke run if B2 is skipped, then D1: it verifies checkpoints, picks the newest **intact** one, quarantines corrupt copies to `checkpoints/rejected/`, and refuses (exit 7) if the config/data/prompt/tokenizer fingerprint changed.
* **New runtime, only archives available**: A0–A6, B1, E3 with `dd_resume_checkpoints_*.zip`, then D1.
* **OOM mid-training**: lower the shape (`1x16`, then `1x16_gc`) — this requires a new smoke run and a **new run directory** (the fingerprint refuses resuming across shapes).
* **Exit 5**: a production gate refused; read the printed gate block. **Exit 7**: training aborted (non-finite loss, repeated skipped steps, fingerprint/best-adapter inconsistency). **Exit 8**: reload check failed.
* Time budget: the first log lines and `[projection]` give the real estimate; decide about the 0.6B fallback only on that number.

## 4. After the run (local, not automatic)
Download the archives → verify (`python scripts/train.py --verify-checkpoints <run dir>` on an extracted copy) → review the smoke/baseline/training numbers → update docs (statuses VERIFIED only with this evidence) → commit evidence (JSON/PNG/logs; **never** weights or checkpoints) → Phase 07.

## 5. Applying a source patch to a live runtime (Phase 01B fix, no restart, no weight download)
Build locally: `python scripts/make_source_zip.py --require-clean --patch-from dist/dd_sectionb_source_<base8>.zip` → `dist/dd_sectionb_patch_<base8>_to_<target8>.zip` (prints `patch_zip_sha256`, base and target commits). On Colab, in the **same** runtime (A0–A6 already ran, `REPO`, `PY`, `CS`, `PERSIST` defined), add a scratch cell:

```python
from google.colab import files
import zipfile, subprocess, sys, pathlib
BASE, TARGET, PATCH_SHA = '<base 40-hex>', '<target 40-hex>', '<patch_zip_sha256>'
up = files.upload(); PATCH = pathlib.Path('/content/' + next(iter(up)))
tool = pathlib.Path('/content/patch_tool'); tool.mkdir(exist_ok=True)
zipfile.ZipFile(PATCH).extract('apply_source_patch.py', tool)
rc = subprocess.run([sys.executable, '-I', str(tool / 'apply_source_patch.py'), '--patch', str(PATCH), '--root', str(REPO),
                     '--expect-base', BASE, '--expect-target', TARGET, '--expect-zip-sha256', PATCH_SHA]).returncode
assert rc == 0, 'patch refused - nothing was changed; see JSON above'
rc = subprocess.run([sys.executable, 'scripts/colab_support.py', 'verify-source', '--root', str(REPO), '--expect-commit', TARGET]).returncode
assert rc == 0, 'patched tree does not verify'
print('patched source identity:', TARGET)
```
Then re-run **B1 → B2 → B3 → B4** (B2 writes a new run directory; the failed run stays untouched). The model weights stay in the runtime's Hugging Face cache, so nothing is downloaded again. If the apply step refuses (snapshot is not the base), upload the full source ZIP of the target commit, set `EXPECTED_ZIP_SHA256`, and re-run A3 then B1–B4 instead (A4–A6 are not needed if the venv still exists).
