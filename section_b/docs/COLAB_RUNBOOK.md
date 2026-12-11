# COLAB RUNBOOK — `notebooks/master_gpu_execution.ipynb` (Phase 06 recovery edition)

**What is verified (real T4 evidence, archived):** Phase 01B smoke test at 2×768 (run `20261210T203816Z`, compliance full),
Phase 01C environment lock, Phase 04 validation + test baseline with approval.
**What is NOT done:** a trained adapter. The first production run reached 300/300 optimizer steps but crashed in
loss-curve plotting and the temporary runtime was then lost (Phase 06 recovery, IMPLEMENTATION_PLAN.md). Everything about
the new run below is a plan until you execute it.

## 0. On your PC, before Colab
1. `python scripts/make_source_zip.py --require-clean` → `dist/dd_sectionb_source_<commit8>.zip`; copy the printed `zip_sha256`.
2. Have the two evidence archives at hand (they are git-ignored; readable copies are committed under `artifacts/`):

| Archive | SHA-256 |
|---|---|
| `artifacts/phase01/phase01_verified_evidence.zip` | `894eb0a23d0f0d182df72ba6743f8dc821c09a8cd005bc12f6a2e4cedc37ad7b` |
| `artifacts/baseline/phase04_baseline_evidence.zip` | `de5b7e02bab3316351719a668e6081044d9a7ea6fd9e5364e113e44caf0dc5ea` |

3. Decide the external backup (training refuses to run without one):
   * **Google Drive** (default, `BACKUP = 'drive'`): at least 3 GiB free in My Drive (checked in A6/A7).
   * **Private Hugging Face repo** (`BACKUP = 'hf'`): create a **private** model repo, create a **write** token, add it in
     Colab as the secret `HF_TOKEN` (key icon, notebook access ON). The token is never printed or written to disk by the notebook.
4. Colab: upload the notebook, Runtime → Change runtime type → **T4 GPU**.

## 1. Cell by cell
| Cell | Action | Pass criterion | If it fails |
|---|---|---|---|
| **A0** | set `EXPECTED_ZIP_SHA256`; `BACKUP` (+ `HF_BACKUP_REPO` for hf). Leave `ALLOW_TEMPORARY_STORAGE = False` | — | — |
| **A1** | GPU / driver / Python detection; defines `sh()` (children run unbuffered, `MPLBACKEND=Agg`) | T4 attached | switch runtime type |
| **A2** | mounts Drive (2 attempts) or selects the HF repo | `external storage selected` | §3.1 (credential propagation) |
| **A3** | upload source ZIP, extract, `verify-source` | ZIP hash, every file, 18 dataset hashes | rebuild + re-upload |
| **A4** | Python 3.11 venv (uv → deadsnakes → Option C) | `PY` is 3.11 | §3.2 |
| **A5** | `requirements.txt` = T4-verified lock (torch 2.15.0, transformers 5.27.0, peft 0.22.0, …) | imports print versions | §3.2 |
| **A6** | real CUDA ops on sm_75; config/data/leakage check; storage check | all pass | §3.2 |
| **A7** | **external backup write → read-back → hash** (HF: repo must be private) | `external backup storage verified` | §3.1 |
| **B1** | profile `2x8` → `configs/selected/` | config validates | — |
| **R1** | upload the two evidence ZIPs; `restore-evidence` checks hash, CRCs, paths, required files; never overwrites different evidence | both restored | wrong file / corrupted download → re-copy the original |
| **R2** | `check-compat`: same Python minor + identical locked versions + production smoke gate + baseline gate + approval/settings match | prints `REUSE_SMOKE` / `REUSE_BASELINE` | a False value makes the matching cells below run fresh (expected only if versions differ) |
| **B2** | smoke test — **skipped** when `REUSE_SMOKE` | — | — |
| **B3** | GATE B on the (reused or new) smoke evidence | full pass for 2x8 | §3.3 |
| **B4** | records this runtime's environment in a new `phase01_runtime_*` folder | pins match | stop; do not edit pins on Colab |
| **C1–C5** | baseline — **skipped** when `REUSE_BASELINE` (the test split is NOT run again) | — | if they run: approve in C4 from validation only |
| **C6** | GPU idle + all production gates | `passed: true` | restart session, continue from B1 |
| **D1** | restores the newest verified backup if the local run dir is missing, then `train.py --backup …` (resumes automatically) | exit 0 | exit codes below |
| **D2** | only if D1 returned **11**: `--finalize-only` (loss curve + reload check; **no optimizer step**) | exit 0 | §3.4 |
| **D3** | GATE D: `complete` = finished + loss curve + intact best adapter + reload check; shows the curve | true | §3.4 |
| **E1** | export 3 archives to `PERSIST/exports` and download them **immediately** | built | — |
| **E2** | restores the external backup into a scratch dir and verifies it (proves recoverability) | intact | §3.1 |
| **E3** | only for recovery from a downloaded checkpoint archive | — | — |

`train.py` exit codes: 0 complete · 5 production gate refused (or no external backup) · 6 revision · 7 training aborted ·
8 reload check failed · 10 external backup failed/unusable · 11 optimization finished, finalization incomplete (run D2).

## 2. Live progress (what you should see in D1)
`[init]` milestones (gates, backup verified, tokenizing, model loading, LoRA attached) within ~1–2 min; then
`step 1/300`, `step 2/300`, `step 5/300` + a `[projection]` line, then every 10 steps: loss, LR, grad norm, s/step, ETA,
peak GPU memory. `[eval]` every 25 steps (12 times), `[ckpt] step-000025 saved + verified`, `[best] adapter saved`,
`[backup] … verified (n files, s)`. Machine-readable: `train_log.jsonl` (per step), `progress.json`, `backup_log.jsonl`.
If nothing appears for more than ~2 minutes after `[init] … loading base model`, the process is stuck — not buffered.

### Time estimate (from the observed run, not a measurement of the new one)
300 optimizer steps × 6.3–6.8 s ≈ **32–34 min**, plus 12 validation passes, 12 checkpoint saves with external backup
(~0.2 GiB each; seconds on Drive, tens of seconds on HF), model loading ~1–2 min and finalization (loss curve + second
model load for the reload check) ~2 min ⇒ **≈ 45–60 min for D1–D3**. Setup A–C6 with reuse: ≈ 10–15 min (venv + install +
model download). Budget **~1.5 h** of T4 time.

## 3. Recovery
### 3.1 External storage
* `credential propagation was unsuccessful` (Drive): Runtime → Disconnect and delete runtime; reopen the notebook with the
  **same** Google account that owns the Drive; allow third-party cookies for `colab.research.google.com`; run A0–A2 and accept
  every consent dialog. Alternatively mount via the file-browser "Mount Drive" button and re-run A2.
* Still failing → use the private HF repo (`BACKUP = 'hf'`), see §0.3.
* `ALLOW_TEMPORARY_STORAGE = True` exists only as an explicit, recorded decision; a reset then loses everything again.
* D1 exit 10 during training: the local run dir is intact. Fix storage (re-run A2/A7), then re-run D1 (it resumes).
* Partial uploads are never used: Drive copies are staged as `.partial-*` and verified before the rename; HF uploads are
  single atomic commits verified file by file afterwards; restore skips any copy whose hashes do not match.

### 3.2 Python / dependencies
uv fails → `PY311_METHOD = 'deadsnakes'`; both fail → Option C (non-compliant; gate B refuses). CPU-only torch or no sm_75 →
`TORCH_INDEX_URL` (CUDA wheel index) and re-run A5/A6. If R2 reports package mismatches, do not reuse evidence across
versions: either install the locked versions, or let B2/C1–C5 regenerate the evidence (test baseline exactly once).

### 3.3 OOM / smoke failures
`1x16` → `1x16_gc` (each needs its own smoke run; reuse is then refused automatically because the shape differs) → `0.6b`
only with `APPROVED_QWEN3_0_6B = True`. Peak at 2×768 on the T4 was 11.8 GiB (smoke) / 9.86 GiB (training), so 2x8 is expected to fit.

### 3.4 Finalization problems
* Exit 11: optimization is complete and saved (checkpoint + best adapter, both backed up). Run D2 — it never trains.
* Exit 8: the reload check failed — stop and report; do not retrain blindly.
* Runtime lost after training: A0–A7, B1, R1, R2, B3, C6, then D1: it restores from the backup; a finished checkpoint is
  finalized without optimization.

## 4. After the run
Download the archives; locally `python scripts/train.py --verify-checkpoints <extracted run dir>`; review loss curve, best
step (selected by validation loss), reload check; then update the docs (05.17 / R.13) with the real numbers and commit the
evidence (JSON/PNG/logs — **never** weights). Phase 07 (fine-tuned evaluation) starts only after your approval.
