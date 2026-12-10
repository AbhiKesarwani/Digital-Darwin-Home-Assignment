# PROGRESS

**Current phase:** Phase 01 — **01A and 01A corrections complete (user-approved on local evidence); Phase 01B = AWAITING COLAB EXECUTION by developer.** Phase 00 reviewed by user (Phase 01 requested). **Next:** 01C after Colab evidence; Phase 02 not approved.
**Today:** 2026-12-10. **Deadline:** 2026-12-12 22:00 IST (whole assignment).

## Phase 00 log (2026-12-10)

### Commands executed and observed results
| Command (summary) | Observed |
|---|---|
| list workspace (`Get-ChildItem -Recurse -Depth 2`) at `D:\DD B` | Only `Digital_Darwin_-_Home_Assignment_1.docx` (25,977 bytes). No code, no `section_b/`, no docs |
| `python --version` | Python 3.12.7 (anaconda) |
| `py -0p` | Python 3.13 and uv-managed CPython 3.12.13 listed. **No Python 3.11 found** |
| `uv python list --only-installed` | only 3.13.x entries seen in first lines (3.11 not observed) |
| `uv --version` | uv 0.11.20 (could provision 3.11 in Phase 01 — **not yet attempted/verified**) |
| `git --version` | git 2.52.0.windows.1 |
| `git rev-parse --is-inside-work-tree` | fatal: not a git repository (no parent repo either) |
| Extract text from the .docx (zipfile + regex → scratchpad) | 57 lines read; Sections A, B, C and submission read in full |
| Created `section_b/` docs, CLAUDE.md, .gitignore, .env.example, README.md, `data/` dir | Files exist (see report) |
| grep intent labels across docs | all 8 labels present in docs (see cross-check below) |

No ML packages installed, no models downloaded, no code implemented, nothing published, nothing modified outside `section_b/`.

### Findings
- Workspace root `D:\DD B` is the *overall assignment root*; all work placed in `D:\DD B\section_b\`. No `section_a/` exists yet.
- No Git repo exists. I did **not** run `git init` (repo-level decision: a single repo at `D:\DD B` containing `section_a/` and `section_b/` is the likely target for the GitHub link; user to decide).
- Local Python 3.11 is **not present** (RK-09). Phase 01 must provision it and test pinned requirements on it.
- GPU: not checked (nothing assumed). Colab/Kaggle T4 status to be verified in Phase 01.

### Assignment cross-check (source available: yes)
All checked items match the PRM: 8 intents, 3 sentiments, six fields, ≥1500/200/200, ≥100 manual rows, baseline-before-training, allowed model list (incl. ≤4B only with 4-bit QLoRA), fp16-on-T4, predict.py CLI, sdpa signature + 50-line limit + mask semantics, Q1–Q4, three metrics, 5 failure examples, Python 3.11, HF + GitHub, packaging rules.

Discrepancies / notes (PRM vs ASG):
1. PRM's example input/output (basmati rice, O7821) is **not** in the ASG; it is illustrative only.
2. ASG gives **no** metric definitions, no dedup/inspection format, no word on prompt fairness — defined by us (proposed) in EVALUATION_SPEC.
3. ASG says ZIP has `section_a/` and `section_b/` with a README each and `requirements.txt`/.env.example (location: "Add"; assumed per-section). PRM places both in `section_b/`. Compatible.
4. ASG says `answers.md` must "show working"; PRM adds extra verification (script-check) — additive.
5. PRM lists "Qwen3.5-0.8B/2B" as allowed — matches ASG; existence/loadability unverified (AMB-08).
6. PRM says GitHub publishing prohibited in Phase 00 → respected. Deadline is 2 days away; schedule risk flagged (RK-21).
7. ASG requires Python 3.11; local default is 3.12.7 (RK-09).

### Blockers / open items
- Python 3.11 local environment missing.
- GitHub repo / HF account names and developer real name unknown (U-02).
- Plan approval of AMB-01/AMB-03 etc. deferred to Phases 02/04.
- Genuine human review of ≥100 rows requires developer time (U-06).

### Next
Await user approval to start **Phase 01 — Model Selection & Environment Verification**.


## Phase 01A log (2026-12-10) — local implementation
Tracker: see `docs/IMPLEMENTATION_PLAN.md` ("PHASE 01 TASK TRACKER").

| Command (summary) | Observed |
|---|---|
| HF API `api/models/Qwen/Qwen3-1.7B`, `-0.6B`, `Qwen3.5-0.8B`, `Qwen3.5-2B` (curl) | shas, apache-2.0, ungated; 1.7B: 2,031,739,904 params (bf16), Qwen3ForCausalLM; Qwen3.5 → Qwen3_5ForConditionalGeneration |
| curl `config.json` for 1.7B / 0.6B | 1.7B: hidden 2048, 28 L, 16/8 heads, head 128, MLP 6144 (= assignment Q config). 0.6B: hidden 1024, MLP 3072 |
| curl `resolve/...` for tokenizer files | connection resets (network); switched to `huggingface_hub.snapshot_download` → OK (small files only, in scratchpad; no weights downloaded) |
| `uv python install 3.11`; `uv venv --python 3.11 .venv` | Python 3.11.15; venv works |
| `uv pip install torch transformers peft accelerate datasets huggingface_hub safetensors pyyaml pytest ruff nbformat` | torch 2.15.0 (CPU), transformers 5.27.0, peft 0.22.0, accelerate 1.16.0, datasets 5.2.0, huggingface-hub 2.6.0 … (docs/ENVIRONMENT.md) |
| tokenizer check script on pinned 1.7B tokenizer | EOS `<|im_end|>`=151645, pad `<|endoftext|>`=151643; non-thinking prompt ends `<think>\n\n</think>\n\n`; 1.64 tokens/word on diagnostic text |
| `gpu_smoke_test.py --debug-cpu-tiny` (tiny random 2-layer Qwen3, real tokenizer, CPU fp32) | OVERALL PASS: 5/5 stages; masking checks pass; PEFT count == module-derived == config-derived (32,768); LoRA-B zero at init; 28/28 adapter tensors changed; base unchanged; save/reload logits diff 0.0, identical greedy ids. **Logic validation only — says nothing about GPU/fp16/memory** |
| `pytest tests -q` | 6 passed |
| notebook JSON validate (nbformat) + `ast.parse` of 9 code cells | valid; 19 cells |
| `ruff check` | style-only findings (implicit string concat, subprocess check=); no functional errors; not cleaned |
| `git status` at `D:\DD B` | repo exists (branch main, remote origin, 1 commit by developer). New untracked: section_b/{notebooks,scripts,tests,requirements*.txt}; docs modified. **I did not commit or push** |

### Deviations / notes
- Native task tool unavailable → tracker lives in IMPLEMENTATION_PLAN.md (as the spec allows).
- 0.6B and Qwen3.5 full model cards not read in detail; Qwen3.5 not pursued.
- No weights downloaded (tokenizer/config only), per "do not download every candidate".
- Not done (by design, needs T4): items 01.10–01.15.

### Handover to developer (01B)
1. In VS Code: review, then commit & push `section_b/` to `origin main` (I have not done so).
2. Open `section_b/notebooks/phase01_gpu_verification.ipynb` in Colab (Upload or "Open from GitHub"), Runtime → T4 GPU, run all cells in order. If the repo is private, use `DRIVE_SRC` instead.
3. Send back: `artifacts/phase01/` zip (or the Drive folder `dd_sectionb/phase01`) incl. `smoke_test.log`, and any red errors.
4. If OOM: rerun cell 6 with `EXTRA='--micro-batch 1'`, then `EXTRA='--grad-ckpt'`. Do not edit code in Colab.


## Phase 01A corrections log (2026-12-10) — after independent static review
Tracker: IMPLEMENTATION_PLAN.md → "Phase 01A-CORR" (01A.C01–C12).

| Command | Observed |
|---|---|
| `.venv/Scripts/python.exe scripts/gpu_smoke_test.py --debug-cpu-tiny --model-id <tokenizer dir> --run-dir <tmp> --work-dir <tmp> --measure-steps 3 --warmup-steps 1 --max-len 256` (first run after patch) | **crashed in `compute_compliance`** (`KeyError: bf16_params_present`) — json stayed `overall:"incomplete"` (as designed); fixed (summary now includes the key) |
| same command, rerun | rc=0; OVERALL PASS; `technical_gpu_feasibility(natural)=False`, `assignment_compliance=incomplete`, failed=['real_gpu_run_not_debug','gpu_is_t4'], unresolved=['model_revision_verified'] (correct: debug run); base-frozen check 11/11 resolved incl. `…q_proj.base_layer.weight`; tokenizer reload ok; run dir contains environment/gpu_info/model_metadata/smoke_test.json/.log |
| rerun with `--run-dir` pointing at the used dir | rc=3, refused, existing files untouched |
| `pytest tests -q` | 17 passed (6 original + 11 regression tests) |
| nbformat validate + `ast.parse` of notebook code cells | valid, 10 code cells, no `!`/magics left |
| `ruff check scripts tests --select F,E9` | All checks passed |

Changes of note: artifacts now land in `artifacts/phase01/runs/<RUN_ID>/` (one dir per run/retry) rather than flat `artifacts/phase01/`; `pip_freeze_colab.txt`, `console_output.txt`, `exit_code.json`, `git_commit.txt` are written into the same run dir. In 01C the chosen evidence will be promoted/referenced from the flat spec paths.
Not changed: architecture, candidate pins, CLAUDE.md (no persistent-instruction change needed).
Limits: the OOM/partial path, Hub revision call and bf16 report on real hardware are unit-tested only; they are exercised for real in 01B.


## Phase 01B preparation log (2026-12-10)
| Check | Observed |
|---|---|
| `git status --short` | clean (developer had already committed `3ffeb4d` "GPU verification" containing the corrections) |
| `git rev-parse HEAD origin/main` after `git fetch` | both `3ffeb4d0da6187265368f074d9aaef7bb58c7425`; `git ls-remote origin main` identical |
| Repo / raw notebook anonymous HTTP | `github.com/AbhiKesarwani/Digital-Darwin-Home-Assignment` 200; raw `section_b/notebooks/phase01_gpu_verification.ipynb` 200 and contains the corrected `Popen`/`--run-dir` cells => repo is public and Colab can clone it |
| Tracked-file audit (`git ls-files`, 20 files) | no `.venv`, weights, `.env`, zips, artifacts; secret-pattern `git grep` found nothing |
| Note | the assignment .docx is tracked at `section_b/Digital_Darwin_-_Home_Assignment_1.docx` (harmless; remember when building the final ZIP) |

Status: 01.10–01.15 remain **PENDING** (no T4 evidence yet). 01.18 PENDING. Nothing GPU-dependent is marked VERIFIED.
