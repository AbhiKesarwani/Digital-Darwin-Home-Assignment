# IMPLEMENTATION PLAN (13 phases, 00–12)

Rule: phases do **not** advance automatically. Each ends at a **gate**: the user reviews the evidence and approves the next phase.
Deadline: **2026-12-12 22:00 IST** (today at Phase 00 is 2026-12-10, ~2 days). Section A and C are out of scope here but share the same deadline, so the schedule below is aggressive; see RK-21 and "Compression options" at the end.

Dependency graph: 00 → 01 → 02 → 03 → 04 → 05 → 06 → 07 → 11 → 12. Phase 08 needs 01 (+ a trained/adapter format from 05/06 for full testing). Phases 09 and 10 are independent of everything and can be parallelized **only with explicit approval**.

| Phase | Name | Depends on |
|---|---|---|
| 00 | Requirement engineering & init | — |
| 01 | Model selection & environment verification | 00 |
| 02 | Dataset specification | 00 (informed by 01 token stats) |
| 03 | Dataset generation & QA | 02 |
| 04 | Base-model benchmarking | 01, 03 (frozen data), eval code |
| 05 | Fine-tuning pipeline | 01, 03 |
| 06 | GPU fine-tuning | 04, 05 |
| 07 | Evaluation & error analysis | 06 |
| 08 | Prediction CLI | 01 (finalized at 06/07) |
| 09 | Attention (`scratch.py`) | 00 |
| 10 | Math answers | 00 |
| 11 | Publication & documentation | 07, 08, 09, 10 |
| 12 | Final independent audit | 11 |

---
## PHASE 01 TASK TRACKER (live; native task tool unavailable, so tracked here)
Statuses: PENDING / IN_PROGRESS / IMPLEMENTED / VERIFIED / BLOCKED / DEFERRED / NOT_REQUIRED. "VERIFIED" = observed with evidence; GPU items stay PENDING until Colab evidence is received. Nothing here is user-approved yet.
Subphase: **01A + 01A corrections done (local, approved); 01B (Colab T4 run) AWAITING COLAB EXECUTION by developer — pushed commit recorded in PROGRESS.md.**

| ID | Task | Status | Work / evidence | Files | Next / blocker |
|---|---|---|---|---|---|
| 01.01 | Review Phase 00 + context | VERIFIED | Phase 00 docs re-checked. Change since Phase 00: developer created git repo at `D:\DD B` (branch main, remote GitHub, commit "Phase 0…"). `git status` showed only new Phase 01 files untracked | — | — |
| 01.02 | Verify repos, licences, revisions | VERIFIED | HF API: 1.7B `70d244cc…`, 0.6B `c1899de2…`, both Apache-2.0, ungated; Qwen3.5-0.8B/2B exist (Apache-2.0, multimodal wrapper arch) | docs/MODEL_SELECTION.md | 0.6B model card not read in detail (same family) |
| 01.03 | Compare candidates, selection criteria | IMPLEMENTED | Provisional recommendation Qwen3-1.7B FP16 LoRA; fallback 0.6B | docs/MODEL_SELECTION.md | Needs GPU evidence + user approval |
| 01.04 | Local Python 3.11 + venv | VERIFIED | `uv python install 3.11` → 3.11.15; `.venv/Scripts/python.exe --version` = 3.11.15 | docs/ENVIRONMENT.md | — |
| 01.05 | Research dependency versions | IMPLEMENTED | Candidate pins resolved & imported locally on 3.11; metadata constraints recorded | requirements.txt, requirements-dev.txt, docs/ENVIRONMENT.md | Runtime verification on Colab (01B) |
| 01.06 | Tokenizer / chat template / non-thinking | IMPLEMENTED | Local: tokenizer files at pinned commit; `enable_thinking=False` prompt ends with empty think block; EOS/pad ids; boundary-consistency + masking checks (script, also on CPU-tiny). Model *generation* in non-thinking mode not yet observed | MODEL_SELECTION §3, scripts/gpu_smoke_test.py | Real-model generation check in 01B |
| 01.07 | Architecture + LoRA target modules | IMPLEMENTED | Config dims from pinned `config.json`; script asserts module presence/dims and compares PEFT count vs module-derived vs config-derived (17,432,576 expected for r=16). Verified only on tiny random Qwen3 locally | scripts/gpu_smoke_test.py | Real-model confirmation in 01B |
| 01.08 | GPU smoke-test script | IMPLEMENTED (corrected, see 01A.C01–C12) | `scripts/gpu_smoke_test.py`; CPU-tiny debug run: all 5 stages pass (env, tokenizer, model_lora, train, persistence); pytest 6 passed | scripts/gpu_smoke_test.py, tests/test_smoke_helpers.py | Not GPU-validated |
| 01.09 | Colab notebook | IMPLEMENTED | 19 cells, valid nbformat 4, code cells parse; default REPO_URL = developer repo | notebooks/phase01_gpu_verification.ipynb | Requires push of this work to GitHub first |
| 01.10 | T4 environment verification | PENDING | awaiting Colab run | artifacts/phase01/{gpu_info,environment}.json | Developer |
| 01.11 | FP16 LoRA training smoke test | PENDING | awaiting Colab run | artifacts/phase01/smoke_test.json | Developer |
| 01.12 | Memory/throughput/duration | PENDING | awaiting Colab run | same | Developer |
| 01.13 | Adapter save/reload/inference | PENDING | awaiting Colab run | same | Developer |
| 01.14 | QLoRA / fallback if needed | PENDING | decided only after 01.11–01.12 | — | — |
| 01.15 | Finalize verified pins | PENDING | needs Colab freeze | requirements.txt | 01C |
| 01.16 | Model + method recommendation | IMPLEMENTED (provisional) | MODEL_SELECTION §6 | docs/MODEL_SELECTION.md | Finalize in 01C |
| 01.17 | Update plan/progress/traceability | IMPLEMENTED | this file, PROGRESS, DECISIONS, REQUIREMENTS, RISK_REGISTER, CLAUDE.md | docs/* | Update again after 01B |
| 01.18 | Acceptance review + approval | PENDING | after 01B/01C | — | User |

### Phase 01A-CORR — pre-Colab corrections (from independent static review)
| ID | Correction | Status | Evidence / files | Next |
|---|---|---|---|---|
| 01A.C01 | Notebook pip install fails loudly, uses active interpreter | IMPLEMENTED (locally verified by test) | notebook pip cell: `subprocess.run([sys.executable,'-m','pip',…])`, raises on returncode≠0; test_notebook_corrections | Colab run (01B) |
| 01A.C02 | Capture subprocess exit code; preserve/export failure evidence; no stale results shown | IMPLEMENTED (locally verified by test) | run cell uses Popen, captures `RC`, writes `console_output.txt`, `exit_code.json`; results cell asserts `run_id==RUN_ID`; export cell unconditional; final cell `assert RC==0`; script writes `overall:'incomplete'` at start; exit codes 0/1/2/3 | Colab run (01B) |
| 01A.C03 | Separate natural-length vs max-len feasibility; worst-case OOM never reported as success; verify finite loss/grads/optimizer steps for worst case | IMPLEMENTED (CPU-logic verified; OOM path unit-tested only) | separate `verdict_natural` / `verdict_max_len_config` via `config_verdict` (OOM, nonfinite loss/grad, zero applied optimizer steps ⇒ fail); max-len failure ⇒ stage `partial`, overall `partial`, exit 2; test_config_verdict_* | Colab run (01B) |
| 01A.C04 | Fix frozen-base verification after PEFT renaming; no vacuous success | IMPLEMENTED (locally verified) | `snapshot_base_params`/`resolve_wrapped_name`/`verify_base_frozen` resolve `…q_proj.base_layer.weight`; fails on missing/changed/unfrozen/empty. CPU run: 11/11 sampled base tensors resolved (old logic would have matched only a few); 3 regression tests on tiny PEFT model | Colab run (01B) |
| 01A.C05 | token_boundary_consistent in tokenizer/masking acceptance | IMPLEMENTED (locally verified) | `token_boundary_consistent` added to `verify_masking.passed`; test | Colab run (01B) |
| 01A.C06 | Unique per-run artifact directories; never overwrite failure evidence | IMPLEMENTED (locally verified) | per-run dir `<out>/runs/<UTC>_<model>_mb<N>[_gc]` or explicit `--run-dir`; non-empty dir ⇒ refuse (rc 3, evidence untouched); notebook run id unique per execution; export to `…/runs/<RUN_ID>` | Colab run (01B) |
| 01A.C07 | Separate technical GPU feasibility from assignment compliance; flag Python mismatch | IMPLEMENTED (locally verified) | `compliance` block: `technical_gpu_feasibility_natural_length` vs `assignment_compliance` ('full' only if every check True; else 'incomplete' + failed/unresolved lists); explicit `python_version_mismatch` message; test_compliance_* | Colab run (01B) |
| 01A.C08 | Notebook: REPO_URL must be empty when DRIVE_SRC used | IMPLEMENTED (locally verified) | notebook raises if both REPO_URL and DRIVE_SRC set; markdown states REPO_URL must be '' | Colab run (01B) |
| 01A.C09 | Record native vs emulated BF16 support (FP16 only still used) | IMPLEMENTED (unit-tested with fake torch) | `bf16_native_hardware_capability_ge_8_0`, `bf16_supported_including_emulation`, `bf16_supported_excluding_emulation` (falls back with note on old torch); FP16 only still used | Colab run (01B) |
| 01A.C10 | Verify requested vs resolved model revision | IMPLEMENTED (unit-tested; Hub call PENDING-GPU run) | `revision_check` compares requested vs Hub sha vs loaded `config._commit_hash`; mismatch ⇒ stage fails; unverifiable ⇒ `ok: null` ⇒ compliance 'unresolved' | Colab run (01B) |
| 01A.C11 | Adapter reload validates saved tokenizer config | IMPLEMENTED (locally verified) | reload via `AutoTokenizer.from_pretrained(adapter_dir)`; `compare_tokenizers` (eos/pad/vocab/template/padding side/identical training examples); required for persistence pass; adapter_config base/revision recorded | Colab run (01B) |
| 01A.C12 | Regression tests; rerun CPU smoke, pytest, notebook syntax checks | VERIFIED (local) | `pytest tests -q` → 17 passed; CPU smoke (`--debug-cpu-tiny`) rc=0 OVERALL PASS; notebook nbformat-valid, 10 code cells parse; `ruff --select F,E9` clean | Colab run (01B) |

---
### Phase 00 — Requirement Engineering & Initialization
- **Tasks:** inspect workspace; read assignment; write docs (CLAUDE, REQUIREMENTS, PLAN, ARCHITECTURE, DECISIONS, DATASET_SPEC, EVALUATION_SPEC, RISK_REGISTER, PROGRESS); .gitignore, .env.example, README stub.
- **Deliverables:** the above files under `section_b/`.
- **Acceptance:** PROMPT §19 criteria met; no implementation.
- **Gate:** user reviews Phase 00 report; approves Phase 01.

### Phase 01 — Model Selection & Environment Verification
- **Tasks:** verify candidate repos/licences/revisions (Qwen3-1.7B primary, Qwen3-0.6B fallback; confirm Qwen3.5 existence only if cheap); tokenizer/chat-template/thinking-mode behaviour; obtain Python 3.11 locally (e.g. `uv python install 3.11` — verify); on a real T4: record Python/torch/transformers/peft/trl/bitsandbytes versions; fp16 smoke test of LoRA forward/backward; measure peak memory, tokens/sec; check target-module names; decide FP16 LoRA vs QLoRA with measurements.
- **Deliverables:** `DECISIONS.md` update (model + method), verified version list (candidate `requirements.txt`), smoke-test log in `docs/` or `artifacts/`.
- **Acceptance:** selected model is on allowed list; a real T4 forward+backward+save+reload run succeeded; versions recorded from actual `pip freeze`; fp16 (not bf16) confirmed.
- **Gate:** user approves model/method/versions.

### Phase 02 — Dataset Specification
- **Tasks:** resolve AMB-01; full annotation guide (multi-intent, multiple amounts/products/IDs/cities, mixed/implicit sentiment, normalization, Hinglish word count); scenario schema and distributions; family→split isolation; Claude Web prompt templates; validator rules; human-inspection procedure.
- **Deliverables:** finalized `DATASET_SPEC.md`, prompt templates, validator spec.
- **Acceptance:** every rule unambiguous enough that two annotators agree; distributions sum to targets; leakage plan defined.
- **Gate:** user approves spec.

### Phase 03 — Dataset Generation & QA
- **Tasks:** `generate_scenarios.py` (programmatic, seeded); user runs Claude Web generation in batches; ingest to `data/raw/`; `validate_dataset.py`; dedup (exact/normalized/near-dup via RapidFuzz); leakage checks; `analyze_dataset.py`; reject/repair; **developer manually inspects ≥100 rows** (logged in `data/audit/`); `freeze_dataset.py` with SHA-256 hashes.
- **Deliverables:** `data/{train,validation,test}.jsonl`, `data/scenarios/`, `data/audit/` (reports, hashes, inspection log).
- **Acceptance:** ≥1,500/200/200 (target 1600/240/240); zero validator errors; zero cross-split dup/leakage; 8 intents balanced; word counts 30–120; ≥100 human-inspected rows logged by the developer; hashes recorded.
- **Gate:** user approves dataset freeze. Test set frozen thereafter.

### Phase 04 — Base-Model Benchmarking
- **Tasks:** implement `src/{schema,prompts,parsing,model_loader,generation}.py`, `evaluation/metrics.py`, `scripts/evaluate.py` (with tests); run original model on frozen test (and validation) with fixed prompt/decoding; save raw predictions and metrics.
- **Deliverables:** `artifacts/baseline/{raw_predictions.jsonl, metrics.json, metadata.json}`.
- **Acceptance:** all 3 mandatory metrics computed from raw output; metric unit tests pass; precision/quantization/decoding recorded; no records dropped from denominators.
- **Gate:** user approves baseline + metric definitions.

### Phase 05 — Fine-Tuning Pipeline
- **Tasks:** tokenization/chat formatting; response-only loss masking incl. EOS; LoRA/QLoRA config (modules verified in Phase 01); checkpoint + resume; `scripts/train.py`; `configs/training.yaml`; `notebooks/train_t4.ipynb` (thin orchestrator); local CPU/dry-run tests of masking/formatting.
- **Deliverables:** scripts, config, notebook, tests.
- **Acceptance:** masking test proves prompt tokens = -100, target+EOS ≠ -100, padding = -100; no target truncation at max_len; resume test passes; notebook only calls scripts.
- **Gate:** user approves before GPU spend.

### Phase 06 — GPU Fine-Tuning
- **Tasks:** run on T4 (fp16); monitor loss/memory; checkpoints to Drive; select checkpoint on **validation**; preserve `trainer_state`, logs, loss curve.
- **Deliverables:** adapter checkpoint(s), `artifacts/finetuned/{training_log, loss_curve.png, trainer_state.json, metadata.json}`.
- **Acceptance:** finite, decreasing loss; fp16 used; checkpoint selected by val metric (not test); curve plotted from real log.
- **Gate:** user approves checkpoint.

### Phase 07 — Evaluation & Error Analysis
- **Tasks:** evaluate chosen checkpoint on frozen test with identical settings to baseline; per-field/per-language metrics; confusion matrices; pick 5 genuine failures.
- **Deliverables:** `artifacts/finetuned/{raw_predictions.jsonl, metrics.json}`, `artifacts/reports/` (comparison, error analysis).
- **Acceptance:** same prompt/decoding/parser/metrics as baseline; 5 real failures with root-cause explanation; honest reporting vs. targets.
- **Gate:** user approves results.

### Phase 08 — Prediction CLI
- **Tasks:** `predict.py` exact interface; local folder + HF repo + adapter-or-merged detection; GT never read; order/ID preservation; batching; robust to blank/odd inputs; deterministic decoding; clear errors.
- **Deliverables:** `predict.py`, `tests/test_predict.py`, `configs/inference.yaml` if needed.
- **Acceptance:** N-in/N-out same order; works with and without `output`; works on CPU (slow) and GPU; output schema-valid; run against final adapter locally and from HF.
- **Gate:** user approves.

### Phase 09 — Attention (`scratch.py`)
- **Tasks:** `sdpa` ≤50 lines plain PyTorch; tests vs `F.scaled_dot_product_attention` (test-only).
- **Acceptance:** signature exact; ≤50 lines; matches reference (fp32 tol); causal/padding/combined masks; fully-masked-row behaviour documented (no NaN preferred); gradients flow; large-magnitude stability; seq_q≠seq_k non-causal works.
- **Gate:** user approves.

### Phase 10 — Math Answers
- **Tasks:** Q1–Q4 with full working; verify via independent script.
- **Acceptance:** all four answered with derivations; numbers verified by code; hypothetical config not mixed up with actual model.
- **Gate:** user approves.

### Phase 11 — Publication & Documentation
- **Tasks:** push adapter/model + model card to HF; verify loading through `predict.py --model-dir <hf-id>`; finish README (methodology, table, commands, HF testing, 5 failures, limitations); push code+data to GitHub.
- **Acceptance:** HF and GitHub links accessible logged-out; README numbers match artifacts; no weights/secrets in repo.
- **Gate:** user approves (user performs actual publication/credentials steps).

### Phase 12 — Final Independent Audit
- **Tasks:** clean-venv install on Python 3.11, run tests, run predict end-to-end; check all R-IDs; ZIP build and size check; secrets scan; hash verification; limitations list.
- **Acceptance:** every mandatory R-ID VERIFIED or explicitly flagged; ZIP structure correct (coordinate with Sections A/C owners).
- **Gate:** user submits email.

---
## Compression options (if schedule slips; need user approval)
1. Run 09 and 10 in parallel with 01–03 (independent; cheap).
2. Reduce to Qwen3-0.6B or skip QLoRA investigation if FP16 LoRA smoke test fits.
3. Generate data in fewer, larger Claude Web batches; minimum dataset counts (1500/200/200) instead of 1600/240/240.
4. Single training run (no hyperparameter sweeps).
Never compress by skipping baseline-first, manual inspection, or frozen-test discipline.
