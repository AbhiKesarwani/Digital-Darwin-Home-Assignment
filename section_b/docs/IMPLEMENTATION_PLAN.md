# IMPLEMENTATION PLAN (13 phases, 00–12)

Rule: phases do **not** advance automatically. Each ends at a **gate**: the user reviews the evidence and approves the next phase.
Deadline: **2026-12-12 22:00 IST** (today at Phase 00 is 2026-12-10, ~2 days). Section A and C are out of scope here but share the same deadline, so the schedule below is aggressive; see RK-21 and "Compression options" at the end.

Dependency graph: 00 → 01 → 02 → 03 → {04, 05 in parallel} → 06 (needs both 04 baseline run and 05 pipeline) → 07 → 11 → 12. Phase 05 *development* needs only 01 + the frozen dataset; only *running* training (06) waits for the real baseline (04.14). Phase 08 needs 01 (+ a trained/adapter format from 05/06 for full testing). Phases 09 and 10 are independent of everything and can be parallelized **only with explicit approval**.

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
| 01.10 | T4 environment verification | VERIFIED | Colab T4, Python 3.11.18, torch 2.15.0+cu132 (run 20261210T203816Z) | artifacts/phase01/verified_20261210T203816Z_2x8/ | Developer |
| 01.11 | FP16 LoRA training smoke test | VERIFIED | 2nd T4 run 20261210T203816Z (2x8, 768) overall pass, compliance full; 1st run failed (kept) | artifacts/phase01/verified_20261210T203816Z_2x8/smoke_test.json | Developer |
| 01.12 | Memory/throughput/duration | VERIFIED | peak 11.816 GiB at 2×768 worst case; 0.995 s per micro-batch step | same | Developer |
| 01.13 | Adapter save/reload/inference | VERIFIED | patched run: logit diff 0.0, greedy ids identical, native layers, pinned revision in adapter_config | same | Developer |
| 01.14 | QLoRA / fallback if needed | NOT_REQUIRED | 2x8 fits (11.8 of 14.6 GiB) | — | — |
| 01.15 | Finalize verified pins | VERIFIED | environment_lock.json ok (0 pin mismatches); torch==2.15.0 pinned in requirements.txt | artifacts/phase01/verified_20261210T203816Z_2x8/environment_lock.json | 01C |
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
## PHASE 02 TASK TRACKER (live)
Phase 02 authorized by user 2026-12-10 to run in parallel with Phase 01B (Colab). GPU tasks 01.10–01.15 untouched (PENDING).
Statuses: PENDING / IN_PROGRESS / IMPLEMENTED / VERIFIED / BLOCKED / DEFERRED.

| ID | Task | Status | Evidence / files | Next |
|---|---|---|---|---|
| 02.01 | Review assignment and existing implementation | VERIFIED | Read assignment §B, CLAUDE.md, REQUIREMENTS, PLAN, DATASET_SPEC, DECISIONS, PROGRESS; existing code inspected (Phase 01 only) | — |
| 02.02 | Finalize dataset schema | VERIFIED | src/schema.py strict pydantic (extra=forbid, strict types, finite ≥0 amount, required nullable entities); tests/test_schema.py | — |
| 02.03 | Define annotation guidelines | IMPLEMENTED | docs/ANNOTATION_GUIDELINES.md (rules G/I/S/O/P/C/A with examples, counterexamples, edge cases) | user approval |
| 02.04 | Design dataset distribution | VERIFIED | configs/data.yaml; generated final scenarios have exact targets (1600/240/240; 640/96/96 Hinglish; 200/30/30 per intent; train 960/480/160 sentiment) | — |
| 02.05 | Design linguistic and Hinglish diversity | IMPLEMENTED | code-mix levels, register/channel/typos/punctuation/greeting distributions; prompt instructions | Claude Web realization quality unverified |
| 02.06 | Design entity diversity and missing-value distribution | IMPLEMENTED | 160 products/11 categories, 104 cities/3 tiers, 9 order-id formats, 10 amount surfaces, presence per intent | — |
| 02.07 | Design edge cases and ambiguous complaints | IMPLEMENTED | 9 edge-case types + 5 hard-boundary subtypes; too-ambiguous constructions excluded (P-34) | — |
| 02.08 | Establish split isolation and leakage prevention | VERIFIED | families hashed to splits pre-generation; 1,644 families, 0 cross-split; held-out entities; single-split batches; blocklist; tests | — |
| 02.09 | Implement reproducible scenario generation | VERIFIED | scripts/generate_scenarios.py; two runs byte-identical (cmp); seed change => different; tests | — |
| 02.10 | Design Claude Web generation prompts | IMPLEMENTED | prompts/dataset_generation.md; 70 final batch prompts render (scratch only, not committed) | exercised by Claude Code in pilot, not by Claude Web |
| 02.11 | Implement Pydantic schema validation | VERIFIED | tests/test_schema.py 31 cases incl. malformed JSON, BOM, blank lines, wrong types, extra/missing keys | — |
| 02.12 | Implement dataset quality validation | VERIFIED | ingest + validate_dataset.py; pilot 0 errors; tests inject ungrounded/typed/extra/dup-id/malformed/family-leak errors and all are caught | — |
| 02.13 | Implement duplicate and near-duplicate detection | VERIFIED | deduplicate_dataset.py exact+Jaccard+blocklist; tests; pilot 0 pairs | lexical only (documented) |
| 02.14 | Implement dataset distribution analysis | VERIFIED | analyze_dataset.py -> data/pilot/audit/analysis.{json,md} | — |
| 02.15 | Design manual annotation audit workflow | IMPLEMENTED | prepare_manual_audit.py sample/summarize; blank rows never counted; overrides/rejections flow into build (tested) | real review by developer in Phase 03 |
| 02.16 | Execute small-scale pilot and unit tests | VERIFIED | pilot 32 records end-to-end (2 false-positive rejections found+fixed, regenerated via regen batches); pytest 74 passed | — |
| 02.17 | Update documentation and requirement traceability | IMPLEMENTED | DATASET_SPEC, ANNOTATION_GUIDELINES, DECISIONS P-20..34, REQUIREMENTS, RISK RK-29..33, ARCHITECTURE §6, README, PROGRESS | — |
| 02.18 | Phase 02 acceptance review | IMPLEMENTED | acceptance checklist in PROGRESS.md | user approval |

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

### Phase 03 runbook (prepared in Phase 02; execute only after approval)
1. `python scripts/generate_scenarios.py generate --profile final` then `render --profile final` → `data/batches/batch_0001..0070.md` (54 train, 8 validation, 8 test). Commit scenarios + batches.
2. For each batch: open a NEW Claude Web chat, paste the whole `batch_NNNN.md`, copy the complete reply into `replies/batch_NNNN.txt` (if cut off: "continue from the next scenario, same format", append), then
   `python scripts/ingest_generated_batch.py --profile final --batch batch_NNNN --response replies/batch_NNNN.txt --generator "claude-web/<model shown>"`.
   Do not edit replies by hand. Check progress: `--status`.
3. Regenerate rejects: `python scripts/generate_scenarios.py render --profile final --ids-file data/batches/regen_needed.txt --name regen_01` → same procedure; repeat until `regen_needed.txt` is empty.
4. `python scripts/build_splits.py --profile final` → `validate_dataset.py` (must exit 0) → `deduplicate_dataset.py` (review `data/audit/dedup_pairs_for_review.csv`; distinct cross-split pairs ≥0.70 go to an accepted-pairs file) → `analyze_dataset.py`.
5. `python scripts/prepare_manual_audit.py sample --profile final --n 120`; the DEVELOPER reviews `data/audit/manual_audit_sheet.csv` (fill reviewed_* first, then decision/error_category/reviewer/date); `summarize` → rebuild with `--overrides data/audit/overrides.jsonl --exclude data/audit/rejected_ids.txt`; regenerate replacements for rejected ids if sizes fall below target.
6. Freeze (Phase 03 task): SHA-256 of the three split files recorded in `data/audit/`; test set frozen from then on.
Fallback if time runs short (needs approval): minimum sizes (1500/200/200) or Claude Code realization (U-10).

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

### Phase 07 — Evaluation & Error Analysis  (**status 2026-12-11: IMPLEMENTED + VERIFIED from Kaggle evidence; see the Phase 07 tracker at the end of this file; awaiting user approval of results**)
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


### Phase 03 tracker (status as of 2026-12-10)
| ID | Task | Status |
|---|---|---|
| 03.01–03.12 | Final scenarios, batch rendering, direct LLM generation of 2,080 messages, incremental ingest/checkpoint/regeneration | VERIFIED (1600/240/240 accepted) |
| 03.13–03.16 | Build splits, validate, dedup/leakage, analyze | VERIFIED (0 errors; 0 exact/near/cross-split dups) |
| 03.17 | Docs/provenance (generation_manifest.json) | IMPLEMENTED |
| 03.18 | 120-record audit sheet prepared | IMPLEMENTED |
| 03.19 | Human-review corrections | VERIFIED (13 human-verified corrections applied 2026-12-10; AI-assisted verification of a 121-record sample) |
| 03.20 | Freeze splits + SHA-256 | VERIFIED (DATASET_MANIFEST.json) |
| 03.21–03.22 | Regression tests / final report | IMPLEMENTED (77 tests pass) |

### Phase 03 semantic-audit subtasks (added 2026-12-10; LLM-assisted review ≠ human review)
| ID | Subtask | Status |
|---|---|---|
| 03.A1 | Investigate 184 flagged records (188 warnings) — real error vs heuristic false positive | VERIFIED (all 184 flagged records read; only F4 label/text conflicts genuine) |
| 03.A2 | Investigate the 26 language-marker disagreement records | VERIFIED (26 genuine language mismatches, fixed) |
| 03.A3 | Representative-sample read across intent × sentiment × split × language | IMPLEMENTED (35-record random read + 184 flagged; ~1,800 records not read) |
| 03.A4 | Naturalness / Hinglish authenticity / repetition / null-handling / amount checks | IMPLEMENTED (targeted scans; limitations F6–F10 documented) |
| 03.A5 | Independent family-isolation re-run on assembled data | VERIFIED (1,655 families, 0 multi-split) |
| 03.A6 | Provenance and count reconciliation (generated / rejected / accepted) | VERIFIED (2,227 log = 2,118 accepted + 109 rejected; 2,080 latest) |
| 03.A7 | Language distribution supported by message text, not only metadata | VERIFIED (text-based marker check: 960/640, 144/96, 144/96) |
| 03.A8 | Semantic audit report (`docs/SEMANTIC_AUDIT.md`) | IMPLEMENTED (docs/SEMANTIC_AUDIT.md) |
| 03.A9 | Apply and log justified corrections (if any) | IMPLEMENTED (37 text corrections, 0 label changes) |
| 03.A10 | Re-run validate / dedup / pytest / ruff after corrections | VERIFIED (validate exit 0; dedup 0; pytest 78 passed; ruff clean) |
| 03.A11 | Complete pending docs (REQUIREMENTS, DECISIONS, DATASET_SPEC, RISK_REGISTER, README, PLAN, PROGRESS) | IMPLEMENTED |
| 03.A12 | Regenerate/confirm 121-record human audit sheet + instructions | IMPLEMENTED (121 rows, all decisions blank, ids unchanged) |

03.19 (human-review corrections) and 03.20 (freeze) remain PENDING. GPU tasks 01.10–01.15 unchanged (PENDING).

### Phase 03 human-audit interface tasks (2026-12-10)
| ID | Task | Status |
|---|---|---|
| 03.H1 | Resolve F7 amount-convention inconsistencies via guideline A-5 (11 rewrites, labels unchanged) | VERIFIED (validate 0 errors, dedup 0) |
| 03.H2 | Record retention of F6/F8/F9 (DECISIONS P-40) | IMPLEMENTED |
| 03.H3 | Standalone offline review page `scripts/build_review_ui.py` + `scripts/review_ui_template.html` (expected labels hidden until reveal; progress; accept/correct/reject; notes; localStorage; CSV/JSON export/import) | IMPLEMENTED |
| 03.H4 | Export CSV compatible with `prepare_manual_audit.py summarize` | VERIFIED (pytest round trip through node + summarize) |
| 03.H5 | Interface tests (builder, JS logic, real headless-Chrome interaction run on a copy) | VERIFIED (pytest 80 tests; browser run manual, results in PROGRESS) |
| 03.H6 | Launch instructions (README, final report) | IMPLEMENTED |
| 03.19 | Human-review corrections | VERIFIED (13 human-verified corrections applied 2026-12-10; AI-assisted verification of a 121-record sample) |
| 03.20 | Freeze splits + SHA-256 | VERIFIED (DATASET_MANIFEST.json) |

### Phase 03 audit-UI v2 tasks (2026-12-10; AI suggestions ≠ human review)
| ID | Task | Status |
|---|---|---|
| 03.V1 | Independently annotate all 121 audit messages blind to expected labels (AI-suggested) | IMPLEMENTED (121 messages annotated from text alone before comparing; AI-suggested, NOT human review) |
| 03.V2 | Store suggestions separately (`data/audit/ai_suggestions.json`) with provenance | IMPLEMENTED (`data/audit/ai_suggestions.json`, separate from expected_* / reviewed_*) |
| 03.V3 | Report AI-vs-expected disagreements (for human attention; no auto-changes) | IMPLEMENTED (16/121 records differ from expected: 13 sentiment, 1 city (A104 Akola = tracking hub), 1 amount (A114), 2 product-case slips fixed in the suggestions; listed in PROGRESS for the human) |
| 03.V4 | UI: show message, expected, AI-suggested, highlighted diffs | IMPLEMENTED (message + expected + AI + highlighted diffs) |
| 03.V5 | UI: Verified / Not Verified buttons; unlock-edit flow; correct/reject; auto-advance | VERIFIED (real headless-Chrome run: Verified, Not Verified→edit, reject, auto-advance) |
| 03.V6 | Keep progress, autosave, navigation, backup, CSV export; reviewed_* filled only on explicit human action | VERIFIED (progress, autosave, navigation, backup/import, export kept; reviewed_* blank until explicit decision) |
| 03.V7 | CSV remains compatible with `prepare_manual_audit.py summarize` | VERIFIED (node export → prepare_manual_audit.py summarize round trip incl. overrides.jsonl) |
| 03.V8 | Tests (builder, JS logic, round trip, real-browser run) | VERIFIED (pytest 81 passed; browser run on a throw-away copy) |
| 03.V9 | Update PLAN / PROGRESS / README | IMPLEMENTED |

03.19 and 03.20 remain PENDING (no human decisions exist). GPU tasks 01.10–01.15 unchanged.

### Phase 03 final audit integration & freeze tasks (2026-12-10)
| ID | Task | Status |
|---|---|---|
| 03.F1 | Verify exported audit CSV vs original sample (ids, reviewer, decisions, reviewed fields) | VERIFIED (121 ids/order identical; expected_* untouched; reviewer+date on all rows) |
| 03.F2 | Run `prepare_manual_audit.py summarize`; verify counts | VERIFIED (summarize exit 0: accept 108 / correct 13 / reject 0; 0 problems) |
| 03.F3 | Analyse the 13 corrections; scan unaudited records for similar errors | VERIFIED (patterns in docs/HUMAN_AUDIT_REPORT.md §6–7; unaudited candidates reported, not changed) |
| 03.F4 | Apply verified corrections via overrides; log changes/provenance | VERIFIED (13 overrides; exactly 13 records changed; log `data/audit/human_corrections_log.json`) |
| 03.F5 | Rebuild train/validation/test | VERIFIED (build_splits with --overrides/--exclude) |
| 03.F6 | Re-run validate, grounding, analysis, dedup, family isolation | VERIFIED (validate exit 0, dedup 0, family overlap 0, grounding 0 missing) |
| 03.F7 | Confirm 1600/240/240 | VERIFIED (1600/240/240) |
| 03.F8 | pytest + ruff | VERIFIED (pytest 83 passed incl. freeze tests; ruff clean) |
| 03.F9 | Final human-audit report (AI-assisted verification, not independent annotation) | IMPLEMENTED (docs/HUMAN_AUDIT_REPORT.md) |
| 03.F10 | Freeze: SHA-256 hashes + dataset manifest | VERIFIED (`data/DATASET_MANIFEST.json`, 18 SHA-256; `freeze_dataset.py --verify` exit 0) |
| 03.F11 | Update PLAN/PROGRESS/REQUIREMENTS/DECISIONS/DATASET_SPEC/RISK_REGISTER/README | IMPLEMENTED |
| 03.F12 | Review git tree, exclude secrets/temp, commit and push | BLOCKED (commit c8f6ebe pushed; follow-up commit 84ed245 with `-text` normalisation committed locally but `git push` needs interactive GitHub credentials — run `git push origin main`) |

### Phase 04 tracker — Base Model Evaluation Infrastructure (started 2026-12-10)
| ID | Task | Status | Notes |
|---|---|---|---|
| 04.01 | Review requirements and existing implementation | IMPLEMENTED |  |
| 04.02 | Verify frozen dataset integrity | VERIFIED | `evaluate.py --check-only` + test_dataset_hash_verification: 18 SHA-256 match manifest; tamper ⇒ refusal (exit 3) |
| 04.03 | Finalize evaluation methodology | VERIFIED | strict primary / normalized+recovered secondary; EVALUATION_SPEC §10; methodology approved by user 2026-12-10 (hand-computed metric tests pass) |
| 04.04 | Reusable extraction prompt (`src/prompts.py`) | IMPLEMENTED |  |
| 04.05 | Model and tokenizer loading (`src/model_loader.py`) | IMPLEMENTED | real-model loading (Qwen3-1.7B) UNTESTED until Colab |
| 04.06 | Deterministic inference (`src/generation.py`) | IMPLEMENTED | tiny-CPU-model tested; real fp16 batching untested until Colab |
| 04.07 | JSON parsing and schema validation (`src/parsing.py`) | IMPLEMENTED |  |
| 04.08 | Evaluation metrics (`evaluation/metrics.py`) | IMPLEMENTED |  |
| 04.09 | Baseline evaluation CLI (`scripts/evaluate.py`, `configs/baseline.yaml`) | IMPLEMENTED |  |
| 04.10 | Prediction / evaluation artifact storage | IMPLEMENTED |  |
| 04.11 | Unit and integration tests | VERIFIED | pytest 133 passed; ruff F,E9 clean (CPU tiny random model; no real weights); local implementation approved 2026-12-10 |
| 04.12 | Colab execution instructions | IMPLEMENTED |  |
| 04.13 | Documentation and requirement traceability | IMPLEMENTED |  |
| 04.14 | Actual GPU baseline execution | VERIFIED | Colab T4 2026-12-10: validation + test (240 each), approval before test; evidence artifacts/baseline/ (phase04_baseline_evidence.zip sha256 de5b7e02…) |
| 04.15 | Baseline results verification | VERIFIED | re-checked 2026-12-11: headline metrics, fingerprints, dataset + prompt hashes, approval (Phase 06 recovery R.02) |

**Phase 04 closure hardening (2026-12-10, after user approval of local implementation):** (1) malformed predictions: FN for gold non-null fields, never FP, always in denominator — tested; (2) `run_fingerprint.json` per split dir (model name/revision, adapter, dtype, device, prompt version+SHA-256, split SHA-256, batch size, max_new_tokens, do_sample, enable_thinking): resume and `--rescore` refuse on any difference or on raw predictions without a fingerprint; (3) `generation_diagnostics` in metrics.json (EOS vs truncation counts/rates, truncated-but-valid, EOS-but-invalid, new-token mean/max); (4) `batch_size=8` and `max_new_tokens=128` remain provisional until validated on Colab; (5) dependency graph corrected: Phase 05 development depends only on 01 + frozen dataset (runs of 06 need both 04.14 baseline and 05). **Still PENDING/DEFERRED:** 01.10–01.15 (Phase 01B/01C), 04.14, 04.15. No Phase 05 work started.

### Phase 05 tracker — LoRA fine-tuning pipeline (started 2026-12-10)
| ID | Task | Status | Notes |
|---|---|---|---|
| 05.01 | Review requirements and existing architecture | IMPLEMENTED | reused prompts, model_loader, schema, smoke-test LoRA helpers |
| 05.02 | Verify frozen dataset integrity | VERIFIED | `train.py --check-config`: 18 hashes OK; leakage guard 0/0/0/0; tamper ⇒ exit 3 (tested) |
| 05.03 | Configurable training parameters | IMPLEMENTED | `configs/training.yaml` + `validate_config` (tested); all values provisional |
| 05.04 | Training dataset preparation | VERIFIED (local) | `src/training_data.py`; real Qwen3 tokenizer: 1600 + 240 examples, 0 problems at max_seq_len 768 |
| 05.05 | Chat templating + response-only masking | VERIFIED (local) | tests on tiny tokenizer + real-tokenizer boundary check (all 1,840 examples boundary-consistent) |
| 05.06 | Dynamic padding and collation | VERIFIED (local) | `src/collator.py` (tested) |
| 05.07 | LoRA configuration and adapter initialization | IMPLEMENTED | counts/init/frozen/fp32 verified on tiny model; real Qwen3-1.7B PENDING GPU |
| 05.08 | FP16 training pipeline | IMPLEMENTED | autocast+GradScaler path NOT exercisable on CPU; PENDING GPU |
| 05.09 | Validation and best-checkpoint selection | VERIFIED (local) | lowest validation loss; early stopping optional, disabled |
| 05.10 | Checkpoint persistence and safe resumability | VERIFIED (local) | crash/resume reproduces uninterrupted run exactly (tiny model); fingerprint refusal tested |
| 05.11 | Training diagnostics and loss curves | VERIFIED (local) | train_log, loss_history, loss_curve.png, throughput; peak GPU memory only on GPU |
| 05.12 | Adapter export and reload verification | VERIFIED (local) | fresh base + adapter reproduces logits (diff 0.0 on CPU), tokenizer identical |
| 05.13 | Training CLI and execution safeguards | VERIFIED (local) | production gates refuse on this machine (no GPU evidence, no baseline, no CUDA); diagnostic separated |
| 05.14 | Local unit and integration tests | VERIFIED | pytest 177 passed, ruff F,E9 clean |
| 05.15 | Colab execution commands | IMPLEMENTED | below + README |
| 05.16 | Documentation and traceability | IMPLEMENTED | |
| 05.17 | Actual GPU training | VERIFIED | history: first Colab production run reached 300/300 steps but crashed in loss-curve plotting and the temporary runtime was lost (no adapter survived) → BLOCKED; re-run on Kaggle T4 2026-12-11 (`artifacts/kaggle/`, Phase 07 P7.02): 300/300 steps, 3×100, best val loss 0.007208919964531853 @ step 200, 0 skipped/non-finite, reload logit diff 0.0, loss curve written |

**Key measured fact (2026-12-10, real pinned Qwen3 tokenizer, `artifacts/analysis/token_length_stats.json`):** with the extract-v1 prompt every example is 528–709 tokens (train p99 686; validation 530–695); completion 38–72 tokens. max_seq_len 512 would truncate 100 % of examples ⇒ provisional max_seq_len **768** (DECISIONS P-53). The Phase 01 smoke test must therefore be (re-)run at `--max-len 768`.

#### Phase 05 Colab commands
```
# 0. setup (same for every Colab session)
!git clone https://github.com/AbhiKesarwani/Digital-Darwin-Home-Assignment.git
%cd Digital-Darwin-Home-Assignment/section_b
!pip install -q -r requirements.txt          # provisional pins; record `pip freeze`
from google.colab import drive; drive.mount('/content/drive')
# 1. config + data + leakage + gate report (no model)
!python scripts/train.py --config configs/training.yaml --check-config
!python scripts/train.py --config configs/training.yaml --token-stats          # real tokenizer; must report n_over_max_seq_len 0
# 2. Phase 01B GPU evidence at the TRAINING shape (micro-batch 2 x 768)
!python scripts/gpu_smoke_test.py --model-id Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --out-dir artifacts/phase01 --max-len 768 --micro-batch 2 --grad-accum 8
#    if it OOMs: --micro-batch 1 --grad-accum 16 (and set training.micro_batch_size 1, gradient_accumulation_steps 16 in the yaml) and/or --grad-ckpt (and training.gradient_checkpointing true); the gate compares them all
# 3. baseline FIRST (Phase 04): validation, then test once
!python scripts/evaluate.py --config configs/baseline.yaml --split validation
!python scripts/evaluate.py --config configs/baseline.yaml --split test --confirm-test
# 4. production training (Phase 06) -> refuses unless every gate passes
!python scripts/train.py --config configs/training.yaml --gpu-evidence artifacts/phase01/runs/<RUN>/smoke_test.json --output-dir /content/drive/MyDrive/dd_sectionb/training
# 5. after a disconnect: same command + --resume (refuses if config/data/prompt/tokenizer fingerprint changed)
!python scripts/train.py --config configs/training.yaml --gpu-evidence artifacts/phase01/runs/<RUN>/smoke_test.json --output-dir /content/drive/MyDrive/dd_sectionb/training --resume
```
Outputs (`<output-dir>/qwen3-1.7b-lora-r16/`): `run_metadata.json`, `trainable_parameters.json`, `schedule.json`, `train_log.jsonl`, `loss_history.json` (train/val/lr), `loss_curve.png`, `training_summary.json` (duration, throughput, peak GPU memory, reload check), `best_adapter/` (adapter + tokenizer + metadata), `checkpoints/step-N/` (resume only; never committed). Copy everything except weights/checkpoints into `artifacts/training/` in the repo; publish `best_adapter` to Hugging Face (Phase 11).
Still PENDING/DEFERRED: 01.10–01.15, 04.14, 04.15, 05.17. No training run has happened.

### Phase 05 closure tracker (2026-12-11)
| ID | Task | Status | Notes |
|---|---|---|---|
| 05.C01 | GPU smoke-test alignment | IMPLEMENTED | `gpu_smoke_test.py` defaults now max-len 768, micro-batch 2, `--grad-accum 8` (recorded); notebook cell passes MICRO_BATCH/GRAD_ACCUM/MAX_LEN/GRAD_CKPT explicitly; fp16 on CUDA unchanged. Phase 01B stays PENDING (no Colab run) |
| 05.C02 | Memory-fallback verification | VERIFIED (local, logic only) | gate requires smoke micro-batch == training, max_len ≥ max_seq_len, grad_accum ==, grad_ckpt == (both directions), LoRA r/α/dropout ==; fallbacks 1×16 and grad-ckpt validate with the same effective batch 16 / 300 steps; evidence for one shape cannot approve another (tests) |
| 05.C03 | Best-adapter protection | VERIFIED (local) | lives outside checkpoints/ (never rotated); swap-safe write (.tmp/.old + recovery); survives `save_total_limit=1` rotation, crash/resume, crash between best-save and checkpoint-save (newer best adopted); missing/corrupt ⇒ resume refused |
| 05.C04 | Checkpoint integrity | VERIFIED (local) | SHA-256 MANIFEST + COMPLETE-hash per checkpoint and best adapter; verified after write (1 retry, then abort) and before load; resume picks the newest INTACT checkpoint, quarantines corrupt ones to `checkpoints/rejected/`, refuses if none intact; pruning counts only intact copies; `train.py --verify-checkpoints RUN_DIR` re-hashes a Drive copy |
| 05.C05 | Technical corrections | IMPLEMENTED | memory ≠ simple 1.5× (RK-43, MODEL_SELECTION note); accumulation equivalence is exact only in exact arithmetic with dropout off, numerically close in fp32/fp16, statistically (not bitwise) equivalent with dropout > 0 (training.py docstring, P-54, test) |
| 05.C06 | Regression testing | VERIFIED | pytest 195 passed (was 177; +18 regression tests: gate shape matching, fallbacks, rotation, interrupt/resume, swap recovery, corruption, quarantine, verify CLI), ruff F,E9 clean, dataset freeze --verify exit 0 (18 hashes), production `train.py` still refuses (exit 5) on this machine |
| 05.C07 | Documentation and closure | IMPLEMENTED | this section, PROGRESS, DECISIONS P-58..P-60, RISK RK-47; local commit |
Still PENDING/DEFERRED: 01.10–01.15 (Phase 01B/01C), 04.14, 04.15, 05.17 (Phase 06). Drive atomicity is NOT assumed: integrity is established by hashing, not by rename semantics.

### GPU execution preparation tracker (started 2026-12-11) — master Colab notebook
| ID | Task | Status | Notes |
|---|---|---|---|
| GPU.01 | Audit existing Colab execution requirements | IMPLEMENTED | Phase 01 notebook assumed system Python + pushed GitHub repo + Drive; Phases 04/05 commits are local-only ⇒ ZIP import is primary; smoke test records `python_is_3_11` from its own interpreter ⇒ every subprocess must use the 3.11 venv; train/evaluate gates need evidence under persistent dirs |
| GPU.02 | Repository snapshot and import workflow | IMPLEMENTED | `scripts/make_source_zip.py` (git-tracked files minus venv/weights/caches/secrets/artifacts, credential scan, 25 MiB per-file cap, SOURCE_MANIFEST with per-file SHA-256 + commit + dirty flag); notebook A3 (ZIP upload or pinned 40-hex GitHub commit, single clone attempt) + `colab_support verify-source/verify-github`; tests |
| GPU.03 | Python 3.11 + compatible dependencies | IMPLEMENTED | notebook A4/A5: uv standalone CPython 3.11 → apt/deadsnakes → documented non-compliant Option C; all later commands use the venv interpreter `PY`; A6 `gpu-check` = real CUDA fp16/autocast/GradScaler step + sm_75 check. Real Colab behaviour UNVERIFIED |
| GPU.04 | Persistent artifact storage | IMPLEMENTED | notebook A2: Drive mount (retry with force_remount, 4 listed alternatives) else local `/content/dd_persist` with loud TEMPORARY warning; all evidence/checkpoints written straight to PERSIST; `colab_support storage-check` (write/fsync/read-back hash) |
| GPU.05 | Integrate Phase 01B smoke test | IMPLEMENTED | B1 `make-config` profiles 2x8 / 1x16 / 1x16_gc / 0.6b (0.6b refused without explicit approval flag) → B2 smoke test at the selected shape → B3 gate `check-smoke` (overall pass + compliance full + exact-shape match). Run on Colab: PENDING |
| GPU.06 | Integrate Phase 01C environment finalization | IMPLEMENTED | B4 `freeze-env`: pip freeze + environment_lock.json, every requirements.txt `==` pin checked against installed versions, Python 3.11 required. 01.10–01.15 stay PENDING until real evidence is reviewed |
| GPU.07 | Integrate baseline evaluation | IMPLEMENTED | C1 pilot (16, separate dir) → C2 full validation → C3 report (JSON/schema validity, truncation, EOS completion, inference speed — new `inference_speed` in metrics) → C4 manual approval gate → C5 test (`evaluate.py --approval` refuses missing/mismatching settings, exit 2/4) → C6 gpu-idle + production gates. 04.14/04.15 stay DEFERRED/PENDING |
| GPU.08 | Integrate LoRA fine-tuning | IMPLEMENTED | D1 calls `scripts/train.py` with the selected config + smoke evidence; early ETA/projection, s/step, LR, loss, peak GPU memory in the log and `progress.json`; D2 gate on summary/reload check/loss curve. 05.17 stays DEFERRED |
| GPU.09 | Checkpoint preservation and recovery | IMPLEMENTED | D1 verifies checkpoints (`--verify-checkpoints`) then resumes from the newest INTACT one; best adapter protected (Phase 05 closure); E3 restores from an archive with hash verification |
| GPU.10 | Artifact export and download | IMPLEMENTED | `colab_support export`: evidence / best-adapter / resume-checkpoint ZIPs with ARCHIVE_MANIFEST (SHA-256), per-archive size caps (full weights can never fit), secret scan, no caches/venv/nested exports; E2 downloads them; `restore` rejects tampering and path traversal |
| GPU.11 | Validate notebook structure and commands | VERIFIED (local) | `tests/test_master_notebook.py` (12), `tests/test_colab_support.py` (25), `tests/test_make_source_zip.py` (8): structure, flags exist in scripts, orchestration-only, safe defaults, approval never pre-granted, test run only after approval, stage-flow simulation with a fake generator and fake evidence. NOT executed on Colab |
| GPU.12 | Documentation and execution instructions | IMPLEMENTED | docs/COLAB_RUNBOOK.md, README, DECISIONS P-61..65, RISK RK-48..52 |

### Phase 01B smoke-test failure resolution (2026-12-11)
Evidence: `artifacts/phase01/failed_20261210T195131Z_2x8/` (T4, Python 3.11.18, torch 2.15.0+cu132, transformers 5.27.0, peft 0.22.0).

| ID | Task | Status | Notes |
|---|---|---|---|
| GPU.F01 | Inspect evidence, identify root cause | IMPLEMENTED | env/tokenizer/model/train stages passed (peak 11.242 GiB at 2×768); persistence failed: max logit diff 0.316 > 1e-3, greedy ids identical. Log: 420 `kernels-community` layer replacements (rotary, LigerRMSNorm, SiLU) on the trained model at `.train()` and `.eval()`, none for the reloaded model ⇒ the two forward passes used different implementations |
| GPU.F02 | Investigate revision, adapter weights, dtype, eval mode, autocast, kernels | IMPLEMENTED | base weights: pinned revision for both loads (cached, no weight request at reload); adapter fp32 before/after; both eval + same fp16 autocast; **kernels differ** (transformers 5.27 depends on `kernels`, `use_kernels` defaults to True when `USE_HUB_KERNELS` is unset and re-kernelizes on mode switch; reproduced locally). Secondary: `adapter_config.json` revision None; PEFT `save_embedding_layers='auto'` fetched `Qwen/Qwen3-1.7B@main/config.json` (unpinned) |
| GPU.F03 | Fix the persistence issue | IMPLEMENTED | native layers everywhere: `src.model_loader.disable_hub_kernels()` (USE_HUB_KERNELS=NO) + `use_kernels=False` on every load + `assert_no_hub_kernels` after load, LoRA wrap, train mode and in both reload checks; LoRA config records the pinned revision; adapters saved with `save_embedding_layers=False`. Tolerance unchanged (1e-3); new compliance check `native_layers_no_hub_kernels`, required by the production gate together with `adapter_save_reload_and_tokenizer_ok` |
| GPU.F04 | Regression tests, pytest, ruff | VERIFIED (local) | `tests/test_hub_kernels.py` (default load is kernelized and detected; native across mode switches; pinned revision + no Hub request on save; tiny smoke run passes persistence with native layers; failed T4 evidence refused by the gate), compliance negative case, patch tests. CPU cannot reproduce the numeric gap itself |
| GPU.F05 | Minimal patch ZIP + Colab commands | IMPLEMENTED | `scripts/make_source_zip.py --patch-from`, `scripts/apply_source_patch.py` (base identity + unmodified-base check, target-hash check, atomic replace, full re-verification); runbook §5 |
| GPU.F06 | Update docs | IMPLEMENTED | this table, PROGRESS, DECISIONS P-66..P-68, RISK RK-53..RK-54 |

T4 verification of the fix: **PENDING** (01.11/01.13 stay PENDING until the patched smoke test passes on T4).

### Phase 06 recovery tracker (started 2026-12-11) — post-training failure + runtime loss
Facts: production run (Qwen3-1.7B, T4, fp16, 2×8, 768, 3 epochs) reached 300/300 optimizer steps and 12/12 validation rounds
(best val loss 0.00719 @ step 200 as reported by the user), then exited 1 in `plot_loss_curve` (`import matplotlib`:
inherited `MPLBACKEND=module://matplotlib_inline.backend_inline`). Storage was local `/content/dd_persist` (Drive mount
failed) → runtime reset destroyed checkpoints/adapter. **No trained adapter exists; finalization and reload verification
never ran.**

| ID | Task | Status | Notes / evidence |
|---|---|---|---|
| R.01 | Inventory evidence archives | VERIFIED | `artifacts/phase01/phase01_verified_evidence.zip` (sha256 894eb0a2…), `artifacts/baseline/phase04_baseline_evidence.zip` (sha256 de5b7e02…); CRC-clean, no ARCHIVE_MANIFEST (manual exports, recorded hashes are the provenance); readable copies committed: `artifacts/phase01/verified_20261210T203816Z_2x8/`, `artifacts/baseline/evidence_20261210/`. No trained adapter or production checkpoint exists anywhere |
| R.02 | Verify baseline numbers vs evidence | VERIFIED | test metrics.json headline equals user-reported values exactly; per-language EM en 0.36806 (144) / hi 0.28125 (96); truncation 0, EOS 1.0, gen errors 0; fingerprints: rev 70d244cc…, bs 8, 128 new tokens, greedy, thinking off, prompt 8d07c60df21b…; split hashes = frozen data |
| R.03 | Verify phase01 evidence | VERIFIED | run 20261210T203816Z overall pass, compliance full (incl. native_layers_no_hub_kernels), logit diff 0.0; env lock ok; failed run 195131Z byte-identical to committed copy |
| R.04 | Loss-level audit (masking/normalization/leakage) | VERIFIED | no defect: prompt fully masked; 0 id/text overlap; val→train word-3gram Jaccard max 0.278; supervised tokens = 50.6% JSON skeleton, 30.4% entities copied verbatim (100% present in input), 13.8% labels, 3.2% null, 2.0% EOS ⇒ mean token CE ≈0.007 ≈0.36 nats/record |
| R.05 | Headless Matplotlib fix | VERIFIED (local) | `src/runtime_env.configure_headless_matplotlib()` sets MPLBACKEND=Agg BEFORE import (called at the top of scripts/train.py and inside plot_loss_curve); notebook children get MPLBACKEND=Agg; PNG written atomically + signature-checked. Tests reproduce the failure with the inherited Colab value and prove the fix in a subprocess |
| R.06 | Real-time logging | VERIFIED (local) | train.py line-buffers stdout/stderr and logs timestamped, flushed `[init]/[eval]/[ckpt]/[best]/[backup]/[finalize]` lines; step lines with s/step, ETA, peak GPU; notebook `sh()` sets PYTHONUNBUFFERED=1 and flushes; machine-readable train_log.jsonl / progress.json / backup_log.jsonl. Test: first line reaches a pipe reader ~3 s before the second WITHOUT PYTHONUNBUFFERED (control: plain print is held back) |
| R.07 | Durable, idempotent finalization (+ finalize-only) | VERIFIED (local) | `finalize()`: loss history + provisional summary + backup first, then loss curve (failure recorded, not fatal), best-adapter integrity + reload check, final summary + backup; `complete` only if all succeed; exit 11 = finalize again with `--finalize-only` (refuses without a FINISHED intact checkpoint; never optimizes; best adapter never rewritten). Tests: simulated plot failure after 100% optimization → finalize-only completes with identical adapter hashes, unchanged train log, same step count; idempotent |
| R.08 | Verified external backup | IMPLEMENTED (dir backend VERIFIED locally; HF backend tested with a fake API only) | `src/backup.py`: Drive dir (staged `.partial-*` copy, full re-hash, swap) or PRIVATE HF repo (atomic commit, per-file size + sha256/git-sha1 check; public repo refused); every checkpoint (25 steps) + best adapter + run files; bounded retention (save_total_limit); retries then exit 10; production refuses without `--backup` (or explicit `--allow-temporary-storage`) and refuses to start fresh when the backup already holds checkpoints; `--restore-backup` rebuilds a run dir from the newest verifying copy. Real HF behaviour: VERIFIED in the Kaggle run (private repo round-trip at start, per-checkpoint verified uploads, E2 restore of newest checkpoint + best adapter, restored backup resumable; notebook gate log). Drive backend not used |
| R.09 | Evidence restoration + compatibility | VERIFIED (local, real archives) | `colab_support restore-evidence` (hash, CRC, traversal/symlink/weights refusal, required files, staging dir, identical re-restore OK, different evidence REFUSED, provenance record outside the evidence) and `check-compat` (Python minor + locked versions, production smoke gate, baseline gate, approval = validation fingerprint, test settings = approved). On the real archives: smoke + baseline gates pass; the failed first smoke run is refused |
| R.10 | Notebook + runbook recovery workflow | IMPLEMENTED | notebook A0–A7, B1, R1–R2, B2–B4, C1–C6, D1–D3, E1–E3 (B2/C1–C5 self-skip when evidence is reused); docs/COLAB_RUNBOOK.md rewritten (cell table, exit codes, timing, recovery). Not executed on Colab |
| R.11 | Tests, lint, tiny end-to-end recovery diagnostic | VERIFIED (local) | `pytest tests -q` 275 passed; ruff F,E9 clean; `tests/test_recovery.py` (18) incl. CLI tiny-model train→lose disk→restore-backup→finalize-only; CPU only, not GPU evidence |
| R.12 | Fresh source ZIP + commit | IMPLEMENTED | built from the clean commit with `make_source_zip.py --require-clean`; path + sha256 in the hand-over report |
| R.13 | Actual retraining on T4 | VERIFIED | executed on a Kaggle T4 (not Colab) 2026-12-11; evidence imported and verified in Phase 07 (P7.01–P7.03) |

### Kaggle execution tracker (2026-12-11) — `notebooks/kaggle_gpu_execution.ipynb`
| ID | Task | Status | Notes |
|---|---|---|---|
| K.01 | Kaggle notebook derived from the Colab master (platform cells only) | IMPLEMENTED | `scripts/build_kaggle_notebook.py`; 13 platform cells replaced, all gates/training/baseline cells shared verbatim (test enforces the exact set) |
| K.02 | Platform adaptation: source/evidence from `/kaggle/input` (zip or Kaggle-extracted), HF secret via `kaggle_secrets`, one T4 (`CUDA_VISIBLE_DEVICES=0`), internet gate, venv in `/tmp`, exports in `/kaggle/working` | VERIFIED (local) | A3 and R1 executed in-process against the real source ZIP and the real evidence in both forms; no Colab/Drive references remain |
| K.03 | Fine-tuned evaluation D4–D7 (validation, frozen test once under the baseline approval, comparison) | VERIFIED | Kaggle run produced finetuned validation/test + comparison.json; recomputed independently in Phase 07 (all equal); `colab_support make-finetuned-config` (adapter integrity + pinned revision/base), `compare-eval` (protocol equality enforced); evaluate.py unchanged |
| K.04 | Tests + lint | VERIFIED (local) | `tests/test_kaggle_notebook.py` (16); full-suite result in PROGRESS.md |
| K.05 | docs/KAGGLE_RUNBOOK.md, source ZIP | IMPLEMENTED | ZIP built from the clean commit |
| K.06 | Actual Kaggle run (training, fine-tuned eval, export) | VERIFIED | one T4 session 2026-12-11; archives dd_*_20261211T074615Z.zip imported + hash-verified (Phase 07 P7.01); no cell raised an error; HF backup restore passed (E2) |

### Phase 07 tracker (2026-12-11) — GPU evidence verification and fine-tuned error analysis
Inputs: `artifacts/kaggle/{dd_evidence,dd_best_adapter,dd_resume_checkpoints}_20261211T074615Z.zip` + executed notebook (all originals kept; archives/weights/notebook git-ignored). No retraining, no inference, no label or prediction changed.

| ID | Task | Status | Evidence |
|---|---|---|---|
| P7.01 | Import + verify Kaggle archives (sha256 vs the executed notebook's export cell, CRC, safe paths, ARCHIVE_MANIFEST per-file size+sha256 incl. the 467 MiB archive, required contents, adapter equal in both archives and equal to its MANIFEST, notebook secret scan) | VERIFIED | `scripts/verify_kaggle_evidence.py` → `artifacts/kaggle/VERIFICATION_20261211T074615Z.json` (ok, originals unmodified); notebook: no credential-like strings; evidence extracted to `artifacts/kaggle/evidence_<stamp>/`, `training_run_<stamp>/`, weights to git-ignored `best_adapter_<stamp>/` |
| P7.02 | Close execution phases with real evidence: smoke/env (01.10–01.15, reused + re-gated on Kaggle: T4, Python 3.11.18, torch 2.15.0+cu132, B3/B4 passed), dataset hashes, base val/test, training 300/300 (3×100), best step 200, val loss 0.007208919964531853, 0 skipped/non-finite, reload diff 0.0, loss curve, HF backup restore | VERIFIED | `verified_evaluation.json` (`training.ok`), `notebook_gate_log_20261211T074615Z.json`; failed Colab run + failed first smoke run kept as history |
| P7.03 | Independently recompute metrics from saved raw predictions (existing scorer) | VERIFIED | all 4 runs equal saved metrics.json (strict/normalized/recovered), comparison.json equal, six brief numbers equal to 6 decimals; 240/240, frozen order, 0 gen errors, only `adapter_dir` differs between base and fine-tuned fingerprints |
| P7.04 | Error analysis of the 20 incorrect fine-tuned test records | VERIFIED | `artifacts/analysis/phase07/error_analysis.json`, `docs/phase07_error_annotations.json` (hand-written), `docs/PHASE07_ERROR_ANALYSIS.md` (generated by `scripts/phase07_report.py`) |
| P7.05 | Five README failure examples + base-vs-fine-tuned table + limitations | VERIFIED | README "Results (Phase 07)" generated from the same JSON |
| P7.06 | Tests + lint | VERIFIED (local) | `tests/test_phase07.py`; full result in PROGRESS.md |
| P7.07 | User approval of Phase 07 results; Phase 08 | PENDING | not started |

### Phase 08 tracker (2026-12-11) — `predict.py`
| ID | Task | Status | Evidence |
|---|---|---|---|
| P8.01 | CLI `--model-dir/--input/--output` (+ `--device`, `--batch-size`, `--skip-invalid`, `--diagnostics`, `--fail-on-fallback`), help text | VERIFIED (local) | `tests/test_predict.py` (33) |
| P8.02 | Model sources: local adapter (also parent of `best_adapter/`), local merged, Hub repo id (adapter or merged by file list); pinned base revision | VERIFIED (local; Hub path with fake listing + loader spy; real Hub download of the base model only) | resolver + loader-argument tests |
| P8.03 | Reuse loader/prompt/generation/parsing/schema; approved protocol; no gold leakage; ids/order; atomic output; input validation | VERIFIED (local) | canary test shows gold text never reaches the generator; ordering with 19 records / 3 batches; failure tests leave no partial file |
| P8.04 | Malformed-output policy (decision P-80) | VERIFIED (local) | parametrized policy tests; fallback labelled/reported |
| P8.05 | CPU/CUDA device policy | VERIFIED (local, CPU only hardware: torch is the CPU build) | `choose_device` tests; CUDA path exercised only on Kaggle for the evaluation |
| P8.06 | Real inference smoke test with the verified best adapter on fresh non-test complaints | VERIFIED (CPU float32, real Qwen3-1.7B@70d244cc + step-200 adapter) | 5 hand-written complaints (`examples/fresh_complaints.jsonl`), 5/5 `model_strict`, all EOS, 4 m 22 s total on CPU; `artifacts/phase08/` (CUDA path not run locally: torch here is the CPU build) |
| P8.07 | README usage | IMPLEMENTED | README "Prediction CLI" |

### Phase 09 tracker (2026-12-11) — `scratch.py`
| ID | Task | Status | Evidence |
|---|---|---|---|
| P9.01 | `sdpa(q, k, v, causal=False, key_padding_mask=None)` ≤50 lines, plain PyTorch, no torch attention helper | VERIFIED | 23 physical lines; test greps the source for forbidden names |
| P9.02 | Hand-computed values, causal, padding, combined, fully-masked rows (finite zero, finite grads), multi batch/heads, rectangular, fp32/fp64/fp16/bf16, large logits, gradcheck, reference comparison | VERIFIED | `tests/test_scratch.py` (17); `python -m pytest tests/test_scratch.py -q` |
| P9.03 | Device preservation | VERIFIED (CPU) / NOT TESTED (CUDA: no CUDA torch locally; the code only uses device-agnostic ops) | |

### Phase 10 tracker (2026-12-11) — `answers.md`
| ID | Task | Status | Evidence |
|---|---|---|---|
| P10.01 | Q1 per-projection / per-layer / total (65,536; 49,152; 49,152; 65,536; 131,072×3; 622,592; 17,432,576) | VERIFIED | closed form = PEFT on a meta-device Qwen3 with the real dimensions = 17,432,576 recorded by the real training run |
| P10.02 | Q2 scaling 2 and 8 | VERIFIED | PEFT layer `.scaling` with and without `use_rslora` |
| P10.03 | Q3 variance 128, std √128 = 11.3137, softmax saturation/gradients | VERIFIED | Monte Carlo + autograd Jacobian |
| P10.04 | Q4 B=0, A≠0 gradients, merge_and_unload semantics | VERIFIED | autograd on a PEFT layer, real `merge_and_unload()` equals W + s·B·A |
| P10.05 | `scripts/verify_answers.py`, `tests/test_answers.py` | VERIFIED | |

### Phase 07 follow-up tracker (2026-12-11)
| ID | Task | Status | Evidence |
|---|---|---|---|
| F7.01 | Guideline corrected for the 32 `only_other_city` records (data/hashes untouched) | DONE | docs/ANNOTATION_GUIDELINES.md §5, §8 |
| F7.02 | Epoch count: `epochs_completed` counts full epochs (+ `last_epoch_index_zero_based`); regression tests; original evidence unchanged | DONE | tests/test_training.py |
| F7.03 | Language-gap wording → "suggestive, not established" (p = 0.16) | DONE | PHASE07_ERROR_ANALYSIS.md |
| F7.04 | Git/publication audit | DONE | RK-65..RK-68, DECISIONS P-86 |

### Phase 11 tracker (2026-12-11) — Hugging Face publication
| ID | Task | Status | Evidence |
|---|---|---|---|
| P11.01 | Pre-publication checks: authenticated as the repo owner, target repo public + Apache-2.0, adapter = step-200 best checkpoint (val loss 0.007208919964531853), hashes = verified Kaggle MANIFEST, base Qwen/Qwen3-1.7B @ 70d244cc…, no token in any file/log | VERIFIED | `scripts/phase11_publish.py build` asserts; grep of evidence files for token patterns: 0 |
| P11.02 | Staged package (git-ignored): adapter_model.safetensors, adapter_config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja, LICENSE (Apache-2.0), README.md model card; no optimizer/checkpoints/notebooks/zips | VERIFIED | 7 files, 81,229,502 bytes; `artifacts/phase11/model_card_published.md` |
| P11.03 | Upload to the public repo (private training-backup repo untouched) | VERIFIED | commit `4ed6493ee59a21cebb9ccc82c795bbc3f2f4f798`, 2026-12-11T13:03:31Z; `artifacts/phase11/publication_record.json` |
| P11.04 | Remote verification without credentials: HEAD = published commit, public, license apache-2.0, every file re-downloaded = local package, adapter sha256 = verified manifest | VERIFIED | `artifacts/phase11/remote_verification.json` |
| P11.05 | Real remote loading via `predict.py --model-dir <repo id>` (anonymous, CPU fp32, cached base) | VERIFIED | 5/5 `model_strict`, 0 fallbacks, order/ids preserved, six keys, output byte-identical to the Phase 08 local-adapter smoke predictions; 1 m 56 s; `artifacts/phase11/hf_*` |
| P11.06 | README final (link, install, commands, how tested, results, failures, limits) | DONE | README "Quick start" |
| P11.07 | CUDA path of the CLI | NOT TESTED locally (CPU-only torch) | documented |

### Phase 12A tracker (2026-12-11) — Section B publication audit (read-only; no remote action)
| ID | Task | Status | Finding |
|---|---|---|---|
| 12A.01 | Deliverable checklist | VERIFIED | all present (see PROGRESS Phase 12A); two README wording defects recorded as non-blocking (12A.08) |
| 12A.02 | Tracked-file security scan | VERIFIED | no token/key/password patterns; only email = assignment contact; 2 committed logs contain local Windows paths (`hf_predict_run.log`: user-profile cache path; `full_pytest_final.log`: project path) |
| 12A.03 | Git history scan (25 commits, all blobs) | VERIFIED | no secrets, weights, checkpoints, ZIPs, `.env`, venvs; largest blob 2 MB; only questionable history item = executed Kaggle notebook (7e65fce) |
| 12A.04 | Remote state | VERIFIED | GitHub repo is **already public** and `origin/main` = local HEAD 9f4ccea (anonymous `ls-remote`/API; read-only), i.e. everything incl. history is already published |
| 12A.05 | Frozen data + archives | VERIFIED | 18/18 hashes; 3 Kaggle archive sha256 unchanged |
| 12A.06 | Repository structure | VERIFIED | repo root `D:\DD B` has `section_b/` and `section_c/`; no `section_a/` (not started); adding it later does not touch Section B |
| 12A.07 | Size estimate | VERIFIED | tracked 14.55 MB raw / ~3.1 MB zipped (500 files); proposed clean package 13.99 MB / ~2.9 MB (457 files); under the 25 MB limit |
| 12A.08 | Owner decisions | PENDING | see report: notebook untracking, local-path logs, README stale sentences, assignment docx / CLAUDE.md, author e-mail |

## Phase 12B — Final cleanup and local publication preparation

| ID | Task | Status | Evidence |
|---|---|---|---|
| 12B.01 | Untrack executed Kaggle notebook (RK-65), `CLAUDE.md`, assignment `.docx`; kept locally and git-ignored | VERIFIED | `git rm --cached`, `.gitignore` entries |
| 12B.02 | Remove caches (`.pytest_cache`, `.ruff_cache`, `__pycache__`) and the 78 MB ignored `artifacts/phase11/publication_package/` (rebuildable with `phase11_publish.py build`) | VERIFIED | local deletion; nothing tracked |
| 12B.03 | Replace local project-root paths in two committed logs with `<PROJECT_ROOT>` | VERIFIED | logs are not hash-referenced |
| 12B.04 | README: two stale statements fixed | VERIFIED | README diff |
| 12B.05 | Frozen data 18/18, 3 Kaggle archive sha256 unchanged, scratch.py 23 lines, ruff clean; 356-test result reused (not rerun) | VERIFIED | commands in final report |
| 12B.06 | History audit: no secrets/weights/ZIPs/.env in any commit; no blob over 3 MB | VERIFIED | scan |
| 12B.07 | Local commit | IMPLEMENTED | see git log |
| 12B.08 | GitHub push and fresh-clone verification | PENDING (owner pushes manually) | |
