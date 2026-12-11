# PROGRESS

**Current phase:** Phase 07 — GPU evidence verified and fine-tuned error analysis done (2026-12-11); **awaiting user approval of results**; Phase 08 not started. (Older per-phase logs below are historical.)
**Today:** 2026-12-11. **Deadline:** 2026-12-12 22:00 IST (whole assignment).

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


## Phase 02 log (2026-12-10) — dataset engineering (parallel to Phase 01B)
Tracker: IMPLEMENTATION_PLAN.md → "PHASE 02 TASK TRACKER". Nothing was committed or pushed in this phase.

| Command (summary) | Observed |
|---|---|
| `.venv` check | pydantic 2.14.4 (+core 2.50.5), PyYAML 6.0.4 already installed on Python 3.11.15 → pinned in requirements.txt |
| `generate_scenarios.py generate --profile final` x2 into scratch dirs + `cmp` | identical files; train 1600 (960 EN/640 HI, 200/intent, 960/480/160 sentiment), val/test 240 (144/96, 30/intent, 145/73/22); 0 cross-split families |
| first pilot render | exposed contradictory scenarios (delivery-agent complaint with POSITIVE mood; positive_feedback could get NEGATIVE) → added per-subtype `moods` + rewrote situation; pilot regenerated before any text |
| pilot text realization | 32 messages written by Claude Code (claude-opus-5-5) in-session from the rendered batch prompts (NOT Claude Web) |
| `ingest_generated_batch.py` x3 batches | 30 accepted, 2 rejected: "city must be absent but found ['Gaya']" — false positive (Hindi "ho gaya" = city Gaya). Fix: removed Gaya/Sagar/Anand from catalog. Light Hinglish scored "uncertain" (ratio 0.05–0.10) → heuristic ratio 0.08→0.04 |
| re-ingest of identical batch | "already ingested … nothing to do" (idempotent) |
| `render --ids-file regen_needed.txt --name regen` + ingest (same texts; checker was wrong, not the text) | both accepted; status 16/16, 8/8, 8/8; 2 rejected attempts kept in the log |
| `build_splits.py --profile pilot` | 16/8/8 written, 0 problems |
| `validate_dataset.py --profile pilot` | rc=0; 0 deterministic errors; 1 heuristic warning ("Im not angry" → negation not understood by cue lexicon; expected) |
| `deduplicate_dataset.py --profile pilot` | 0 exact / 0 near / 0 blocklist |
| `analyze_dataset.py --profile pilot` | words 45–75 (one record 54 < requested 56–85 bucket: warning only); val/test use 7/6 products unseen in train |
| `prepare_manual_audit.py sample --n 32` + `summarize` on blank sheet | 32 rows, every split×intent covered; summary: 0 reviewed, 32 blank, `meets_assignment_100_rows: false` (correct; no review done) |
| `pytest tests -q` | 74 passed (31 schema, 26 dataset, 17 Phase 01) — two failures during development were test bugs ("other" ⊂ "otherwise"; helper misuse), fixed in the tests |
| `ruff check src scripts tests --select F,E9` | All checks passed |
| final `render` into scratch | 70 batch prompts (54/8/8), ~23k characters each |

### Phase 02 acceptance checklist
| Criterion | Status | Evidence |
|---|---|---|
| Schema and annotation rules documented | PASS (pending approval) | src/schema.py, docs/ANNOTATION_GUIDELINES.md |
| Distributions defined and justified | PASS | configs/data.yaml, DATASET_SPEC §2–3, exact counts verified on generated scenarios |
| Generation prompts and batch workflow ready | PASS | prompts/dataset_generation.md, render/ingest/regen tested |
| Validation, ingestion, dedup, analysis implemented | PASS | scripts/*, pilot run, tests |
| Pilot and regression tests executed | PASS | 32-record pilot; 74 tests |
| Manual audit infrastructure ready | PASS | prepare_manual_audit.py (tested; never fills decisions) |
| Phase 03 instructions actionable | PASS | IMPLEMENTATION_PLAN "Phase 03 runbook" |
| Remaining risks/assumptions documented | PASS | RISK RK-29..33, DECISIONS U-10/U-11 |

### Open items / blockers for Phase 03
- User approval of annotation rules (P-22..P-25), AMB-01 interpretation (P-21), held-out design (P-27), non-blind audit (P-31).
- Realizer decision: Claude Web copy-paste (≈70 batches, ≈4–5 h operator time, Claude Pro usage caps) vs Claude Code in-session (U-10).
- Claude Web output quality is untested (pilot texts were written by Claude Code).
- Developer time for the 120-row manual review.
- Phase 01B GPU evidence still outstanding (independent).

## Phase 03 log (generation in progress; updated at checkpoints)
Resume procedure (any interruption/compaction): `python scripts/ingest_generated_batch.py --profile final --status`, then
`python scripts/generate_scenarios.py show --profile final --batch batch_NNNN --pending-only` for the first batch with
pending ids (see `data/batches/generation_manifest.json`). Write replies to `data/raw/replies/batch_NNNN.txt`
(`NNNNN|message` lines), ingest with `ingest_generated_batch.py --batch batch_NNNN --response ... --generator "claude-code/<model> (direct generation)"`.
Rejected ids are listed in `data/batches/regen_needed.txt`; regenerate only those. Never rewrite accepted records.

**Final status (2026-12-10):** all 42 batches + regenerations ingested: train 1600/1600, validation 240/240, test 240/240; 109 rejected attempts (all regenerated; retained in `data/raw/generated.jsonl`). Messages written directly by Claude Code (claude-sonnet-5-5), no templates/API.
Results: `build_splits.py` 0 problems; `validate_dataset.py` exit 0 (0 errors, 188 heuristic warnings, 26 language-marker disagreements, 0 near-review pairs); `deduplicate_dataset.py` 0 exact / 0 near / 0 cross-split; `pytest tests -q` 77 passed. Unseen-product records: val 45/158 product records (28.5%; 18.8% of all records), test 45/159 (28.3%; 18.8% of all); unique products val 91 / test 88. Word counts train 30–120 (mean 59.4), val 30–117 (58.0), test 30–114 (55.6).
Audit sheet: `data/audit/manual_audit_sheet.csv` (120 rows + header; decisions blank). Human review (03.19) and freeze (03.20) NOT done. No LLM-assisted semantic review beyond generation-time checks has been recorded.

### Phase 03 semantic audit (2026-12-10)
LLM-assisted audit complete (docs/SEMANTIC_AUDIT.md): 184 flagged + 35 random records read; 37 text corrections (26 language-target mismatches, 3 stray-Hindi/self-correction, 8 neutral-with-negative-emotion), 0 label changes. After correction: validate exit 0 (0 errors, 188 advisory warnings), dedup 0, family overlap 0, language-from-text 960/640 · 144/96 · 144/96, log 2,227 = 2,118 accepted + 109 rejected, pytest 78 passed, ruff clean. Audit sheet regenerated (121 rows, same ids, blank). Open: human review (03.19), freeze (03.20), conventions F6/F7. GPU tasks 01.10–01.15 untouched.

### Phase 03 human-audit interface (2026-12-10)
F7 resolved via guideline A-5 (11 messages rewritten, 0 label changes; total text corrections 48). F6/F8/F9 retained (DECISIONS P-40). After the change: build 0 problems, validate exit 0 (0 errors, 188 advisory warnings, 0 language disagreements), dedup 0 exact/near/cross-split, pytest 80 passed, ruff clean. Audit sheet regenerated before any review (121 rows, 0 with review content, same record ids).
Interface: `data/audit/review_ui.html` (built by `scripts/build_review_ui.py`; ~164 KB, no dependencies). Verified: builder tests; JS export → `prepare_manual_audit.py summarize` round trip (accept/correct/reject/blank counted correctly, notes with quotes/commas preserved); real Chrome headless run on a copy confirmed: reveal disabled until six answers, expected hidden until reveal, accept blocked on mismatch, progress counter and localStorage update. That browser test set one decision in a throw-away copy only; the real page and sheet have **no decisions**. Human review (03.19) and freeze (03.20) remain PENDING; GPU tasks 01.10–01.15 untouched.

### Phase 03 audit UI v2 — AI-suggested annotations (2026-12-10)
All 121 audit messages were annotated from the message text alone (expected_* not consulted until afterwards) and stored in `data/audit/ai_suggestions.json` (labelled "NOT human-reviewed"). Comparison with the original expected labels: 105/121 identical on all six fields; 16 differ — 13 sentiment (A002, A027, A033, A036, A044, A050, A051, A052, A064, A081, A091, A092, A101), A104 city (expected Akola, which the text mentions only as a tracking location → AI says null), A114 amount (expected 679 = missing add-on's price; AI says null under A-5) plus product-case transcription slips in A107/A114 that I corrected in the suggestions to "as written". These are *hints for the human*; nothing in the dataset was changed.
`review_ui.html` v2: message / expected / AI-suggested with highlighted differences; **Verified** (confirms the AI values) and **Not Verified** (unlocks six fields; save or reject); auto-advance to next undecided; progress, autosave (localStorage v2 key), navigation, filter, backup/import, CSV export kept. `reviewed_*` is filled only for explicitly decided rows; rejects export blank reviewed_*. Tests: pytest 81 passed, ruff clean, node export → `summarize` round trip, real headless-Chrome run on a throw-away copy (verify, edit, reject, auto-advance, category enforcement). **The real sheet and page hold 0 human decisions.** 03.19/03.20 PENDING; no freeze; no Phase 04.

### Phase 03 final audit integration and freeze (2026-12-10)
Commands/results: `prepare_manual_audit.py summarize --profile final --sheet data/audit/manual_audit_sheet.csv` → exit 0, accept 108 / correct 13 / reject 0, 0 problems; `build_splits.py --profile final --overrides data/audit/overrides.jsonl --exclude data/audit/rejected_ids.txt` → 1600/240/240, 13 overrides, exactly 13 records changed (labels only); `validate_dataset.py` exit 0 (0 errors); `deduplicate_dataset.py` 0/0/0; family overlap 0; `pytest tests -q` 83 passed; `ruff --select F,E9` clean; `freeze_dataset.py --profile final` (18 SHA-256) and `--verify` exit 0. Report: docs/HUMAN_AUDIT_REPORT.md. Audit = AI-assisted human verification, single reviewer; acceptance 89.3 % is not model accuracy. Residual risks: RK-37..39. GPU tasks 01.10–01.15 untouched; no baseline started.

### Phase 04 — evaluation infrastructure (2026-12-10)
Implemented locally (no GPU, no weights downloaded, no baseline run): `src/prompts.py`, `src/parsing.py`, `src/model_loader.py`, `src/generation.py`, `evaluation/metrics.py`, `scripts/evaluate.py`, `configs/baseline.yaml`; tests for each (tiny random CPU Qwen3 + char-level tokenizer in `tests/tiny_model.py`, fake generators). `pytest tests -q` 124 passed; ruff F,E9 clean; `evaluate.py --check-only` confirms all 18 dataset hashes. Metric definitions: EVALUATION_SPEC §10 (strict primary). Real model loading and fp16 batching are UNTESTED until Colab; 04.14/04.15 remain DEFERRED/PENDING; no baseline numbers exist. Phase 01B/01C untouched. Awaiting GPU baseline execution; Phase 05 not started.

### Phase 04 closure (2026-12-10)
User approved the local implementation and methodology. Hardening added: resume/rescore fingerprint guard, generation truncation/EOS diagnostics, explicit malformed-prediction tests; `pytest tests -q` 133 passed, ruff clean. Plan graph corrected so Phase 05 development is not blocked by 04.14. Still PENDING/DEFERRED: 01.10–01.15, 04.14, 04.15. No training started, frozen dataset untouched, no results fabricated. Waiting for the Phase 05 implementation prompt.

### Phase 05 — LoRA fine-tuning pipeline (2026-12-10/11)
Implemented locally (no GPU, no model weights downloaded, no training run): `configs/training.yaml`, `src/training_data.py`, `src/collator.py`, `src/training.py`, `src/integrity.py` (shared hash check), `scripts/train.py`; `src/tiny_model.py` moved from tests. Real-tokenizer analysis (pinned Qwen3 tokenizer files only): all 1,840 train/val examples 528–709 tokens ⇒ max_seq_len 512 would truncate everything ⇒ provisional 768 (P-53). Tests: masking/padding/boundary/truncation/leakage, LoRA counts + frozen base + adapter update, token-weighted gradient accumulation equivalence, validation/best selection/early stopping, crash-resume reproduces uninterrupted run, fingerprint refusals, adapter+tokenizer reload, loss curve, production gates with fake evidence. `pytest tests -q` 177 passed; ruff clean. Production CLI refuses here (no 01B evidence, no baseline, no CUDA). GPU-dependent items (01.10–01.15, 04.14, 04.15, 05.17) remain PENDING/DEFERRED.

### Phase 05 closure (2026-12-11)
Closure tasks 05.C01–05.C07 (IMPLEMENTATION_PLAN.md; pytest 195 passed, ruff clean): smoke-test defaults/notebook aligned to micro-batch 2 × 768 (+ `--grad-accum`), exact-shape GPU-evidence gate incl. memory fallbacks, best-adapter protection (rotation / interruption / resume / swap recovery), SHA-256 checkpoint integrity with intact-checkpoint resume and quarantine, `--verify-checkpoints`, documentation corrections (memory scaling; accumulation equivalence under dropout/floating point). No Colab run, no weights, no training; Phase 01B/01C, 04.14, 04.15, 05.17 remain PENDING/DEFERRED. Local only; GitHub sync deferred.

### GPU execution preparation (2026-12-11)
Prepared `notebooks/master_gpu_execution.ipynb` (stages A–E), `scripts/make_source_zip.py`, `scripts/colab_support.py`, `scripts/build_master_notebook.py`, `docs/COLAB_RUNBOOK.md`; evaluate.py gained inference-speed metrics and an approval gate for the test split; training progress now logs s/step, ETA, projection, GPU memory. Verified locally by tests only; nothing executed on Colab/GPU. 01.10–01.15, 04.14, 04.15, 05.17 remain PENDING/DEFERRED. Local commits only.

### Phase 01B smoke-test failure resolution (2026-12-11)
First real T4 smoke run (2x8, 768) passed environment, tokenizer, LoRA and both training checks (peak 11.242 GiB) but failed adapter save/reload (logit diff 0.316). Root cause: transformers 5.27 Hub kernels were swapped into the trained model on `.train()/.eval()` but not into the freshly reloaded model. Fixed by native layers everywhere (+ guard), pinned revision in adapter_config, no unpinned Hub request on save; new compliance/gate check. Failed evidence kept in `artifacts/phase01/failed_20261210T195131Z_2x8/`. Patch ZIP tooling added. Not yet re-verified on T4.

### Phase 06 recovery (2026-12-11)
Facts: first production run reached 300/300 steps (best val loss 0.00719 @ 200, user-reported) then crashed in loss-curve plotting (inherited `MPLBACKEND=module://matplotlib_inline.backend_inline`, reproduced locally); temporary storage was lost with the runtime → no adapter exists. Verified the archived T4 evidence (smoke run 20261210T203816Z full pass; baseline test metrics equal the reported values; fingerprints and data hashes match). Loss audit found no defect. Implemented: headless/unbuffered runtime, ordered idempotent finalization + `--finalize-only`, verified external backup (Drive dir / private HF repo) with restore, evidence restore + compatibility decision, recovery notebook + runbook, torch pin. Local tests only; the new training run is PENDING (user execution on T4).

### Kaggle notebook (2026-12-11)
`notebooks/kaggle_gpu_execution.ipynb` (generated by `scripts/build_kaggle_notebook.py` from the Colab master; 13 platform cells changed, all gates shared) + D4–D7 fine-tuned evaluation (`colab_support make-finetuned-config`, `compare-eval`) + `docs/KAGGLE_RUNBOOK.md`. `pytest tests -q`: 291 passed; ruff clean. A3/R1 exercised locally in both Kaggle upload forms. Not executed on Kaggle; no fine-tuned result exists.

### Phase 07 — GPU evidence verification and error analysis (2026-12-11)
Imported the Kaggle run (stamp 20261211T074615Z): three archives (+ executed notebook) in `artifacts/kaggle/`, originals untouched. `scripts/verify_kaggle_evidence.py`: archive sha256 = values printed by the notebook's export cell; CRC clean; safe member paths; every ARCHIVE_MANIFEST entry matches size+sha256 (also the 467 MiB checkpoint archive); required contents present; best adapter identical in both archives and equal to its own MANIFEST; no credential-like strings in the notebook (only the private HF repo id, so the raw notebook and `run_metadata.json` copies are git-ignored; a redacted gate log is committed). Weights (`*.safetensors`, `*.pt`), archives and the notebook are git-ignored.
`scripts/phase07_analysis.py` re-scored the saved raw predictions with the existing scorer: all four runs equal their saved metrics.json, comparison.json equals the recomputation, and the six test numbers in the brief are reproduced exactly (fine-tuned: valid JSON 1.0, schema 1.0, field F1 0.979924, exact match 0.916667, intent macro-F1 0.970563, sentiment macro-F1 0.969971; base: 1.0 / 0.995833 / 0.820862 / 0.333333 / 0.852406 / 0.524135). Counts 240/240, frozen order, 0 generation errors, EOS 100%, dataset hashes = manifest, only `adapter_dir` differs between base and fine-tuned fingerprints. Training: 300 steps (3×100), 0 skipped/non-finite, best val loss 0.007208919964531853 @ 200, reload diff 0.0, valid loss curve. No discrepancy found. Observation: `training_summary.epochs_completed` = 2 is the 0-based last-epoch index, not a bug in the run.
Error analysis (20/240 incorrect; 18 with one wrong field): intent 7, sentiment 7, product_name 6 (all on products never seen as a train label), city 1, amount 1, order_id 0; Hinglish 11/96 vs English 9/144 (within noise). Hand-written annotations flag gold ambiguity (none 3, low 7, moderate 4, high 6); two gold sentiments (test-00131, 00237) were flipped by the pre-freeze human audit and the model reproduced the pre-audit label. Three records regressed vs the base model (test-00049, 00106, 00216).
Deliverables: `docs/PHASE07_ERROR_ANALYSIS.md`, `docs/phase07_error_annotations.json`, `artifacts/analysis/phase07/{verified_evaluation,error_analysis}.json`, loss curve + training summary copies, README Results section (5 failures), tests `tests/test_phase07.py`. No retraining, no GPU inference, nothing published, no weights in Git. Local commit only; GitHub sync deferred.
Tests: `pytest tests -q` 299 passed (291 + 8 new in tests/test_phase07.py); `ruff --select F,E9` clean.

### Phase 09 — `scratch.py` (2026-12-11)
`sdpa(q, k, v, causal=False, key_padding_mask=None)`: **23 physical lines** (`wc -l scratch.py`; limit 50 incl. imports/comments), plain PyTorch, no torch attention helper. Scores in ≥float32 / float64 as given, one combined boolean mask (causal triu + (B,Sk) padding broadcast to (B,1,1,Sk)), max-subtracted softmax with `-inf` masking, zero (finite) output and finite gradients for fully masked rows, result cast back to `q.dtype`. Tests `python -m pytest tests/test_scratch.py -q` → 17 passed: hand-computed values (weights 0.669761…), causal/padding/combined, multi batch+heads, rectangular, fp32/fp64/fp16/bf16, ±300-scale logits, `gradcheck` + gradients equal to the reference autograd, comparison with `F.scaled_dot_product_attention` (test-only; its bool mask means *keep*, ours means *ignore*; reference NaN rows compared as zeros). CUDA device preservation not testable here (CPU-only torch). Closed.

### Phase 10 — `answers.md` (2026-12-11)
All four questions answered with derivations. Verified independently by `python scripts/verify_answers.py` (exit 0): Q1 closed form 65,536/49,152/49,152/65,536/131,072×3 → 622,592 per layer → **17,432,576** = PEFT on a meta-device Qwen3 with these dimensions = the number recorded by the real training run; Q2 2 and 8 equal PEFT's layer `.scaling`; Q3 variance 128 (Monte Carlo 127.5), std √128 = 11.3137, scaled variance 0.996, softmax saturation measured (30 % of unscaled 64-key rows have max weight > 0.99, Jacobian norm ≈ 0.003 vs ≈ 0.19 scaled); Q4 B=0 → output bit-identical to base, grad B ≠ 0 and grad A = 0 at step 0, grad A ≠ 0 after one update, real `merge_and_unload()` weights = W + s·B·A. Tests `tests/test_answers.py` (5). Closed.

### Phase 07 follow-up corrections (2026-12-11)
(1) Guideline §5/§8 now acknowledge the 32 `only_other_city` records (26/4/2, all `city: null`); data/hashes untouched (`freeze_dataset --verify`: 18 checked, 0 mismatch). (2) `epochs_completed` now counts completed epochs (`epochs_completed()` in src/training.py, `last_epoch_index_zero_based` added) with regression tests; the Kaggle summary (reports 2 = last 0-based index of 3 epochs) is left unchanged and explained. (3) Language-gap claim reworded (Fisher exact p = 0.16 → suggestive, not established). (4) Git audit: only the Phase 07 commit was ahead of `origin/main` per the local tracking ref (remote not contacted); no weights/archives/checkpoints/.env in tracked files or history (0 tracked `.zip/.pt/.safetensors`; largest blob 2 MB frozen data); no token/key patterns in tracked files; the only emails are the assignment contact; the executed Kaggle notebook (committed earlier by the owner in 7e65fce) contains the private HF backup repo id and the Kaggle username (no credentials) → RK-65, deferred to the Phase 11 publication audit; nothing rewritten or pushed. Kaggle archives re-hashed: unchanged.
### Phase 08 — `predict.py` (2026-12-11)
Implemented `predict.py` (exact interface; extras: `--device`, `--batch-size`, `--skip-invalid`, `--diagnostics`, `--fail-on-fallback`). Reuses `src.model_loader.load_model` (native layers, pinned revision, adapter via PEFT), `src.generation.generate` (greedy, thinking off, 128 new tokens, new tokens only), `src.parsing`, `src.schema`. Malformed-output policy P-80 (fallback object, labelled, never silent). Input validation with line numbers; atomic output; gold `output` never read (canary test). `tests/test_predict.py` → 33 passed, including an end-to-end subprocess run through the real loader/generator on a tiny random local Qwen3 with a really saved PEFT adapter.
**Real inference smoke test** (not mocked): `python predict.py --model-dir artifacts/kaggle/best_adapter_20261211T074615Z/best_adapter --input examples/fresh_complaints.jsonl --output artifacts/phase08/smoke_predictions.jsonl --diagnostics artifacts/phase08/smoke_diagnostics.jsonl --device cpu` on this laptop (CPU-only torch 2.15.0, float32; the RTX 4050 is unused because the installed torch is the CPU build): base Qwen3-1.7B@70d244cc downloaded (~4 GB), adapter loaded from the verified local folder, 5 fresh hand-written complaints (English/Hinglish, not from the dataset), **5/5 schema-valid on the first pass (`model_strict`), all finished with EOS, 0 fallbacks, 4 m 22 s total including model load**. Outputs read correctly against the messages (e.g. demo-2 Hinglish speaker: damaged_item, OD998877665544, bluetooth speaker, Jaipur, 1899; demo-5 praise: other/positive/all null). These 5 records have no gold, so this is a plumbing/sanity check, not an accuracy measurement. The frozen test benchmark was not re-run.
Not verified: loading from a real Hugging Face *adapter repo* (none published yet; Phase 11) and the CUDA path of `predict.py` itself (the evaluation ran on a CUDA T4 through the same loader/generator). Closed except those two Phase 11 checks.

### Closure of Phases 08–10 and Phase 07 follow-ups (2026-12-11)
Final verification: `pytest tests -v --durations=15` run once → **356 passed, exit code 0, 328.8 s** (log: `artifacts/phase08/full_pytest_final.log`; no failing or hanging test, slowest 34.5 s = the end-to-end tiny-model `predict.py` subprocess test; the long wall time is CPU-bound tiny-model training/recovery tests plus notebook/source-ZIP tests). `ruff --select F,E9` clean. `scratch.py` = **23 physical lines** (limit 50; earlier notes saying 22 were stale). `freeze_dataset --verify`: 18 checked, 0 mismatch. Kaggle archive SHA-256s unchanged. No weights/archives/credentials staged.
Verification scope: real **CPU** inference with the trained adapter = VERIFIED (5 fresh complaints, Phase 08). **Not tested on this machine: the CUDA path of `predict.py`** (installed torch is the CPU build; the CUDA T4 evaluation used the same loader/generator, but not the CLI). Loading from a real Hugging Face repo stays PENDING for Phase 11. The tracked executed Kaggle notebook (RK-65) is deferred to the Phase 11 publication audit. Nothing pushed; history preserved.

### Phase 11 — Hugging Face publication (2026-12-11)
Published `https://huggingface.co/AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora` (public, Apache-2.0): commit `4ed6493ee59a21cebb9ccc82c795bbc3f2f4f798`, 2026-12-11T13:03:31Z. Files (bytes): adapter_model.safetensors 69,782,384 (sha256 `8a932f6124acd0c28b1709fb704d74c0cf301c03235cc5cf5b3a1b40a26d8c74` = verified Kaggle manifest), tokenizer.json 11,422,650, README.md (model card) 6,815, LICENSE 11,558, chat_template.jinja 4,168, adapter_config.json 1,233, tokenizer_config.json 694 → 81,229,502 total (+ Hub `.gitattributes`). Pre-checks passed (authenticated owner, public, Apache-2.0, step-200 adapter, pinned revision in adapter_config). Anonymous verification (no credentials): HEAD = published commit, every file re-downloaded equals the local package. **Remote-loading smoke test:** `predict.py --model-dir <repo id>` with token env removed and implicit token disabled resolved the Hub adapter, loaded the pinned base from cache, 5 fresh complaints → 5/5 `model_strict`, 0 fallbacks, six fields, ids/order preserved, byte-identical to the Phase 08 local-adapter predictions (1 m 56 s CPU fp32). Evidence in `artifacts/phase11/`; staging dir with weights is git-ignored. No GitHub push, private backup repo untouched, no retraining, frozen test not re-run. CUDA CLI path still untested locally.

### Phase 12A — Section B publication audit (2026-12-11, read-only)
**Compliance checklist:** README (install/run/test, results, 5 failures, limits, HF link) ✓; `predict.py` exact interface (`--help` verified) ✓; `scratch.py` `sdpa(q, k, v, causal=False, key_padding_mask=None)`, 23 lines ✓ + `tests/test_scratch.py` ✓; `answers.md` Q1–Q4 ✓; `data/{train,validation,test}.jsonl` 1600/240/240 ✓; dataset generation + review docs (`DATASET_SPEC`, `ANNOTATION_GUIDELINES`, `SEMANTIC_AUDIT`, `HUMAN_AUDIT_REPORT`, `data/audit/`) ✓; base vs fine-tuned results (`artifacts/analysis/phase07/`, README) ✓; five real failures ✓; loss curve `artifacts/analysis/phase07/loss_curve.png` ✓; `requirements.txt` all `==` pins (Python 3.11.15 local, 3.11.18 Kaggle) ✓; `.env.example` names only ✓; HF link ✓. CUDA path of `predict.py` still untested locally (documented).
**Non-blocking README defects:** the "Evaluation (Phase 04)" paragraph still says "Results will appear under artifacts/baseline/ … none are claimed here", the "Dataset status" paragraph says "78 passed" and tells the reader to "complete" an audit that is complete, and the README has no short stand-alone "how the data was made" section (details are in these paragraphs and docs/) → Phase 12B wording cleanup.
**Remote/Git facts:** `git ls-remote` (anonymous, read-only) shows `main` = 9f4ccea; the GitHub repo is public (HTTP 200, API `private:false`); all 25 commits are already published. History scan: no secrets or weights; only blobs ≤ 2 MB; no ZIP/.pt/.safetensors/.env/venv ever committed. Author metadata contains the owner's gmail address on all 25 commits (public).
**Executed notebook (7e65fce):** `artifacts/kaggle/kaggle_gpu_execution_executed.ipynb` (183 KB, 1 line JSON) contains the private HF backup repo id `AbhiKesarwani/dd-sectionb-training-backup` and the Kaggle dataset owner path; no token/credential (secret scan clean; the HF token was read from a Kaggle secret and never printed). The backup repo is confirmed still **private** (read-only API check). Because the GitHub repo is already public, a history rewrite would not retract what was published and is not recommended.
Details of sizes, strategy and owner approvals: final report of Phase 12A. Nothing was modified, pushed or rewritten.

## Phase 12B (final cleanup, local commit only)
Untracked (kept locally, git-ignored): executed Kaggle notebook, `CLAUDE.md`, assignment `.docx`. Deleted local caches and the duplicate `artifacts/phase11/publication_package/` (weights copy, rebuildable). Sanitized project-root paths in `artifacts/phase08/full_pytest_final.log` and `artifacts/phase11/hf_predict_run.log`. Fixed two stale README sentences. Kept: venv, adapter, Kaggle archives, checkpoints (all ignored). Frozen data 18/18; archives unchanged; tests not rerun (356 passed reused). Not pushed; history unchanged. The executed notebook remains in history (commit 7e65fce): it holds the private backup repo id, no credentials.
