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
