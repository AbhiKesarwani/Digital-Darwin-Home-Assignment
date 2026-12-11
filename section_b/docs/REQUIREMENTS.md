# REQUIREMENTS — Traceability Matrix

Source key: **ASG** = original assignment .docx (read and verified in Phase 00); **PRM** = Master Prompt 00 (not in ASG; engineer-added);
Class: **M** mandatory (ASG-explicit), **M\*** mandatory by implication, **O** optional/engineering.
Status values: NOT STARTED / IN PROGRESS / DONE / VERIFIED. All are NOT STARTED unless noted (Phase 00 produces documentation only).

## Matrix

| ID | Requirement | Source | Class | Deliverable | Acceptance criteria | Verification | Status |
|----|-------------|--------|-------|-------------|---------------------|--------------|--------|
| R01 | Output JSON has exactly six fields: intent, sentiment, order_id, product_name, city, amount_inr | ASG §B | M | schema in `src/schema.py`, data, predict | No extra/missing keys in every data row and prediction | Schema validator + tests | IMPLEMENTED (src/schema.py strict pydantic; tests/test_schema.py) — data not yet generated |
| R02 | intent ∈ {late_delivery, missing_item, damaged_item, wrong_item, refund_status, payment_issue, cancel_order, other} | ASG §B | M | schema, data | Every label in set; all 8 present in all splits | Dataset validator | NOT STARTED |
| R03 | sentiment ∈ {positive, neutral, negative} | ASG §B | M | schema, data | Every label in set | Dataset validator | NOT STARTED |
| R04 | Absent information is `null` | ASG §B | M | data, annotation rules | Null used (never "", "N/A", "none") | Validator + manual review | NOT STARTED |
| R05 | `amount_inr` is a JSON number (not string) or null | ASG §B | M | schema, parser | `isinstance(int/float)`, not bool | Unit tests | IMPLEMENTED (strict number/null; tests) |
| R06 | Input message 30–120 words, ~40% Hinglish | ASG §B | M | data | Word-count range enforced; Hinglish interpretation fixed in Phase 02 (AMB-01) | Dataset analysis report | IN PROGRESS (rule fixed: 40% records per split+intent; word-count enforced by ingest/validate; pilot verified) |
| R07 | Own dataset JSONL: ≥1,500 train, ≥200 val, ≥200 test (PRM target 1600/240/240) | ASG §B | M | `data/{train,validation,test}.jsonl` | Counts ≥ minimums; originality | `analyze_dataset.py` counts | IN PROGRESS (pipeline + targets implemented and pilot-tested; full data = Phase 03) |
| R08 | Row format `{"id","input","output"}`, unique ids | ASG §B | M | data | Parses; ids unique across splits | Validator | NOT STARTED |
| R09 | ≥100 rows checked by hand by the developer (LLM/automated checks don't count) | ASG §B | M | `data/audit/` inspection log | ≥100 genuinely human-reviewed ids logged by the developer | Developer attestation + log | IN PROGRESS (audit sheet/summarize tooling implemented; review itself = developer, Phase 03) |
| R10 | README explains how data was made | ASG §B | M | README section | Methodology, generator, validation, review, limits stated | Review | NOT STARTED |
| R11 | All datasets uploaded to GitHub (also in ZIP unless >25 MB) | ASG Submission | M | GitHub repo | Files visible in public/accessible repo | Clean clone check | NOT STARTED |
| R12 | Works on Digital Darwin's own unseen data in same format | ASG §B | M | predict.py robustness | Handles missing `output`, extra whitespace, edge text; never crashes whole run | Tests incl. hidden-case simulation | NOT STARTED |
| R13 | Base model (no fine-tuning) evaluated on test set **first** | ASG §B | M | `artifacts/baseline/` | Raw predictions + metrics saved, timestamped before training | Artifacts + git/Drive timestamps | VERIFIED (base test + validation run on a Colab T4 2026-12-10 before any training; production gate enforced it; recomputed in Phase 07) |
| R14 | Model ∈ allowed list; ≤4B only with 4-bit QLoRA | ASG §B | M | model decision (Phase 01) | Selected model on list; quantization rule respected | Config review | IN PROGRESS (candidate Qwen3-1.7B/0.6B both allowed; licences verified; not user-approved) |
| R15 | Fine-tune with LoRA/QLoRA on free Colab/Kaggle T4 | ASG §B | M | train script, notebook, logs | Training actually ran on T4; evidence of GPU in logs | Logged `nvidia-smi` + trainer log | VERIFIED (LoRA trained on a Kaggle T4 2026-12-11, 300/300 steps; GPU info + logs in `artifacts/kaggle/evidence_20261211T074615Z/`, `training_run_…/`; Phase 07) |
| R16 | fp16 on T4, not bf16 | ASG §B | M | training config | `fp16=True`, `bf16=False`; logged | Config + log | VERIFIED (fp16 autocast + GradScaler; `amp_fp16: true` in training_summary.json; bf16 rejected by config validation) |
| R17 | Loss curve saved | ASG §B | M | `artifacts/.../loss_curve.png` + raw log | Plot from actual trainer_state log | File inspection | VERIFIED (real curve from the 300-step history: `artifacts/analysis/phase07/loss_curve.png`; PNG valid, history = train log) |
| R18 | Fine-tuned model or LoRA adapter on Hugging Face; link sent | ASG §B/Submission | M | HF repo | Repo public/accessible; loadable | Load via predict.py from HF id | VERIFIED (public adapter repo published; anonymous download = local package; loaded by predict.py from the repo id) |
| R19 | CLI `python predict.py --model-dir X --input I --output O` | ASG §B | M | `predict.py` | Exact flags; exit 0 on success | CLI integration test | VERIFIED (33 tests + real CPU smoke test with the trained adapter on 5 fresh complaints, `artifacts/phase08/`) |
| R20 | `--model-dir` accepts local folder or HF repo (incl. adapter) | ASG §B | M | `predict.py` | Both work | Tested both (local + HF) | VERIFIED (local adapter, local merged tiny model, and the real Hub repo id) |
| R21 | One output line per input row, same order, `{"id","output"}`; ids preserved | ASG §B | M | `predict.py` | N out lines for N in lines, order identical | Test | VERIFIED (tests: order/id preservation over multiple batches) |
| R22 | Input `output` may be missing; never used as feature | ASG §B / PRM | M | `predict.py` | Works with/without gt; code path never reads gt | Test + code review | VERIFIED (tests: gold canary never reaches the generator; works with/without `output`) |
| R23 | Inference has no external LLM API dependency | PRM (implied by ASG) | M\* | predict.py | No network LLM calls (HF download only) | Code review | VERIFIED locally (no network LLM calls; only Hub downloads of the base model/adapter) |
| R24 | `scratch.py` has `sdpa(q, k, v, causal=False, key_padding_mask=None)` exact name/signature | ASG §B | M | `scratch.py` | Importable; signature matches | Test (`inspect.signature`) | VERIFIED (`scratch.py`, signature test) |
| R25 | Plain PyTorch, ≤50 lines; no `F.scaled_dot_product_attention` in implementation | ASG §B / PRM | M | `scratch.py` | Line count ≤50; no delegation | Line count + grep | VERIFIED (23 physical lines; source contains no torch attention helper; test) |
| R26 | Shapes (B,H,Sq,D)/(B,H,Sk,D); mask (B,Sk) bool True=ignore; causal: query i sees keys 0..i; returns (B,H,Sq,D) | ASG §B | M | `scratch.py` | Matches torch reference within tolerance | `tests/test_scratch.py` | VERIFIED (`tests/test_scratch.py`: shapes, mask semantics, causal, vs torch reference) |
| R27 | Own tests for sdpa | ASG §B | M | `tests/test_scratch.py` | Pass; cover causal, padding, grads, stability | pytest | VERIFIED (`tests/test_scratch.py`, 17 tests) |
| R28 | Q1: LoRA params per layer and total (`answers.md`, with working) | ASG Q | M | `answers.md` | Correct arithmetic shown | Independent script check | VERIFIED (`answers.md` Q1, 17,432,576; scripts/verify_answers.py) |
| R29 | Q2: alpha/r and alpha/√r | ASG Q | M | `answers.md` | Both factors derived with working (to be computed and independently checked in Phase 10) | Check | VERIFIED (`answers.md` Q2: 2 and 8) |
| R30 | Q3: why divide by √d_k; std of q·k at head size 128 | ASG Q | M | `answers.md` | Variance argument; std = √128 ≈ 11.31 before scaling | Check | VERIFIED (`answers.md` Q3: var 128, std 11.3137) |
| R31 | Q4: why B=0 init; what `merge_and_unload()` does | ASG Q | M | `answers.md` | Correct explanation | Review | VERIFIED (`answers.md` Q4) |
| R32 | README table: base vs fine-tuned — share valid JSON, field F1, exact match | ASG §B | M | README | Real numbers from saved artifacts | Cross-check vs artifacts | IMPLEMENTED (README "Results (Phase 07)" generated from `artifacts/analysis/phase07/*.json`, recomputed from raw predictions; final README re-check in Phase 11/12) |
| R33 | README explains how both models were tested + commands | ASG §B | M | README | Reproducible commands | Run them | NOT STARTED |
| R34 | 5 genuine wrong-prediction examples with explanations | ASG §B | M | README, `artifacts/reports` | Real failures from test preds, unaltered | Trace to raw preds | IMPLEMENTED (5 of the 20 incorrect test records in README; full list in `docs/PHASE07_ERROR_ANALYSIS.md`; ids trace to raw_predictions.jsonl) |
| R35 | README explains how models were tested on Hugging Face | ASG Submission | M | README | Section present, matches real procedure | Review | IMPLEMENTED (README "Quick start": how the models were tested incl. the Hugging Face loading check) |
| R36 | `section_b/README.md` with install, run, test | ASG Submission | M | README | Fresh-user instructions work | Clean-env run | NOT STARTED |
| R37 | `requirements.txt` with exact versions, Python 3.11 | ASG Submission | M | requirements.txt | All `==`; installs on 3.11 | Clean venv install | IN PROGRESS (candidate `requirements.txt`; local 3.11.15 venv verified; Colab verification + torch pin pending) |
| R38 | `.env.example` with names only | ASG Submission | M | `.env.example` | No values | Inspection | DONE (Phase 00; re-verify in Phase 12) |
| R39 | `answers.md` in `section_b/` | ASG Submission | M | file | Present | ls | DONE (`answers.md` present; final packaging check in Phase 12) |
| R40 | No venv, `.git`, keys, passwords, weights, caches in ZIP | ASG Submission | M | ZIP | Content audit clean | Scripted ZIP listing | IN PROGRESS (Phase 12B: tracked tree audited, no venv/keys/weights/caches; final ZIP not yet built) |
| R41 | ZIP `YourName_code.zip` with `section_a/` and `section_b/` (overall); data may be excluded if >25 MB, stated in email | ASG Submission | M | ZIP | Size checked | Final audit | NOT STARTED |
| R42 | GitHub link, same code + all data, openable; weights NOT on GitHub | ASG Submission | M | repo | Accessible logged-out | Browser check | IN PROGRESS (Phase 12B: local commit ready; owner pushes manually, logged-out check pending) |
| R43 | Hugging Face link to fine-tuned model | ASG Submission | M | HF repo | Accessible | Browser/`from_pretrained` | VERIFIED (https://huggingface.co/AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora, public) |
| R44 | Deadline 12 Dec 2026 22:00 IST (whole assignment) | ASG | M | — | Email sent before deadline | — | AT RISK (see RISK RK-21) |
| R45 | Single email, subject "Home Assignment - Your Name", to the thread / priyam.yadav@digitaldarwin.ai | ASG Submission | M | email | Includes ZIP, Section C docx, GitHub, HF links | Manual (user) | NOT STARTED |
| R46 | Required metrics also: schema validity, per-field acc, intent/sentiment macro F1, hallucination rate, EN vs HI split, confusion matrices | PRM | O | `evaluation/` | Computed from raw preds | Tests | IMPLEMENTED (Phase 04 evaluation/metrics.py; tested) |
| R47 | Raw model output kept separate from any repaired output; repaired outputs not counted as valid JSON | PRM | O (policy) | evaluate/predict | Two metrics views | Tests | IMPLEMENTED (strict vs recovered views; tested) |
| R48 | Dataset fingerprints/hashes, scenario-family split isolation, dedup/leakage checks | PRM | O | `data/audit/` | Reports with zero cross-split leakage | Scripts | NOT STARTED |

**Mandatory count:** R01–R45 = 45 requirements (44 ASG-explicit M, 1 M\* [R23]). R46–R48 are PRM-added optional/policy. Phase 00 status: 1 DONE (R38 draft), 1 AT RISK (R44), the rest NOT STARTED.

## Ambiguities (to be resolved; see DECISIONS.md)
- **AMB-01** "about 40% Hinglish": 40% of messages code-mixed vs. 40% of tokens/words Hinglish within messages. Provisional: 40% of records Hinglish. Resolve in Phase 02.
- **AMB-02** Does "100 rows by hand" mean 100 in total or per split? ASG says "at least 100 rows"; provisional: ≥100 total, sampled across all splits, stratified.
- **AMB-03** Field F1 definition is not given by ASG; defined in EVALUATION_SPEC §10 and implemented in `evaluation/metrics.py` (strict primary; final approval at Phase 04 gate).
- **AMB-04** Whether base model "valid JSON" may use few-shot prompting; implemented: same zero-shot instruction prompt (`src/prompts.py`, extract-v1) for baseline and fine-tuned (fairness); final approval at Phase 04 gate.
- **AMB-05** ASG says "Use Python 3.11" for the ZIP; local default is 3.12.7 (see PROGRESS).
- **AMB-06** Submission needs the developer's real name for file names (`YourName_code.zip`).
- **AMB-07** Whether `answers.md` expects counts including/excluding the LoRA-A/B detail for GQA k/v dims (resolved by arithmetic in Phase 10: k,v out-dim = 8×128 = 1024).
- **AMB-08** Whether Qwen3.5-* variants actually exist/are loadable with a stable transformers release — verify in Phase 01 (do not assume).

- **DS-01 (Phase 03)** Final dataset: 2,080 records (1600/240/240), balanced intents, 60/40 English/Hinglish *in the actual text*, 30–120 words, strict schema, 0 blocking validation errors, 0 exact/cross-split near duplicates, 0 scenario-family overlap, complete batch provenance. Status: met by automated checks; human review (03.19) and freeze (03.20) pending.
- **DS-02 (Phase 03 freeze)** Final dataset = 1600/240/240 with 13 human-verified overrides, frozen by SHA-256 manifest. Status: met 2026-12-10 (see HUMAN_AUDIT_REPORT.md). Audit was AI-assisted verification of 121 records, not full human annotation.

### Phase 05 traceability (2026-12-10)
R15/R16/R17 → `src/training.py`, `src/training_data.py`, `src/collator.py`, `scripts/train.py`, `configs/training.yaml`; tests `tests/test_training*.py`, `tests/test_train_cli.py`. R13 ordering (baseline before fine-tuning) is enforced by the production baseline gate in `scripts/train.py`. Test split never used for training/selection: config validation + `prepare_split` refusal + leakage guard (tested). Nothing GPU-verified yet.

### Phase 07 traceability (2026-12-11)
R13/R15/R16/R17 VERIFIED, R32/R34 IMPLEMENTED from the Kaggle T4 evidence: `scripts/verify_kaggle_evidence.py` (archive integrity), `scripts/phase07_analysis.py` (independent recomputation + error analysis), `scripts/phase07_report.py`, `tests/test_phase07.py`. Hugging Face upload (R18/R43) and everything from Phase 08 on remain NOT STARTED.

### Phase 11 traceability (2026-12-11)
R18/R20/R43 VERIFIED via `scripts/phase11_publish.py`, `artifacts/phase11/*`; R42 (GitHub) still NOT STARTED.
