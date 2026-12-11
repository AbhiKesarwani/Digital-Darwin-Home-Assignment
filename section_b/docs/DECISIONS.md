# DECISIONS

Labels: **C** confirmed (assignment-mandated or user-approved) · **P** provisional (proposed in PRM, not yet approved/verified) · **X** rejected · **U** unresolved · **V** needs empirical verification.
As of Phase 00 the user has approved nothing beyond the PRM workflow; "C" items are those fixed by the assignment text itself.

## Confirmed (assignment-mandated)
| ID | Decision | Source |
|---|---|---|
| C-01 | Scope is Section B only; do not modify A/C | ASG/PRM |
| C-02 | Six-field output, 8 intents, 3 sentiments, null for absent, amount_inr numeric | ASG |
| C-03 | Model must be from allowed list; ≤4B only with 4-bit QLoRA | ASG |
| C-04 | LoRA/QLoRA on free T4, fp16 (not bf16) | ASG |
| C-05 | Baseline evaluated before fine-tuning, on the test set | ASG |
| C-06 | predict.py CLI exactly as specified; scratch.py `sdpa` signature; ≤50 lines | ASG |
| C-07 | Dataset ≥1500/200/200 JSONL, ≥100 hand-checked rows, in GitHub | ASG |
| C-08 | Python 3.11 + exact pinned requirements.txt (versions to be verified) | ASG |
| C-09 | One central repo; Colab is executor only; notebook orchestrates scripts | PRM workflow (user-provided) |
| C-10 | Weights on HF only, never GitHub/ZIP | ASG |

## Provisional (proposed, not yet approved)
| ID | Decision | Verify in |
|---|---|---|
| P-01 | Primary model Qwen3-1.7B; fallback Qwen3-0.6B | Phase 01 |
| P-02 | Start with FP16 LoRA; QLoRA only if memory/runtime requires | Phase 01 (measure) |
| P-03 | Dataset 1600/240/240 (≥ minimums), 200/30/30 per intent | Phase 02 |
| P-04 | "~40% Hinglish" = 40% of records code-mixed (960/640, 144/96, 144/96 EN/HI) | Phase 02 (AMB-01) |
| P-05 | Sentiment ≈ 60% neg / 30% neutral / 10% pos, no forced unnatural combos | Phase 02 |
| P-06 | Hybrid generation: programmatic scenarios → Claude Web text → validation | Phase 02/03 |
| P-07 | Scenario-family isolation across splits before text generation | Phase 02 |
| P-08 | LoRA r16/α32/dropout .05, LR 2e-4, 2–3 epochs, max_len 512, bs 2 × GA 8, AdamW, cosine, warmup .05, clip 1.0, seed 42 | Phase 05/06 |
| P-09 | Response-only loss masking incl. EOS | Phase 05 (test) |
| P-10 | Identical zero-shot prompt/decoding/parsing for base and fine-tuned; greedy decoding | Phase 04 |
| P-11 | Field F1 and exact-match definitions in EVALUATION_SPEC | Phase 04 |
| P-12 | Test set frozen after Phase 03; val used for all selection | Phase 03 |
| P-13 | Adapter (not merged) published to HF; predict.py handles adapter repos | Phase 01/08 |
| P-14 | Internal aspirational targets (JSON ≥98%, F1 ≥92%, EM ≥80%, …) — not requirements | — |

## Rejected alternatives
| ID | Alternative | Why |
|---|---|---|
| X-01 | Separate implementations in Colab and VS Code | Drift, unreproducible (PRM workflow) |
| X-02 | Relying on external LLM APIs at inference | Forbidden by ASG-implied/PRM |
| X-03 | Training/eval on test-informed prompt tuning | Contamination |
| X-04 | LangChain/RAG/FastAPI/Docker etc. | Unneeded complexity |
| X-05 | bf16 training on T4 | ASG: fp16 on T4 (T4 lacks native bf16) |
| X-06 | Counting repaired JSON as valid | Inflates metric (PRM §7) |
| X-07 | Hard-coding Python 3.12 (local default) | ASG requires 3.11 |

## Unresolved questions
| ID | Question |
|---|---|
| U-01 | AMB-01 Hinglish interpretation (final in Phase 02) |
| U-02 | Real developer name for `YourName_*` file names; GitHub/HF account names (needed Phase 11) |
| U-03 | predict.py behaviour on unparseable generation: emit all-null/`other` fallback (logged) vs. a retry; fallbacks must be reported and never counted as valid JSON |
| U-04 | Kaggle vs Colab as primary GPU (Colab-first per PRM; check weekly GPU quota / availability) |
| U-05 | Whether Sections A/C are being done concurrently by the same person (affects 2-day schedule; ZIP assembly owner) |
| U-06 | How the developer will do ≥100 genuine manual reviews (time budget; format of log) |
| U-07 | Are input/`predict.py` records possibly longer than 120 words or non-Hinglish in the hidden set? Assume robustness required |

## Needs empirical verification
- Qwen3-1.7B / 0.6B repo availability, licence, revision hash; whether Qwen3.5-* exist (AMB-08).
- Thinking vs non-thinking behaviour of Qwen3 chat template; ensure no `<think>` output pollution (disable thinking in template or train with empty think block consistently).
- LoRA target-module names for the chosen architecture.
- fp16 stability (loss NaN/overflow) with Qwen3 on T4; need fp32 LoRA weights/AMP behaviour.
- 1.7B FP16 LoRA memory on 16 GB T4 (weights ≈3.4 GB in fp16 + activations) — **not claimed to fit** until smoke-tested.
- Token-length distribution → whether max_len 512 suffices (JSON target not truncated).
- Local Python 3.11 provisioning on Windows; Colab's actual Python (not assumed 3.11).

## Phase 01A additions (2026-12-10)
| ID | Type | Decision / finding |
|---|---|---|
| P-15 | P | Pin base models by commit: Qwen3-1.7B `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, Qwen3-0.6B `c1899de289a04d12100db370d81485cdf75e47ca` (verified via HF API; Apache-2.0, ungated) |
| P-16 | P | Use `enable_thinking=False` generation prompt in train, eval and predict (official Qwen3 switch). Target = compact JSON + `<|im_end|>`, tokenized separately from the prompt (verified-local boundary-consistent) |
| P-17 | P | Precision recipe under test: base weights fp16, LoRA weights fp32 (PEFT default), `torch.autocast(fp16)` + `GradScaler`, bf16 off. Smoke test uses a manual loop; Phase 05 may use HF Trainer with the same recipe |
| P-18 | P | Do not adopt TRL or bitsandbytes unless a measured need appears (fewer dependencies) |
| P-19 | P | `requirements.txt` holds candidate pins (local-resolved); torch pinned only after Colab verification; full Colab freeze kept separately |
| C-11 | C(env) | Local project interpreter = uv-managed Python 3.11.15 in `section_b/.venv` (verified) |
| V-01 | finding | AMB-08 resolved: Qwen3.5-0.8B/2B repos exist (Apache-2.0) but use `Qwen3_5ForConditionalGeneration`; not pursued |
| V-02 | finding | Qwen3-1.7B config equals the hypothetical model in assignment Q1–Q4; keep deliverables separate, use as an independent cross-check only |
| U-08 | open | Greedy decoding deviates from the card's sampling advice for non-thinking mode; valid-JSON rate in Phase 04 will show if it matters |
| U-09 | open | Real-model fp16 stability/memory/throughput and Colab Python/torch versions — Phase 01B |

## Phase 02 additions (2026-12-10) — all PROVISIONAL until the user approves Phase 02
| ID | Type | Decision | Justification |
|---|---|---|---|
| P-20 | P | Hybrid pipeline: seeded scenarios fix ALL labels before text; the LLM only writes the message; gold entity strings = spans located in the text | labels never depend on LLM compliance; grounding is checkable |
| P-21 | P | AMB-01: "about 40% Hinglish" = 40% of records per split and per intent (light/medium/heavy code-mixing 30/45/25) | operational, measurable; documented as interpretation |
| P-22 | P | Annotation rules in docs/ANNOTATION_GUIDELINES.md (problem over remedy; explicit cancel wins; failed payment wins; ordered product for wrong_item; delivery city; target amount, not fees) | deterministic, consistent; evaluator conventions unknown (U-11) |
| P-23 | P | Sentiment proportions per intent (overall 60/30/10); subtypes may restrict moods | natural combinations, no contradictions |
| P-24 | P | intent/sentiment never null (fallback other/neutral) | assignment "null for missing" read as applying to entity fields |
| P-25 | P | Entities copied as written; leading `#` dropped from order ids; amounts normalized to numbers (integer when whole) | matches assignment example (450, "O7821") |
| P-26 | P | Scenario family = (intent, subtype, product), hashed to one split before generation; batches single-split; no example messages in prompts | prevents paraphrase/demo leakage |
| P-27 | P | 15% of products and cities held out for validation/test only (→ ~53–62% of val/test scenarios use unseen products) | measures unseen-entity generalization (hidden evaluator data will contain unseen entities); cost: val/test harder than train distribution |
| P-28 | P | Batch size 30 (70 batches for 2,080) | one Claude Web reply without truncation; manageable chat count |
| P-29 | P | Dedup: normalized exact = error; Jaccard word-3-shingles ≥0.70 cross-split = blocking until reviewed, ≥0.50 = review | lexical only; limitation documented |
| P-30 | P | New deps: pydantic 2.14.4 (+pydantic-core 2.50.5), PyYAML 6.0.4 — already present in the local 3.11 venv, verified by import/tests | strict validation + YAML config; no RapidFuzz (stdlib Jaccard suffices) |
| P-31 | P | Manual audit 120 rows, stratified; expected labels shown next to reviewer columns (not blind) | speed under deadline; risk of confirmation bias noted (RK-31) |
| P-32 | P | Hinglish heuristic thresholds: ≥3 markers and ratio ≥0.04 (tuned on pilot: light code-mix 0.05–0.10, English 0) | warning-only signal |
| P-33 | P | Removed cities Gaya, Sagar, Anand (common Hindi word / first names) | pilot exposed false city matches |
| P-34 | P | Not generated (too ambiguous to label): only-non-delivery-city, two equal problems, several equal products | avoid unreliable gold |
| X-08 | X | RapidFuzz / embedding-based dedup | extra dependency; semantic dedup would still need human confirmation |
| U-10 | open | Realize Phase 03 texts with Claude Code in-session (same subscription, no API key, same ingest checks, provenance "claude-code") instead of / in addition to Claude Web copy-paste | could cut ~4–5 h of manual work; deviates from the documented Claude Web plan → needs explicit approval |
| U-11 | open | Digital Darwin's own annotation conventions for edge cases are unknown | mitigated by keeping ambiguous constructions rare |

| P-35 | P | Phase 03 texts written directly by Claude Code (claude-sonnet-5-5), no API, no templates; batch size 50 (42 batches + probe) with checkpoint/resume manifest | resolves U-10; approved 2026-12-10 |
| P-36 | P | Unseen-product target 25% of records with a product at generation time; realised 28.5% (val) / 28.3% (test) of product records = 18.8% of all records; approved as-is, no regeneration | user approval 2026-12-10 |
| P-37 | P | Semantic audit corrections are applied by re-ingesting a new attempt (append-only log, latest accepted wins), never by editing JSONL; labels unchanged | keeps provenance reconcilable |
| P-38 | P | Language-target mismatches fixed by rewriting the message (not by relabelling metadata) | the 60/40 design must be true of the text |
| P-39 | P | F7 resolved (2026-12-10): missing accessory → amount = price of the main product/order/bundle (ANNOTATION_GUIDELINES A-5); 11 messages rewritten, labels unchanged | follows A-1 (amount at issue = product named in product_name) |
| P-40 | P | F6/F8/F9 retained: positive-tone-with-complaint (primary intent unchanged), implicit negative sentiment, and mild phrase repetition are kept; the human audit may still challenge them | user decision 2026-12-10 |
| P-41 | P | Final labels = original scenario labels + 13 human-verified overrides from the 121-record AI-assisted audit; no unverified change to unaudited records (candidates reported in HUMAN_AUDIT_REPORT §7) | user instruction; avoids silent edits |
| P-42 | P | Dataset frozen 2026-12-10 with SHA-256 manifest (`data/DATASET_MANIFEST.json`); rebuild only with `--overrides data/audit/overrides.jsonl` | reproducibility; test set frozen — never tune on it |
| P-43 | P | The audit is described as AI-assisted human verification (single reviewer, shown candidate labels), never as independent annotation or model accuracy | honesty about bias toward acceptance |
| P-44 | P | Phase 04: **strict** scoring is primary; normalized and recovered (fence-stripped) views are secondary and always labelled; AMB-03 field F1 = micro over six fields × records (null/null excluded); AMB-04 = same zero-shot prompt for baseline and fine-tuned | user Phase 04 instruction; pending final approval at the Phase 04 gate |
| P-45 | P | One prompt module (`src/prompts.py`, version `extract-v1`) built from the annotation guidelines, no dataset examples; `scripts/gpu_smoke_test.py` prompt left untouched | avoids leaking train/test text; one source for baseline and fine-tuning |
| P-46 | P | Greedy decoding, left padding, thinking disabled, new-token-only decode; `max_new_tokens=128` and `batch_size=8` are provisional (validation only) | fairness/determinism; fp16 batch numerics may differ from batch size 1 |
| P-47 | P | Test split needs `--confirm-test` and is logged in `artifacts/test_run_log.jsonl`; dataset hashes verified before every run | enforces no tuning on test (EVALUATION_SPEC §6) |
| P-48 | P | Phase 04 local implementation and evaluation methodology (strict primary) approved by user 2026-12-10; real baseline numbers still pending (04.14) | closes the implementation gate, not the baseline gate |
| P-49 | P | Resume/rescore guarded by `run_fingerprint.json` (model revision, adapter, dtype, device, prompt, split hash, generation settings); any mismatch ⇒ refuse | prevents mixing predictions from different configurations |
| P-50 | P | Generation diagnostics (EOS vs max_new_tokens truncation) are reported with every run; `batch_size=8`, `max_new_tokens=128` stay provisional until Colab validation | truncation would silently depress strict metrics |
| P-51 | P | Phase 05 pipeline development may proceed before the real baseline; actual training (Phase 06) must follow the real baseline (04.14) | removes an unnecessary local dependency; keeps baseline-before-training |
| P-52 | P | Training framework: plain PyTorch loop (no HF Trainer / TRL / accelerate wrapper), reusing the Phase 01 recipe (P-17) | full control of masking, token-weighted accumulation, fingerprinted resume and gates with no extra dependency |
| P-53 | P | max_seq_len 768 (provisional) instead of 512: measured lengths 528–709 tokens with the approved extract-v1 prompt; no truncation is allowed. Prompt is NOT shortened (same prompt as baseline, AMB-04) | measured; 512 would truncate every example |
| P-54 | P | Loss = summed CE over supervised tokens / supervised tokens in the whole accumulation window (token-weighted: equals one big batch in exact arithmetic with dropout off; numerically close only under floating point/fp16, and statistically (not bitwise) equivalent when LoRA dropout > 0 because each micro-batch draws its own mask — corrected 2026-12-11); validation loss token-weighted; best adapter = lowest validation loss; early stopping off by default | avoids bias of mean-of-micro-batch-means with dynamic lengths |
| P-55 | P | Production training gates: dataset hashes; Phase 01B smoke-test evidence for the same model/revision covering micro_batch × max_seq_len; complete baseline (validation + test) for same model/revision/data/prompt; Python ≥ 3.11; CUDA + fp16. `--diagnostic` bypasses, writes to `artifacts/training_diagnostic/` (git-ignored) and is labelled non-production | enforces baseline-before-training (R13) and evidence-before-GPU-spend |
| P-56 | P | Resume only from atomic, COMPLETE-marked checkpoints whose fingerprint (model/data/lora/training/prompt config, train/val SHA-256, prompt + chat-template SHA-256, vocab, mode) matches; checkpoints hold LoRA tensors + optimizer + scheduler + scaler + RNG; keep 2; weights never committed | safe Colab disconnect recovery without mixing runs |
| P-57 | P | matplotlib added (candidate pin 3.11.2, provisional) solely for loss_curve.png; preinstalled on Colab | assignment requires a saved loss curve |
| P-58 | P | The production GPU gate demands evidence for exactly the selected shape: smoke micro-batch, grad-accum, grad-checkpointing and LoRA settings equal to the training config, max_len ≥ max_seq_len; fallbacks (1×16, grad-ckpt) require their own smoke run | memory evidence for a lighter config must never approve a heavier one |
| P-59 | P | Checkpoints and the best adapter are integrity-verified (SHA-256 manifest) after writing and before use; Drive writes are not assumed atomic; resume uses the newest intact checkpoint and quarantines the rest | disconnects can leave partial copies |
| P-60 | P | The best adapter is kept outside the rotating checkpoint set, replaced via swap-safe rename, and reconciled with the trainer state on resume (newer-but-better adopted; missing/corrupt/inconsistent ⇒ abort) | best-checkpoint selection must survive rotation and interruptions |
| P-61 | P | Colab source is imported from a manually uploaded source ZIP (built by `scripts/make_source_zip.py`, embedded per-file SHA-256 manifest, commit, dirty flag) by default; GitHub import only for pushed full-hash commits, no credential retries | Phase 04/05 commits are local-only; identity must be verifiable |
| P-62 | P | Notebook only orchestrates; logic lives in `scripts/colab_support.py` (tested locally); all commands run in one Python 3.11 venv (uv → deadsnakes → explicit non-compliant option) | Colab default Python was 3.13 |
| P-63 | P | Memory profiles `2x8`, `1x16`, `1x16_gc`, `0.6b`; each needs its own smoke run; `0.6b` needs explicit user approval | gate compares exact shape |
| P-64 | P | Test-split baseline requires `inference_approval.json` (settings fingerprint from the validation run); mismatch refused | no tuning on test |
| P-65 | P | Evidence is written directly into persistent storage (Drive, else TEMPORARY local); export archives are size-capped, secret-scanned, weights only in adapter/checkpoint archives | recoverability without leaking secrets |
| P-66 | P | Hub kernels (`kernels-community`, downloaded at runtime by transformers 5.x) are disabled everywhere; native PyTorch layers for training, validation, reload checks and evaluation, enforced by `assert_no_hub_kernels`; smoke evidence must show `native_layers_no_hub_kernels` | identical numerics between training and reloaded/evaluated model; no unpinned remote code (Phase 01B failure) |
| P-67 | P | Adapters record the pinned base revision (`LoraConfig(revision=...)`) and are saved with `save_embedding_layers=False` (embeddings never adapted) | PEFT 'auto' mode queried the unpinned `main` branch |
| P-68 | P | Fixes are delivered to a live Colab runtime as a minimal patch ZIP whose apply step proves the base snapshot, writes atomically and re-verifies the full target manifest (identical tree hash to a full ZIP of the target commit) | no runtime restart, no weight re-download, source identity preserved |
| P-69 | P | Production training requires a VERIFIED external backup (Drive folder or private HF repo): checked by write/read-back before training, every verified checkpoint + best adapter mirrored and re-verified; temporary-only storage only via the explicit `--allow-temporary-storage` | the first production run was lost with the temporary runtime |
| P-70 | P | Optional post-optimization steps (loss curve) can never destroy completed work: finalization is ordered (records → backup → plot → reload check → summary), idempotent, and re-runnable with `--finalize-only` (no optimizer step); `complete` requires curve + reload check | plotting crash after 300/300 steps |
| P-71 | P | Headless + unbuffered subprocesses: MPLBACKEND=Agg forced before matplotlib import; stdout/stderr line-buffered in the scripts and PYTHONUNBUFFERED in the notebook | inherited Colab backend crashed the import; 27 min of invisible output |
| P-72 | P | Archived T4 evidence is reused only through the unchanged production gates plus an environment-lock comparison (`check-compat`); otherwise the smoke test / baseline are re-run (test exactly once) | no gate weakening, no unnecessary test runs |
| P-73 | V | torch==2.15.0 pinned (with the other verified versions) from the Colab T4 environment lock | Phase 01C |
| P-74 | P | Kaggle notebook is generated from the Colab master by substituting platform cells only (asserted); fine-tuned evaluation D4–D7 uses the baseline approval file and frozen settings; the fine-tuned test split is generated once | minimal change, one codebase |
| P-75 | P | Kaggle storage: external backup = private HF repo (token from a Kaggle secret); venv and run dir in `/tmp`, exports in `/kaggle/working` | Drive does not exist on Kaggle; keep saved output small |
| P-76 | V | Kaggle T4 run accepted as the Phase 06 training evidence after archive hashes matched the notebook export, every manifest entry verified and metrics were recomputed from raw predictions; originals kept, weights/notebook/archives git-ignored | Phase 07 |
| P-77 | P | Error annotations (category, explanation, gold ambiguity) are hand-written in `docs/phase07_error_annotations.json` from message + gold + prediction + guidelines; explanations are hypotheses, not claims about model internals; gold labels are never changed after seeing predictions | honesty, no test tuning |
| P-78 | P | The executed Kaggle notebook is not committed (contains private repo id and absolute paths); only a redacted gate log is kept in `artifacts/kaggle/notebook_gate_log_*.json`; `run_metadata.json` copies containing the private backup repo id stay git-ignored (originals remain inside the archives) | privacy |
| P-79 | P | README failure examples cover distinct modes: distractor amount (test-00009), ordered-vs-received product (00094), non-delivery city (00175), audit-flipped sentiment (00131), intent boundary (00074) | diversity requirement |
| P-80 | P | predict.py malformed-output policy (resolves U-03): strict schema-valid → as is; JSON found in fences/prose → used and labelled `model_recovered`; otherwise a FALLBACK object (other/neutral/all entities null) labelled `fallback_*`, counted, reported on stderr and in `--diagnostics`; never counted by the evaluation metrics; `--fail-on-fallback` for strict callers | one line per input is required; nothing invented; honesty about non-predictions |
| P-81 | P | predict.py accepts local adapter / local merged / Hub repo id (adapter or merged, detected from the file list); adapters use the pinned base revision unless adapter_config records another; inference defaults (batch 8, 128 new tokens, greedy, thinking off) are the approved evaluation protocol and not exposed except batch size | protocol equivalence |
| P-82 | P | `sdpa` accumulates in ≥float32 and casts back to q.dtype; masks are combined as one boolean; fully masked rows return 0 (denominator guard instead of clamp, so gradients stay finite); causal = top-left aligned (query i sees keys 0..i) | assignment contract + numerical safety |
| P-83 | P | `training_summary.epochs_completed` now counts fully completed epochs (new `last_epoch_index_zero_based` keeps the old value); the Kaggle evidence is unchanged (reported 2 = 0-based index of the last of 3 epochs) | reporting correctness, evidence preserved |
| P-84 | P | Annotation guideline corrected: 32 frozen records (26/4/2) have only a non-delivery city and are labelled `city: null`; data and hashes untouched | documentation matched to data |
| P-85 | P | Language-gap wording: Hinglish 11/96 vs English 9/144 wrong (Fisher exact p = 0.16) is "suggestive, not established", not "within noise" | do not over- or under-claim |
| P-86 | P | Correction to P-78: `artifacts/kaggle/kaggle_gpu_execution_executed.ipynb` was already committed by the project owner (7e65fce); it contains the private HF backup repo id and the Kaggle dataset owner name, no credentials. History is not rewritten; see RK-65 | audit result |
| P-87 | P | Published only the adapter (+ tokenizer/chat-template copies, LICENSE, model card) at the pinned base revision; the base tokenizer is what `predict.py` uses; no merged model (keeps ~70 MB, avoids fp16 merge rounding) | size, fidelity to evaluated model |
| P-88 | P | Apache-2.0 for the adapter repo, matching the Qwen3 base license; LICENSE text included | requirement |
