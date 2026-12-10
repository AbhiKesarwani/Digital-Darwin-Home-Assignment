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
