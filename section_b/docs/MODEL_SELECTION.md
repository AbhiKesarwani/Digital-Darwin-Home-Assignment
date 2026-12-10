# MODEL SELECTION (Phase 01A — research complete, GPU evidence PENDING)

Legend: **[DOC]** documented fact with source · **[VERIFIED-LOCAL]** observed by me on the Windows machine · **[EST]** engineering estimate · **[PENDING-GPU]** needs T4 evidence.
Status: **recommendation is provisional.** Nothing here is final until Phase 01B/01C evidence and user approval.

## 1. Candidates
| | Qwen3-1.7B (primary) | Qwen3-0.6B (fallback) | Qwen3.5-2B / 0.8B (not pursued) |
|---|---|---|---|
| Repo | `Qwen/Qwen3-1.7B` | `Qwen/Qwen3-0.6B` | `Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-0.8B` |
| Commit (HF API, 2026-12-10) **[VERIFIED-LOCAL]** | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | `c1899de289a04d12100db370d81485cdf75e47ca` | `15852e8c…`(2B), `2fc06364…`(0.8B) |
| Licence **[DOC]** | Apache-2.0 (card metadata + LICENSE file) | Apache-2.0 | Apache-2.0 (card metadata) |
| Gated? | No | No | No |
| Architecture **[DOC]** | `Qwen3ForCausalLM` | `Qwen3ForCausalLM` | `Qwen3_5ForConditionalGeneration` (multimodal wrapper) |
| Params (safetensors total, HF API) | 2,031,739,904 (card: "1.7B"; 1.4B non-embedding; embeddings tied) | see card (hidden 1024, MLP 3072, 28 layers) | 2.27B / 0.87B |
| Weights shipped as | BF16 | BF16 | BF16 |
| FP16 weights **[EST]** | on-disk 4.06 GB (2.03B params as counted by HF API, bf16 files: 3.44+0.62 GB **[VERIFIED-LOCAL]**); in memory ≈3.4 GB (1.72B params = 1.41B non-embedding + 0.31B embedding, if the tied lm_head is loaded once; the smoke test reports the real count) | ≈1.2–1.5 GB | — |
| On assignment's allowed list | Yes | Yes | Yes |

Sources: HF API `https://huggingface.co/api/models/<repo>`; model card `https://huggingface.co/Qwen/Qwen3-1.7B` (README at the pinned commit); `config.json` at the pinned commit; Qwen3 tech report arXiv:2505.09388 (linked from card tags).

Qwen3.5 repos exist (AMB-08 resolved: they exist and are Apache-2.0). They use a multimodal-wrapper architecture (`Qwen3_5ForConditionalGeneration`) that I did not inspect further: more moving parts (processor, newer transformers support, LoRA module naming) for no known benefit; **not pursued, no weights downloaded**. Revisit only if both Qwen3 models fail.

## 2. Facts about Qwen3-1.7B relevant to the task
- **[DOC] Multilingual:** the model card/report state Qwen3 supports 119 languages and dialects; Hindi is covered. Hinglish (Roman-script Hindi-English mix) is **not** explicitly documented — suitability is **unverified** and is exactly what fine-tuning addresses; baseline (Phase 04) will measure it.
- **[DOC] Thinking switch:** `enable_thinking=True` (default) / `False` in `tokenizer.apply_chat_template`; with `False` "the model will not generate think content and will not include a `<think>...</think>` block" and soft switches `/think` `/no_think` are not valid. Card recommends **against greedy decoding in thinking mode**; for non-thinking it suggests T=0.7, top-p 0.8 (sampling). We will use greedy decoding for determinism (a deliberate deviation from card advice; effects on repetition measured in Phase 04 via valid-JSON rate). [DOC lines in card README ~L113–214, L275]
- **[DOC] transformers ≥ 4.51** required for `qwen3` (card).
- **[DOC/VERIFIED-LOCAL] Config (pinned commit):** hidden 2048, 28 layers, 16 query heads, 8 KV heads (GQA), head_dim 128, MLP 6144, vocab 151,936, tied embeddings, max positions 40,960, no attention bias, rope_theta 1e6.
- **Important observation:** these dimensions are **identical** to the hypothetical model in the assignment's Q1–Q4 (hidden 2048, 28 layers, 16/8 heads, head 128, MLP 6144). The assignment's math question is therefore *numerically the real Qwen3-1.7B shape*. Per project rule these remain separate deliverables: `answers.md` is computed in Phase 10 from the stated numbers; here the smoke test independently computes the LoRA parameter count from actual modules and compares with PEFT. For r=16 the closed-form helper (unit-tested) gives 622,592 per layer / 17,432,576 total — the T4 run must report the same **actual** number from PEFT, as an extra cross-check, not as the Q1 answer.

## 3. Tokenizer & chat template **[VERIFIED-LOCAL]** (tokenizer files only, pinned commit)
- EOS = `<|im_end|>` (id 151645); pad = `<|endoftext|>` (151643) — pad ≠ EOS (good for masking); BOS none; default padding side right; chat template sha256 recorded in `model_metadata.json` at GPU run.
- `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n`. With default (thinking enabled) it ends with `<|im_start|>assistant\n` (model would then open its own think block).
- Rendering a *full* conversation (with assistant turn) always inserts the empty think block before the final assistant text, in both modes. Therefore: **train and infer with the exact same `enable_thinking=False` generation prompt, and build the target as JSON + `<|im_end|>` tokenized separately** (verified: separate vs joint tokenization produce identical ids for the diagnostic examples at the boundary). This makes response-only masking exact and EOS-supervised.
- Do **not** manually strip `<think>` tags as a substitute for disabling thinking (not equivalent; the template flag is the official mechanism).
- Token density (6 temporary diagnostic examples, not dataset rows): user text ≈ 1.64 tokens/word (EN+Roman Hinglish mix), system prompt ≈ 46 tokens, JSON target + EOS ≈ 55–70 tokens, whole example 124–171 tokens. **[EST]** a 120-word complaint ≈ 200–260 tokens ⇒ total ≲ 400, so max_len 512 looks sufficient; **re-verify on real data in Phase 03/05** (truncation is reported, never silent).

## 4. LoRA targets
`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` — names are the standard Qwen3 names **[DOC: Qwen3 modeling in transformers]**; presence/dimensions are asserted at runtime by the smoke test (`target_modules_found` in `model_metadata.json`) **[PENDING-GPU for the real model]**; shape logic was exercised locally on a tiny random Qwen3 config only.

## 5. Memory/runtime expectations (ESTIMATES — not claims)
- Weights ≈3.2 GiB fp16 in memory (≈3.8 GiB if lm_head is materialized separately — the run will show which); LoRA r=16 params 17.4M fp32 = 0.065 GiB; grads + AdamW states ≈ 0.19 GiB.
- **Update 2026-12-11:** training now uses max_seq_len 768 (measured 528–709 tokens, DECISIONS P-53), so the 512-token figures below are superseded; memory is NOT a simple 1.5× — only the activation/logit terms scale with tokens, weights and optimizer states do not — and the real peak is unmeasured until the 2×768 smoke test.
- Dominant unknown: activations + logits (vocab 151,936 × 2 × 512 tokens ≈ 156 M logits per micro-batch → ~0.6 GiB fp32 + more for loss/grad). **[EST]** peak ≈ 7–12 GiB at micro-batch 2 × 512 without gradient checkpointing, i.e. probably within the T4's ~15 GiB usable, with possible tightness. **[PENDING-GPU]** — the script measures natural-length and worst-case (2×512) peak memory. Fallbacks in order: micro-batch 1 → `--grad-ckpt` → Qwen3-0.6B → (only if justified) 4-bit QLoRA.
- Throughput on T4 (65 TFLOPs fp16 peak, realistically far less): unknown; measured by script; full-run duration extrapolated and labelled as an estimate.

## 6. Recommendation (PROVISIONAL, pending GPU evidence)
Qwen3-1.7B + FP16 LoRA (r16/α32, all 7 projections, non-thinking template), in line with the decision rules in the Phase 01 spec:
1. Allowed by the assignment; Apache-2.0; ungated; pinned commit known.
2. Architecture/tooling well supported (`qwen3` in transformers; standard PEFT module names).
3. Plain FP16 LoRA avoids bitsandbytes (extra dependency + Colab binary risk); QLoRA only if memory measurements demand it.
4. Fallback: Qwen3-0.6B, same code path (`--model-id`/`--revision`).
Deadline note: 1.7B is ~3× slower per token than 0.6B; if the measured full-run estimate (3 epochs × 1,600 rows) is > ≈2 h on T4 or Colab sessions prove unreliable, switch to 0.6B.

## 7. Open items
- Real-model T4 evidence (all `[PENDING-GPU]` rows).
- fp16 numerical stability of Qwen3 (weights are bf16-native): smoke test checks finite loss/grad; long-run stability checked in Phase 06.
- Hinglish baseline quality (Phase 04).
- TRL not adopted; Phase 05 will use a plain Trainer/custom loop (no extra dependency) unless a concrete need appears.
