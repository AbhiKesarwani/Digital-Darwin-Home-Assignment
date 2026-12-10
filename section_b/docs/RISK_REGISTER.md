# RISK REGISTER

Qualitative only (no unsupported probabilities). Severity/Likelihood: Low / Med / High. Status as of Phase 00 (all Open unless noted).

| ID | Risk | Sev | Lik | Mitigation | Detection | Contingency | Status |
|---|---|---|---|---|---|---|---|
| RK-01 | Synthetic dataset leakage (near-duplicate scenarios across splits) | High | Med | Family→split isolation before generation; dedup (exact/normalized/RapidFuzz) | Cross-split similarity report | Drop/regenerate offending rows; re-freeze | Open |
| RK-02 | Incorrect synthetic annotations (text doesn't support label) | High | High | Validator (entity-in-text), spec rules, human review ≥100, LLM self-check as auxiliary only | Validator + manual log error rate | Fix/reject; expand review where error rate is high | Open |
| RK-03 | Insufficient linguistic diversity / single-generator style; hidden set differs | High | High | Many personas/styles/prompts, diversity dimensions, hard cases | Dataset analysis; val on shifted style | Add varied batches; hand-write a small shifted dev set (not test) | Open |
| RK-04 | Weak Hinglish generalization | Med | Med | 40% Hinglish, varied code-mixing/spelling | EN vs HI metric gap | More HI data; adjust mixing | Open |
| RK-05 | Colab/Kaggle session interruption | Med | High | Checkpoint every N steps to Drive; resume script | Missing step counter / disconnect | Resume; use Kaggle as alternate | Open |
| RK-06 | T4 OOM | Med | Med | Measure in Phase 01; grad checkpointing; smaller batch; QLoRA; 0.6B fallback | Smoke test | Switch to fallback model / QLoRA | Open |
| RK-07 | FP16 numerical instability (NaN/overflow) | High | Med | fp32 LoRA params/AMP GradScaler; LR/clipping; loss monitoring | NaN/inf loss in logs | Lower LR, fp32 master weights; fallback model | Open |
| RK-08 | Dependency incompatibility (transformers/peft/trl/bnb/Qwen3 support) | High | Med | Verify on real T4 in Phase 01; pin from real `pip freeze` | Import/train smoke test | Use plain Trainer instead of TRL; alter versions | Open |
| RK-09 | Python mismatch (local 3.12.7 default vs required 3.11 vs Colab's) | Med | High | Provision 3.11 via uv/venv; test requirements on 3.11; verify Colab version | `python --version` in logs; clean-venv install | Pin versions that work on both; document Colab-specific install | Open — observed local 3.12.7/3.13 only |
| RK-10 | Incorrect response-only loss masking | High | Med | Unit tests on label tensors incl. EOS/padding | Test; inspect decoded labels | Fix before GPU run | Open |
| RK-11 | Truncated target JSON | Med | Low-Med | Token-length analysis; assert no truncation; max_len ≥ longest | Length assertion in data prep | Raise max_len / shorten prompt | Open |
| RK-12 | Invalid JSON generation | Med | Med | SFT, greedy decoding, EOS training | Valid-JSON metric | More epochs; constrained recovery (reported separately) | Open |
| RK-13 | Hallucinated entities | High | Med | Null-heavy training examples; grounded validation | Hallucination metric | More null/distractor data | Open |
| RK-14 | Unfair baseline comparison | Med | Med | Same prompt/decoding/parser; record dtype/quant | Review of metadata | Document confound or rerun | Open |
| RK-15 | Test-set contamination / tuning on test | High | Low-Med | Freeze + hash; selection on val only | Hash check; run log of test runs | Disclose; regenerate fresh test if breached | Open |
| RK-16 | Claude Pro usage limits during generation | Med | High | Large batches per message, plan counts early, start generation early | Count accepted rows | Reduce to minimum sizes; templated programmatic augmentation (disclosed) | Open |
| RK-17 | HF loading failure (adapter/base resolution, auth, offline) | High | Med | Adapter config `base_model_name_or_path`; test fresh-env load from repo id; consider also merged model | Clean-env `predict.py --model-dir hf-id` | Publish merged model too | Open |
| RK-18 | Checkpoint corruption on Drive | Med | Low | Save atomically, keep last-k, verify load | Load test on resume | Fall back to previous checkpoint | Open |
| RK-19 | Git sync problems (Colab vs local divergence) | Med | Med | One-way: push from VS Code, clone in Colab; record commit | Commit hash in metadata | Re-clone | Open |
| RK-20 | Credential leakage (HF token, Drive) | High | Med | `.env` ignored; Colab secrets; scan before commit/ZIP | Secret scan in Phase 12 | Rotate tokens | Open |
| RK-21 | Deadline overrun (≈2 days from Phase 00 on 2026-12-10; Sections A and C share deadline) | High | High | Parallelize 09/10 with approval; one training run; min dataset sizes if needed; start data gen immediately after Phase 02 | Daily schedule checkpoints | Compression options in IMPLEMENTATION_PLAN | Open — critical |
| RK-22 | Submission ZIP > 25 MB | Low | Low | No weights; data is small text | Size check | Exclude data from ZIP, note in email (ASG allows) | Open |
| RK-23 | Hidden test input outside assumptions (>120 words, missing fields, odd Unicode) | Med | Med | Robust predict.py; tests of edge input; max_len headroom | Edge tests | Truncation policy documented | Open |
| RK-24 | Qwen3 thinking mode pollutes output | Med | Med | Disable thinking in template; train/infer identically | Parsing failures in baseline | Strip empty think block deterministically | Open |
| RK-25 | transformers 5.x (major) + peft 0.22 may not match Colab's preinstalled torch/CUDA | High | Med | Candidate pins from real local resolution; run smoke test first; fallback to newest 4.x ≥4.51 | Colab pip/import/runtime errors in smoke_test.log | Re-pin to versions that pass on T4 | Open (01B) |
| RK-26 | HF CDN downloads unreliable from this network (curl resets observed); Colab downloads may also be slow | Low | Med | Use `huggingface_hub`; cache in Drive if needed | Download stalls | Retry; use Drive cache | Open |
| RK-27 | Local repo (`D:\DD B`) not yet containing Phase 01A work, so Colab clone lacks scripts | Med | High | Developer commits+pushes before running notebook; or Drive-copy fallback in notebook | Notebook asserts script exists | Use `DRIVE_SRC` path | Open |
| RK-28 | Colab Python minor version differs from 3.11 | Med | Med | Record actual; keep code 3.11-compatible; final clean 3.11 test (Phase 12) | environment.json `python_is_3_11` | Document training vs delivery runtimes | Open (supersedes part of RK-09) |
