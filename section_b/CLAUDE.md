# CLAUDE.md — Section B (Hinglish complaint extraction, small-LM fine-tune)

Digital Darwin home assignment, Section B only. Deadline: **12 Dec 2026, 22:00 IST**.
Never touch `section_a/` or Section C. Source of truth: `../Digital_Darwin_-_Home_Assignment_1.docx` (wins over any other doc).

## Every session, in order
1. Read `docs/PROGRESS.md` (current phase + status), then `docs/DECISIONS.md`, then the docs relevant to the task
   (`REQUIREMENTS.md`, `IMPLEMENTATION_PLAN.md`, `DATASET_SPEC.md`, `EVALUATION_SPEC.md`, `RISK_REGISTER.md`, `ARCHITECTURE.md`).
2. State the current approved phase. Work only inside it.
3. **Stop at the phase completion gate.** Do not start the next phase without explicit user approval.
4. Before finishing: update `docs/PROGRESS.md` (commands run, observed results, blockers, next phase) and any changed decision/risk/requirement status.

## Continuous progress tracking (mandatory, every phase)
- Keep a task tracker for the active phase in `docs/IMPLEMENTATION_PLAN.md`; update it **immediately after each milestone**, not at the end. Per task record: status, work done, files, verification command + observed result, artifact paths, blockers, next action.
- Statuses: PENDING / IN_PROGRESS / IMPLEMENTED / VERIFIED / BLOCKED / DEFERRED / NOT_REQUIRED. *Implemented* (code exists) ≠ *verified* (evidence observed) ≠ *user-approved*. GPU-dependent tasks stay PENDING until real Colab evidence is received.
- Also update when relevant: PROGRESS.md, DECISIONS.md, REQUIREMENTS.md, RISK_REGISTER.md, ARCHITECTURE.md.

## Rules
- Keep **verified facts**, **confirmed decisions**, and **provisional/proposed** items separate (labels in DECISIONS.md). Do not promote a proposal to a decision without user approval; do not change architecture without documenting why and asking.
- Never fabricate metrics, predictions, manual-inspection records, or "tested" claims. Report real output, including failures. Do not mark incomplete work done.
- Never tune (prompts, hyperparameters, checkpoints) on the test set. Test is frozen after Phase 03. Use validation.
- Never use ground-truth `output` as an inference feature. Inference must not call external LLM APIs.
- Do not commit/expose secrets (`.env`, HF tokens) or model weights. Never put weights in the ZIP/GitHub.
- Do not pin package versions from memory; pin only versions verified in a real environment (Phase 01+).
- One codebase: develop in VS Code, run on Colab/Kaggle by cloning the repo. The notebook orchestrates scripts; it holds no duplicate pipeline logic.
- Must work on Windows (local) and Linux (GPU). Use `pathlib`, no hard-coded machine paths. Target Python 3.11.
- No LangChain/RAG/vector DB/FastAPI/Streamlit/Docker. Avoid empty placeholder modules and unnecessary deps.
- Report evidence (commands + output) when claiming something works.

## Fixed contract (verbatim from assignment)
- Output keys, exactly: `intent, sentiment, order_id, product_name, city, amount_inr`.
- intent ∈ {late_delivery, missing_item, damaged_item, wrong_item, refund_status, payment_issue, cancel_order, other}
- sentiment ∈ {positive, neutral, negative}; absent info → `null`; `amount_inr` is a JSON number or null.
- Data row: `{"id","input","output"}` JSONL; ≥1500 train / ≥200 val / ≥200 test.
- CLI: `python predict.py --model-dir <folder|HF repo> --input in.jsonl --output out.jsonl` (same order, `{"id","output"}`).
- `scratch.py`: `def sdpa(q, k, v, causal=False, key_padding_mask=None)`, plain PyTorch, ≤50 lines; mask True = ignore key.
- Allowed models: Qwen3-0.6B/1.7B, Qwen3.5-0.8B/2B, Llama-3.2-1B-Instruct, Gemma-3-1B-it (≤4B only with 4-bit QLoRA). T4 ⇒ fp16, not bf16.
