# ARCHITECTURE

Status: **proposed** architecture (Phase 00). Model/versions are not decided; see DECISIONS.md.

## 1. Overview
A single GitHub repository is the source of truth. Code is authored in VS Code (Windows). Colab/Kaggle T4 is a remote executor that clones the repo and runs the same scripts. Google Drive holds resumable run state. Hugging Face hosts the final adapter/model. Weights never go to GitHub.

```mermaid
flowchart LR
  VS[VS Code + Claude Code\nWindows, Python 3.11] -->|git push| GH[(GitHub repo\ncode, data, docs, small artifacts)]
  CW[Claude Web\nsynthetic text generation] -->|raw JSONL pasted by developer| VS
  GH -->|git clone + record commit| CO[Colab / Kaggle T4\nthin notebook -> scripts]
  CO <-->|checkpoints, logs, preds| GD[(Google Drive)]
  CO -->|small artifacts: metrics, loss curve| VS
  CO -->|push_to_hub| HF[(Hugging Face Hub\nadapter / model + card)]
  HF -->|--model-dir repo-id| PR[predict.py]
  GH -->|clone| PR
```

## 2. Training pipeline
```mermaid
flowchart TD
  A[Requirements] --> B[Model selection]
  B --> C[Dataset spec]
  C --> D[Scenario generation\nseeded, family->split first]
  D --> E[Claude Web text generation]
  E --> F[Automated validation]
  F --> G[Dedup + leakage checks]
  G --> H[Human inspection >=100 rows]
  H --> I[Freeze + SHA-256 hashes]
  I --> J[Base model eval on test]
  I --> K[Chat formatting + response-only masking]
  K --> L[LoRA/QLoRA SFT fp16 on T4]
  L --> M[Checkpoint selection on VALIDATION]
  M --> N[Test eval, same settings as baseline]
  J --> O[Comparison + error analysis]
  N --> O
  O --> P[HF publication + final audit]
```

## 3. Inference pipeline
```mermaid
flowchart TD
  I[Input JSONL] --> V[Validate rows: id, input]
  V --> P[Prompt builder - same as training]
  P --> T[Model chat template + tokenize]
  T --> M[Base model + LoRA adapter\nlocal dir or HF repo]
  M --> G[Greedy deterministic generation]
  G --> D[Decode response tokens only]
  D --> J[JSON parse]
  J --> S[Schema validation]
  S --> O[Output JSONL: id, output; same order]
```
Policy (PRM §7): raw generation is evaluated separately from any documented recovery step. Repaired outputs are never counted as originally valid JSON; any fallback is explicit and logged, not silent. The exact behaviour of predict.py for unparseable output (the CLI must still emit one line per row) is a **pending decision** (DECISIONS U-03).

## 4. Platform responsibilities
**VS Code (local):** requirements/docs; scenario generator; validators, dedup, analysis; train/eval/predict scripts; `scratch.py` + tests; `answers.md`; packaging. CPU-only unit tests (masking, metrics, parsing, sdpa, CLI with a tiny stub). No local CUDA assumed.

**Claude Web:** controlled text generation from approved scenario specs and annotation guidelines only; outputs saved verbatim to `data/raw/` with batch metadata. No API (no programmatic credits assumed).

**GitHub:** code, configs, datasets, docs, tests, small artifacts (metrics JSON, loss curve PNG, raw predictions if small). Not: weights, `.env`, checkpoints.

**Colab/Kaggle T4:** a thin notebook that (1) checks GPU/Python, (2) mounts Drive, (3) clones repo and records `git rev-parse HEAD`, (4) installs pinned deps, (5) verifies dataset hashes, (6) loads base model, (7) GPU smoke test, (8) baseline eval, (9) trains via `scripts/train.py`, (10) saves resumable checkpoints, (11) final eval, (12) exports artifacts, (13) publishes to HF. Fixes are made in VS Code → commit → re-clone/pull; never patched only in the notebook.

**GitHub sync:** VS Code → push; Colab → clone/pull a specific commit (printed and saved in `metadata.json`). Results flow back by downloading small artifacts from Drive and committing them locally.

**Google Drive persistence:** `MyDrive/dd_sectionb/<run_id>/` holds checkpoints (adapter + optimizer + scheduler + trainer_state + RNG), training logs, raw predictions, metrics, loss curves, `metadata.json` (commit, versions, GPU, seeds, config). Training resumes from the latest valid checkpoint after a disconnect. Checkpoint copy to Drive is verified (file size/load check) to mitigate corruption.

**Hugging Face:** adapter (preferred, small) or merged model + tokenizer assets + model card (base model + revision, dataset, metrics, limitations, intended use). Verified by running `predict.py --model-dir <repo-id>` on a clean machine.

## 5. Module boundaries (target, created only when needed)
`src/schema.py` (labels, validation, pydantic model) · `src/prompts.py` (single prompt shared by train/eval/predict) · `src/parsing.py` (JSON extraction; strict vs recovery) · `src/model_loader.py` (base/adapter/HF loading, dtype) · `src/generation.py` (batched greedy generation) · `evaluation/metrics.py` · `scripts/*`. Shared prompt/parsing code guarantees identical conditions for baseline, fine-tuned, and predict.py.

## 6. Dataset pipeline (Phase 02 implementation)
```mermaid
flowchart TD
  C[configs/data.yaml + scenario_catalog.yaml] --> G[generate_scenarios.py generate\nseeded labels, families->splits, held-out entities]
  G --> SC[(data/scenarios/*.scenarios.jsonl\ninternal)]
  SC --> R[generate_scenarios.py render\n30 per batch, single split, no examples]
  R --> B[(data/batches/batch_NNNN.md)]
  B -->|copy-paste, new chat per batch| CW[Claude Web]
  CW -->|reply text file| I[ingest_generated_batch.py\nraw saved verbatim + deterministic checks]
  I --> L[(data/raw/generated.jsonl append-only\n+ raw/responses/)]
  I -->|rejected/missing ids| RG[regen_needed.txt -> render --ids-file]
  RG --> B
  L --> BS[build_splits.py]
  SC --> BS
  BS --> D[(data/train|validation|test.jsonl\nid,input,output only)]
  BS --> M[(data/metadata/*.meta.jsonl provenance)]
  D --> V[validate_dataset.py / deduplicate_dataset.py / analyze_dataset.py]
  D --> A[prepare_manual_audit.py sample -> developer review -> summarize]
  A -->|overrides.jsonl, rejected_ids.txt| BS
```
Modules: `src/schema.py` (strict contract, JSONL I/O), `src/text_utils.py` (grounding, amount parsing, shingles,
heuristic language markers), `src/dataset_io.py` (config + paths). `scripts/` hold CLIs only.
