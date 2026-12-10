# PROGRESS

**Current phase:** Phase 00 — complete, awaiting user review. **Next approved phase:** none (Phase 01 requires explicit approval).
**Today:** 2026-12-10. **Deadline:** 2026-12-12 22:00 IST (whole assignment).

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
