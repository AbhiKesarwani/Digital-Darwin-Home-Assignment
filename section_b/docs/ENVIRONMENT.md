# ENVIRONMENT

## Local (Windows) — **VERIFIED-LOCAL** 2026-12-10
| Item | Observed |
|---|---|
| OS | Windows 11 Home (10.0.26300) |
| Default `python` | 3.12.7 (anaconda) — NOT used for the project |
| Other interpreters | 3.13.x (python.org / MS Store), uv-managed 3.12.13 |
| **Project interpreter** | **Python 3.11.15** installed with `uv python install 3.11` (user-level, uv-managed; no system-wide change) |
| Venv | `section_b/.venv` created with `uv venv --python 3.11 .venv`; `.venv/Scripts/python.exe --version` → `Python 3.11.15`; git-ignored |
| uv | 0.11.20 |
| git | 2.52.0.windows.1; repo at `D:\DD B` (root, branch `main`, remote `origin` = `https://github.com/AbhiKesarwani/Digital-Darwin-Home-Assignment.git`, 1 commit "Phase 0…" created by the developer) |
| Disk | `D:` 431 GB total, 127 GB free |
| CUDA/GPU | Not checked/used locally (no assumption). Local torch is the CPU wheel |

Local packages installed in the venv (resolved latest compatible on 2026-12-10; used for CPU tests only):
torch 2.15.0 (CPU), transformers 5.27.0, peft 0.22.0, accelerate 1.16.0, datasets 5.2.0, huggingface-hub 2.6.0, safetensors 0.8.0, tokenizers 0.23.3, numpy 2.4.6, pyyaml 6.0.4, pytest 9.2.0, ruff 0.17.6, nbformat 5.11.1.
Reproduce: `uv venv --python 3.11 .venv` then `uv pip install --python .venv/Scripts/python.exe torch -r requirements.txt -r requirements-dev.txt`.

Observations: raw `curl` to `huggingface.co/.../resolve/...` was repeatedly reset by the network (CDN redirect); `huggingface_hub.snapshot_download` worked. Use `huggingface_hub` for downloads.

## Colab / T4 — **PENDING (Phase 01B)**
Not yet observed. The notebook records: Python version, torch/CUDA, GPU name/memory, full `pip freeze` (`artifacts/phase01/pip_freeze_colab.txt`). Python 3.11 compliance on Colab is **not assumed**: if Colab ships a different minor version, the plan is (a) keep project code 3.11-compatible (it is syntactically/library-wise, `requires-python >=3.11` for all pinned libs), (b) document the Colab version as the *training* runtime and the 3.11 venv as the *delivery/test* runtime, (c) final clean-environment test on 3.11 in Phase 12. Any claim beyond that needs evidence.

## Dependency compatibility notes (docs-derived; not yet runtime-verified on Colab)
- `transformers 5.27.0` Requires-Python ≥3.11, huggingface-hub ≥2.4 <3, tokenizers ≥0.23.1 <0.24. `peft 0.22.0` Requires-Python ≥3.11, torch ≥1.13, accelerate ≥0.21. `accelerate 1.16.0` torch ≥2.6. `datasets 5.2.0` huggingface-hub ≥1.31 <3. (From installed package metadata.)
- transformers 5 is a **major** version: `from_pretrained(..., dtype=...)` is used (not `torch_dtype`); `apply_chat_template(tokenize=False)` used to avoid return-type changes. Behaviour on Colab's torch is the main unknown → [PENDING-GPU]. If transformers 5.27 conflicts with Colab's torch, fallback is the newest 4.x release ≥4.51 (to be chosen from the actual error).
- bitsandbytes and trl are **not** installed/pinned (not required unless QLoRA/TRL becomes necessary).
- torch is not pinned in `requirements.txt` until the Colab-verified version is known (do not replace Colab's torch).
