#!/usr/bin/env python
"""Phase 01 GPU smoke test: feasibility of FP16 LoRA fine-tuning of a candidate model on a T4.

Establishes technical feasibility ONLY (memory, speed, numerics, save/reload) -- not extraction accuracy.
Uses a handful of TEMPORARY diagnostic examples that must never enter train/validation/test data.

Usage (Colab/T4):
    python scripts/gpu_smoke_test.py --model-id Qwen/Qwen3-1.7B --revision <sha> --out-dir artifacts/phase01
Local logic check (CPU, tiny random model; NOT valid acceptance evidence):
    python scripts/gpu_smoke_test.py --debug-cpu-tiny --model-id <local tokenizer dir> --out-dir <tmp>
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.metadata as md
import json
import logging
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.model_loader import assert_no_hub_kernels, disable_hub_kernels, hub_kernel_status  # noqa: E402  (no heavy imports)
DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PACKAGES = ["torch", "transformers", "peft", "accelerate", "datasets", "huggingface_hub", "safetensors",
            "tokenizers", "numpy", "bitsandbytes", "trl"]
IGNORE = -100
LOG = logging.getLogger("smoke")

# Provisional diagnostic prompt (NOT the final task prompt; that is defined in a later phase).
SYSTEM_PROMPT = (
    "Extract structured information from the customer order complaint. Reply with a single JSON object "
    "with exactly these keys: intent, sentiment, order_id, product_name, city, amount_inr. "
    "Use null for information not present in the message."
)
# TEMPORARY diagnostic examples (invented for this smoke test only; never reuse as dataset rows).
DIAG_EXAMPLES = [
    ("Hello team, maine kal order O7821 place kiya tha Lucknow mein. Basmati rice ka packet damaged condition mein "
     "deliver hua. I paid Rs. 450 for it and I am really disappointed. Please resolve this.",
     {"intent": "damaged_item", "sentiment": "negative", "order_id": "O7821", "product_name": "basmati rice",
      "city": "Lucknow", "amount_inr": 450}),
    ("My order was supposed to arrive yesterday but it still has not shown up. Order number is A-55012. "
     "Please tell me when I will get my groceries.",
     {"intent": "late_delivery", "sentiment": "neutral", "order_id": "A-55012", "product_name": None,
      "city": None, "amount_inr": None}),
    ("Bhaiya mera refund abhi tak nahi aaya, 3 din ho gaye. Rs 1299.50 kata tha order ORD99871 ka, Pune se hoon. "
     "Kab tak paisa wapas milega?",
     {"intent": "refund_status", "sentiment": "negative", "order_id": "ORD99871", "product_name": None,
      "city": "Pune", "amount_inr": 1299.5}),
    ("Thank you for the quick delivery of my atta, everything was perfect. Just wanted to say great service.",
     {"intent": "other", "sentiment": "positive", "order_id": None, "product_name": "atta", "city": None,
      "amount_inr": None}),
    ("Order cancel karna hai mera, galti se do baar place ho gaya. Mumbai ka address hai, order ID 4471920. "
     "Please jaldi cancel kar do.",
     {"intent": "cancel_order", "sentiment": "neutral", "order_id": "4471920", "product_name": None,
      "city": "Mumbai", "amount_inr": None}),
    ("I ordered 2 packets of Amul butter but only 1 came in the box. Rs. 280 charged for both. Delhi, order D-3310.",
     {"intent": "missing_item", "sentiment": "negative", "order_id": "D-3310", "product_name": "Amul butter",
      "city": "Delhi", "amount_inr": 280}),
]


# ----------------------------------------------------------------------------- helpers (CPU-testable)
def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def jdump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def pkg_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def build_prompt_text(tok, user_text: str) -> str:
    """Official Qwen3 mechanism for non-thinking mode: enable_thinking=False in the chat template."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_text}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def build_example(tok, user_text: str, target: dict, max_len: int) -> dict:
    """Tokenize prompt and completion SEPARATELY so the loss boundary is exact.

    completion = compact JSON + <|im_end|> (EOS). Labels are -100 for every prompt token.
    Never truncates silently: `truncated` is reported to the caller.
    """
    prompt = build_prompt_text(tok, user_text)
    completion = json.dumps(target, ensure_ascii=False) + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(completion, add_special_tokens=False)["input_ids"]
    joint = tok(prompt + completion, add_special_tokens=False)["input_ids"]
    ids = p_ids + c_ids
    return {
        "input_ids": ids, "labels": [IGNORE] * len(p_ids) + c_ids, "prompt_len": len(p_ids),
        "completion_len": len(c_ids), "truncated": len(ids) > max_len,
        "boundary_consistent": joint == ids,  # separate vs joint tokenization identical?
        "completion_text": completion,
    }


def collate(examples: list[dict], pad_id: int, max_len: int | None = None):
    """Right-pad; padding gets attention_mask 0 and label -100. Returns torch tensors."""
    import torch
    L = max(len(e["input_ids"]) for e in examples)
    if max_len is not None:
        L = max(L, max_len)
    ids, lab, att = [], [], []
    for e in examples:
        n = len(e["input_ids"])
        ids.append(e["input_ids"] + [pad_id] * (L - n))
        lab.append(e["labels"] + [IGNORE] * (L - n))
        att.append([1] * n + [0] * (L - n))
    return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(att), "labels": torch.tensor(lab)}


def verify_masking(tok, examples: list[dict], batch: dict, pad_id: int) -> dict:
    """Assertions-as-data for response-only loss masking. Returns dict of booleans/details."""
    res: dict[str, Any] = {}
    ok_prompt, ok_target, ok_eos, ok_decode = True, True, True, True
    for e in examples:
        pl = e["prompt_len"]
        ok_prompt &= all(x == IGNORE for x in e["labels"][:pl])
        ok_target &= all(x != IGNORE for x in e["labels"][pl:])
        ok_eos &= e["labels"][-1] == tok.eos_token_id
        ok_decode &= tok.decode([x for x in e["labels"] if x != IGNORE]) == e["completion_text"]
    am, lb = batch["attention_mask"], batch["labels"]
    res["prompt_tokens_masked"] = bool(ok_prompt)
    res["all_target_tokens_supervised"] = bool(ok_target)
    res["eos_supervised_as_last_token"] = bool(ok_eos)
    res["supervised_tokens_decode_to_target"] = bool(ok_decode)
    res["padding_labels_ignored"] = bool(((am == 0) <= (lb == IGNORE)).all().item())
    res["pad_equals_eos_collision"] = pad_id == tok.eos_token_id  # if True, never derive mask from pad id
    res["no_truncation"] = not any(e["truncated"] for e in examples)
    res["token_boundary_consistent"] = all(e["boundary_consistent"] for e in examples)
    res["passed"] = all(res[k] for k in ("prompt_tokens_masked", "all_target_tokens_supervised",
                                         "eos_supervised_as_last_token", "supervised_tokens_decode_to_target",
                                         "padding_labels_ignored", "no_truncation",
                                         "token_boundary_consistent"))
    return res


def lora_expected_params(dims: list[tuple[str, int, int]], r: int) -> int:
    """Each adapted Linear(in,out) adds A (r x in) + B (out x r) = r*(in+out) parameters (no bias)."""
    return sum(r * (i + o) for _, i, o in dims)


def lora_params_from_config(hidden: int, n_layers: int, n_heads: int, n_kv: int, head_dim: int,
                            inter: int, r: int) -> dict[str, int]:
    """Closed-form per-layer count from config values (independent of module inspection)."""
    q_out, kv_out = n_heads * head_dim, n_kv * head_dim
    per = {
        "q_proj": r * (hidden + q_out), "k_proj": r * (hidden + kv_out), "v_proj": r * (hidden + kv_out),
        "o_proj": r * (q_out + hidden), "gate_proj": r * (hidden + inter), "up_proj": r * (hidden + inter),
        "down_proj": r * (inter + hidden),
    }
    per_layer = sum(per.values())
    return {"per_layer": per_layer, "total": per_layer * n_layers, **{f"per_layer.{k}": v for k, v in per.items()}}


SNAPSHOT_LEAFS = TARGET_MODULES


def snapshot_base_params(named: dict, n_head: int = 2, n_tail: int = 3) -> dict:
    """Clone a sample of ORIGINAL (pre-PEFT) base tensors to CPU: first/last few + one per target projection."""
    names = list(named)
    pick = names[:n_head] + names[-n_tail:]
    for leaf in SNAPSHOT_LEAFS:
        hit = next((n for n in names if n.endswith(f".{leaf}.weight")), None)
        if hit:
            pick.append(hit)
    return {n: named[n].detach().to("cpu", copy=True) for n in dict.fromkeys(pick)}


def resolve_wrapped_name(orig: str, wrapped_names) -> str | None:
    """Map an original base parameter name to its name after PEFT wrapping (prefix + `.base_layer` for adapted Linear)."""
    stem, _, suffix = orig.rpartition(".")
    names = set(wrapped_names)
    for cand in (f"base_model.model.{orig}", f"base_model.model.{stem}.base_layer.{suffix}",
                 f"{stem}.base_layer.{suffix}", orig):
        if cand in names:
            return cand
    return None


def verify_base_frozen(snapshot: dict, wrapped: dict) -> dict:
    """Every snapshot tensor must resolve to a wrapped tensor that is frozen and bit-identical. No vacuous success."""
    import torch
    resolved, missing, changed, not_frozen = {}, [], [], []
    for orig, cpu in snapshot.items():
        w = resolve_wrapped_name(orig, wrapped)
        if w is None:
            missing.append(orig)
            continue
        resolved[orig] = w
        t = wrapped[w]
        not_frozen += [w] if t.requires_grad else []
        if t.shape != cpu.shape or not torch.equal(cpu, t.detach().cpu()):
            changed.append(orig)
    ok = len(snapshot) > 0 and len(resolved) == len(snapshot) and not (missing or changed or not_frozen)
    return {"expected": len(snapshot), "checked": len(resolved), "missing": missing, "changed": changed,
            "not_frozen": not_frozen, "ok": ok, "resolved_examples": dict(list(resolved.items())[:4])}


def _is_hex(x: str | None) -> bool:
    return bool(x) and all(ch in "0123456789abcdef" for ch in x.lower())


def revision_check(requested: str | None, hub_sha: str | None, loaded_hash: str | None) -> dict:
    """Compare requested revision with Hub-resolved sha and the commit hash recorded by the loaded config."""
    def m(a, b):
        return None if not (a and b) else (a == b or b.startswith(a) or a.startswith(b))
    sym = not _is_hex(requested)  # branch/tag name cannot be compared literally
    r = {"requested": requested, "requested_is_symbolic_ref": sym, "hub_sha": hub_sha, "loaded_commit_hash": loaded_hash,
         "requested_matches_hub_sha": None if sym else m(requested, hub_sha),
         "requested_matches_loaded": None if sym else m(requested, loaded_hash),
         "loaded_matches_hub_sha": m(loaded_hash, hub_sha)}
    vals = [r[k] for k in ("requested_matches_hub_sha", "requested_matches_loaded", "loaded_matches_hub_sha")]
    r["ok"] = False if any(v is False for v in vals) else (True if any(v is True for v in vals) else None)
    return r


def compare_tokenizers(t1, t2, examples: list, max_len: int) -> dict:
    """Saved-and-reloaded tokenizer must reproduce ids, special tokens, template and training examples."""
    r = {"eos_equal": (t1.eos_token_id, t1.eos_token) == (t2.eos_token_id, t2.eos_token),
         "pad_equal": t1.pad_token_id == t2.pad_token_id, "vocab_equal": len(t1) == len(t2),
         "chat_template_equal": (t1.chat_template or "") == (t2.chat_template or ""),
         "padding_side_equal": t1.padding_side == t2.padding_side}
    r["examples_identical"] = all(
        build_example(t1, x, y, max_len) == build_example(t2, x, y, max_len)
        for x, y in examples)
    r["ok"] = all(r.values())
    return r


def config_verdict(recs: list[dict], oom: bool = False) -> dict:
    """Feasibility verdict for one training configuration from its measured step records."""
    ok = [r for r in recs if not r["skipped_by_scaler"]]
    v = {"ran_without_oom": not oom, "steps_recorded": len(recs),
         "all_losses_finite": bool(recs) and all(r["loss_finite"] for r in recs),
         "all_grads_finite_on_applied_steps": bool(ok) and all(r["grads_finite"] for r in ok),
         "optimizer_steps_applied": len(ok), "at_least_one_optimizer_step": len(ok) >= 1}
    v["passed"] = (v["ran_without_oom"] and v["steps_recorded"] > 0 and v["all_losses_finite"]
                   and v["all_grads_finite_on_applied_steps"] and v["at_least_one_optimizer_step"])
    return v


def compute_compliance(stages: dict, env: dict, gpu: dict, rev: dict | None, debug: bool) -> dict:
    """Technical GPU feasibility vs assignment compliance. 'full' only if every check is True."""
    def res(name):
        st = stages.get(name, {})
        return st.get("result") if st.get("status") in ("pass", "partial") else None
    train, pers, tokr, modl = res("train"), res("persistence"), res("tokenizer"), res("model_lora")
    checks = {
        "real_gpu_run_not_debug": not debug,
        "gpu_is_t4": bool(gpu.get("is_t4")),
        "python_is_3_11": bool(env.get("python_is_3_11")),
        "fp16_only_no_bf16": bool(train and modl and train["precision"]["bf16"] is False
                                  and modl.get("bf16_params_present") is False),
        "model_revision_verified": None if rev is None else rev.get("ok"),
        "tokenizer_and_masking_ok": tokr is not None,
        "natural_length_training_ok": bool(train and train["verdict_natural"]["passed"]),
        "max_len_config_training_ok": bool(train and train["verdict_max_len_config"]["passed"]),
        "adapter_save_reload_and_tokenizer_ok": pers is not None,
        # training-time evidence (memory/speed) and the reload check must come from the native-layer code path
        "native_layers_no_hub_kernels": bool(modl and train and modl.get("hub_kernels", {}).get("disabled")
                                             and train.get("hub_kernels", {}).get("disabled")),
    }
    tech = bool(gpu.get("cuda_available")) and not debug and all(
        checks[k] for k in ("tokenizer_and_masking_ok", "natural_length_training_ok",
                            "adapter_save_reload_and_tokenizer_ok")) and modl is not None
    failed = [k for k, v in checks.items() if v is False]
    unresolved = [k for k, v in checks.items() if v is None]
    return {"technical_gpu_feasibility_natural_length": tech, "checks": checks,
            "assignment_compliance": "full" if not failed and not unresolved else "incomplete",
            "failed_checks": failed, "unresolved_checks": unresolved,
            "python_version_mismatch": None if env.get("python_is_3_11") else
            f"running Python {'.'.join(map(str, env.get('python_version_tuple', [])))}, assignment requires 3.11"}


def finite(t) -> bool:
    import torch
    return bool(torch.isfinite(t).all().item())


# ----------------------------------------------------------------------------- stages
class Ctx:
    """Shared mutable state across stages."""

    def __init__(self, args, out: Path):
        self.args = args
        self.out = out
        self.env_info: dict = {}
        self.gpu_info: dict = {}
        self.rev: dict | None = None
        self.hub_meta: dict = {}
        self.work = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="smoke_work_"))
        self.device = "cpu"
        self.use_cuda = False
        self.tok = None
        self.model = None
        self.peft_model = None
        self.opt = None
        self.scaler = None
        self.examples: list[dict] = []
        self.results: dict[str, Any] = {}
        self.revision_resolved: str | None = None
        self.model_meta: dict[str, Any] = {}


def stage_env(c: Ctx) -> dict:
    import torch
    a = c.args
    c.use_cuda = torch.cuda.is_available() and not a.debug_cpu_tiny
    c.device = "cuda" if c.use_cuda else "cpu"
    info: dict[str, Any] = {"timestamp_utc": now(), "cuda_available": torch.cuda.is_available(),
                            "debug_cpu_tiny": a.debug_cpu_tiny}
    env: dict[str, Any] = {
        "timestamp_utc": now(), "python": sys.version, "python_version_tuple": list(sys.version_info[:3]),
        "executable": sys.executable, "platform": platform.platform(), "os": platform.system(),
        "packages": pkg_versions(), "hf_token_present": bool(os.environ.get("HF_TOKEN")),
        "git_commit": _git(["rev-parse", "HEAD"]), "git_dirty": bool(_git(["status", "--porcelain"])),
        "python_is_3_11": sys.version_info[:2] == (3, 11),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update({"gpu_name": p.name, "gpu_total_memory_bytes": p.total_memory,
                     "gpu_total_memory_gib": round(p.total_memory / 2**30, 3),
                     "compute_capability": list(torch.cuda.get_device_capability(0)),
                     "multi_processor_count": p.multi_processor_count, "device_count": torch.cuda.device_count(),
                     "cuda_runtime_torch": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                     **_bf16_report(torch), "bf16_used": False, "is_t4": "T4" in p.name})
        # real fp16 compute check
        x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
        info["fp16_matmul_finite"] = finite(x @ x)
        env["nvidia_smi"] = _run(["nvidia-smi"])
    else:
        info.update({"gpu_name": None, "is_t4": False})
    env["torch"] = {"version": torch.__version__, "cuda_runtime": torch.version.cuda}
    c.env_info, c.gpu_info = env, info
    jdump(info, c.out / "gpu_info.json")
    jdump(env, c.out / "environment.json")
    if not a.debug_cpu_tiny:
        if not c.use_cuda:
            raise RuntimeError("CUDA GPU required (use --debug-cpu-tiny only for local logic checks).")
        if not info["is_t4"] and not a.allow_non_t4:
            raise RuntimeError(f"GPU is '{info['gpu_name']}', not a T4. Assignment-compliant evidence needs a T4 "
                               "(pass --allow-non-t4 for a clearly-labelled diagnostic run).")
    summary = {"gpu_name": info.get("gpu_name"), "is_t4": info.get("is_t4"), "python": sys.version.split()[0],
               "python_is_3_11": env["python_is_3_11"], "torch": torch.__version__,
               "cuda_runtime": torch.version.cuda, "fp16_matmul_finite": info.get("fp16_matmul_finite")}
    return summary


def _bf16_report(torch) -> dict:
    """Native (hardware, capability >= 8.0) vs emulated BF16 support; informational only (FP16 is always used)."""
    cap = torch.cuda.get_device_capability(0)
    out: dict[str, Any] = {"bf16_native_hardware_capability_ge_8_0": cap >= (8, 0)}
    try:
        out["bf16_supported_including_emulation"] = bool(torch.cuda.is_bf16_supported(including_emulation=True))
        out["bf16_supported_excluding_emulation"] = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:  # older torch without the keyword
        out["bf16_supported_including_emulation"] = bool(torch.cuda.is_bf16_supported())
        out["bf16_supported_excluding_emulation"] = None
        out["bf16_note"] = "this torch version cannot separate native from emulated support"
    return out


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    except Exception:  # noqa: BLE001 - diagnostics only
        return None


def _git(args: list[str]) -> str | None:
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, timeout=15, cwd=REPO_ROOT)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def stage_tokenizer(c: Ctx) -> dict:
    """Tokenizer / chat template / non-thinking / masking verification (no model weights needed)."""
    from transformers import AutoTokenizer
    a = c.args
    tok = AutoTokenizer.from_pretrained(a.model_id, revision=None if a.debug_cpu_tiny else a.revision)
    c.tok = tok
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    c.pad_id = pad_id
    gen_prompt = build_prompt_text(tok, "x")
    think_default = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                            add_generation_prompt=True)
    res: dict[str, Any] = {
        "eos_token": tok.eos_token, "eos_token_id": tok.eos_token_id, "pad_token": tok.pad_token,
        "pad_token_id": tok.pad_token_id, "padding_side": tok.padding_side, "vocab_size": len(tok),
        "generation_prompt_tail_nonthinking": gen_prompt[-60:],
        "nonthinking_prompt_ends_with_empty_think_block": gen_prompt.endswith("<think>\n\n</think>\n\n"),
        "default_prompt_tail_thinking_enabled": think_default[-40:],
        "default_template_does_not_close_think": not think_default.endswith("</think>\n\n"),
        "chat_template_sha256": hashlib.sha256((tok.chat_template or "").encode()).hexdigest(),
    }
    c.examples = [build_example(tok, t, y, a.max_len) for t, y in DIAG_EXAMPLES]
    batch = collate(c.examples[: a.micro_batch], pad_id)
    res["masking"] = verify_masking(tok, c.examples, collate(c.examples, pad_id), pad_id)
    res["diag_example_token_lengths"] = [len(e["input_ids"]) for e in c.examples]
    res["diag_prompt_lengths"] = [e["prompt_len"] for e in c.examples]
    res["diag_completion_lengths"] = [e["completion_len"] for e in c.examples]
    res["diag_words"] = [len(t.split()) for t, _ in DIAG_EXAMPLES]
    res["tokens_per_word_user_text"] = round(
        sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t, _ in DIAG_EXAMPLES)
        / sum(len(t.split()) for t, _ in DIAG_EXAMPLES), 3)
    res["system_prompt_tokens"] = len(tok(SYSTEM_PROMPT, add_special_tokens=False)["input_ids"])
    res["max_len"] = a.max_len
    res["sample_batch_shape"] = list(batch["input_ids"].shape)
    if not res["nonthinking_prompt_ends_with_empty_think_block"] or not res["masking"]["passed"]:
        raise AssertionError(f"tokenizer/masking verification failed: {json.dumps(res, default=str)[:1500]}")
    return res


def _build_model(c: Ctx, for_reload: bool = False):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    a = c.args
    dtype = torch.float16 if c.use_cuda else torch.float32
    if a.debug_cpu_tiny:
        path = c.work / "tiny_base"
        if not path.exists():
            cfg = AutoConfig.for_model("qwen3", vocab_size=len(c.tok), hidden_size=64, intermediate_size=128,
                                       num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                       head_dim=16, max_position_embeddings=1024, tie_word_embeddings=True,
                                       eos_token_id=c.tok.eos_token_id, pad_token_id=c.pad_id)
            torch.manual_seed(a.seed)
            AutoModelForCausalLM.from_config(cfg).save_pretrained(path)
        m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, use_kernels=False)
    else:
        # native layers only (see src.model_loader.disable_hub_kernels): identical code path for training and reload
        m = AutoModelForCausalLM.from_pretrained(a.model_id, revision=a.revision, dtype=dtype, use_kernels=False)
    m.to(c.device)
    return m


def stage_model(c: Ctx) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    a = c.args
    t0 = time.time()
    model = _build_model(c)
    load_s = time.time() - t0
    cfgm = model.config
    c.revision_resolved = getattr(cfgm, "_commit_hash", None)
    hub_sha = None
    if not a.debug_cpu_tiny:
        try:
            from huggingface_hub import model_info
            mi = model_info(a.model_id, revision=a.revision)
            hub_sha = mi.sha
            c.hub_meta = {"sha": mi.sha, "license": (mi.card_data.to_dict() if mi.card_data else {}).get("license"),
                          "gated": mi.gated, "last_modified": str(mi.last_modified)}
        except Exception as e:  # noqa: BLE001 - recorded; revision then stays unverified
            c.hub_meta = {"error": f"{type(e).__name__}: {e}"}
        c.rev = revision_check(a.revision, hub_sha, c.revision_resolved)
        LOG.info("revision check: %s", c.rev)
        if c.rev["ok"] is False:
            raise AssertionError(f"requested revision does not match resolved revision: {c.rev}")
    # --- inspect actual projection modules BEFORE wrapping
    dims: list[tuple[str, int, int]] = []
    per_type: dict[str, dict[str, Any]] = {}
    for name, mod in model.named_modules():
        leaf = name.split(".")[-1]
        if leaf in TARGET_MODULES and isinstance(mod, torch.nn.Linear):
            dims.append((name, mod.in_features, mod.out_features))
            d = per_type.setdefault(leaf, {"count": 0, "in": mod.in_features, "out": mod.out_features,
                                           "bias": mod.bias is not None})
            d["count"] += 1
            assert (d["in"], d["out"]) == (mod.in_features, mod.out_features)
    missing = [t for t in TARGET_MODULES if t not in per_type]
    total_params = sum(p.numel() for p in model.parameters())
    meta = {
        "architecture": cfgm.architectures, "model_type": cfgm.model_type, "load_seconds": round(load_s, 2),
        "total_params_base": total_params, "fp16_weight_bytes_estimate": total_params * 2,
        "fp16_weight_gib_estimate": round(total_params * 2 / 2**30, 3),
        "config": {k: getattr(cfgm, k, None) for k in ("hidden_size", "num_hidden_layers", "num_attention_heads",
                                                       "num_key_value_heads", "head_dim", "intermediate_size",
                                                       "vocab_size", "tie_word_embeddings", "max_position_embeddings")},
        "target_modules_found": per_type, "target_modules_missing": missing,
        "base_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
        "resolved_commit_hash": c.revision_resolved, "revision_check": c.rev,
        "attn_implementation": getattr(cfgm, "_attn_implementation", None),
    }
    if missing:
        raise RuntimeError(f"target modules not found: {missing}")
    # snapshot a few base tensors to prove the base stays frozen
    c.base_snapshot = snapshot_base_params(dict(model.named_parameters()))

    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    lcfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, bias="none",
                      task_type="CAUSAL_LM", target_modules=TARGET_MODULES,
                      revision=None if a.debug_cpu_tiny else a.revision)  # pinned base recorded in adapter_config.json
    pm = get_peft_model(model, lcfg)
    meta["hub_kernels"] = assert_no_hub_kernels(pm, "model load + LoRA wrap")
    c.model, c.peft_model = model, pm
    # PEFT renames wrapped projections (…q_proj.base_layer.weight, base_model.model. prefix): resolve, don't skip
    base_check0 = verify_base_frozen(c.base_snapshot, dict(pm.named_parameters()))
    meta["base_frozen_check_at_wrap"] = base_check0
    trainable = [(n, p) for n, p in pm.named_parameters() if p.requires_grad]
    frozen = [(n, p) for n, p in pm.named_parameters() if not p.requires_grad]
    n_train = sum(p.numel() for _, p in trainable)
    n_all = sum(p.numel() for p in pm.parameters())
    peft_train, peft_all = pm.get_nb_trainable_parameters()
    expected_modules = lora_expected_params(dims, a.lora_r)
    expected_cfg = lora_params_from_config(cfgm.hidden_size, cfgm.num_hidden_layers, cfgm.num_attention_heads,
                                           cfgm.num_key_value_heads, cfgm.head_dim, cfgm.intermediate_size, a.lora_r)
    lora_b_zero = all(float(p.detach().abs().max()) == 0.0 for n, p in trainable if "lora_B" in n)
    meta.update({
        "lora": {"r": a.lora_r, "alpha": a.lora_alpha, "dropout": a.lora_dropout, "scaling_alpha_over_r":
                 a.lora_alpha / a.lora_r, "targets": TARGET_MODULES},
        "trainable_params_counted": n_train, "trainable_params_peft_reported": peft_train,
        "all_params_after_peft": n_all, "all_params_peft_reported": peft_all,
        "trainable_params_expected_from_modules": expected_modules,
        "trainable_params_expected_from_config": expected_cfg,
        "counts_match": n_train == peft_train == expected_modules == expected_cfg["total"],
        "trainable_pct": round(100 * n_train / n_all, 4),
        "trainable_all_lora": all("lora_" in n for n, _ in trainable),
        "frozen_has_no_lora": all("lora_" not in n for n, _ in frozen),
        "trainable_dtypes": sorted({str(p.dtype) for _, p in trainable}),
        "lora_B_zero_at_init": lora_b_zero, "grad_checkpointing": bool(a.grad_ckpt),
        "bf16_params_present": any(p.dtype == torch.bfloat16 for p in pm.parameters()),
    })
    c.model_meta = meta
    ok = (base_check0["ok"] and meta["counts_match"] and meta["trainable_all_lora"] and meta["frozen_has_no_lora"] and lora_b_zero
          and not meta["bf16_params_present"] and (not c.use_cuda or meta["trainable_dtypes"] == ["torch.float32"]))
    if not ok:
        raise AssertionError(f"model/LoRA verification failed: {json.dumps(meta, default=str)[:2000]}")
    return {k: meta[k] for k in ("total_params_base", "fp16_weight_gib_estimate", "trainable_params_counted",
                                 "trainable_params_peft_reported", "trainable_params_expected_from_modules",
                                 "counts_match", "trainable_pct", "trainable_dtypes", "base_dtypes",
                                 "lora_B_zero_at_init", "load_seconds", "bf16_params_present")} | {
        "base_frozen_check_at_wrap": base_check0, "revision_check": c.rev, "hub_kernels": meta["hub_kernels"]}


def _train_step(c: Ctx, batch: dict) -> dict:
    import torch
    pm, opt, scaler = c.peft_model, c.opt, c.scaler
    batch = {k: v.to(c.device) for k, v in batch.items()}
    scale_before = scaler.get_scale() if scaler else None
    if c.use_cuda:
        with torch.autocast("cuda", dtype=torch.float16):
            out = pm(**batch)
    else:
        out = pm(**batch)
    loss = out.loss
    loss_finite = finite(loss)
    (scaler.scale(loss) if scaler else loss).backward()
    if scaler:
        scaler.unscale_(opt)
    params = [p for p in pm.parameters() if p.requires_grad]
    grads_finite_all = all(p.grad is not None and finite(p.grad) for p in params)
    gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
    if scaler:
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()
    skipped = bool(scaler and scaler.get_scale() < scale_before)
    opt.zero_grad(set_to_none=True)
    return {"loss": float(loss.detach()), "loss_finite": loss_finite, "grad_norm": float(gnorm),
            "grads_finite": grads_finite_all, "skipped_by_scaler": skipped,
            "tokens_nonpad": int(batch["attention_mask"].sum()), "tokens_padded": int(batch["input_ids"].numel()),
            "tokens_supervised": int((batch["labels"] != IGNORE).sum())}


def _sync(c: Ctx) -> None:
    if c.use_cuda:
        import torch
        torch.cuda.synchronize()


def _mem(c: Ctx) -> dict:
    if not c.use_cuda:
        return {}
    import torch
    return {"allocated_gib": round(torch.cuda.memory_allocated() / 2**30, 3),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3)}


def _run_steps(c: Ctx, batches, n: int, label: str) -> list[dict]:
    recs = []
    for i in range(n):
        _sync(c)
        t0 = time.perf_counter()
        r = _train_step(c, next(batches))
        _sync(c)
        r["seconds"] = time.perf_counter() - t0
        r["phase"] = label
        recs.append(r)
        LOG.info("%s step %d/%d loss=%.4f gnorm=%.3f skipped=%s %.3fs", label, i + 1, n, r["loss"], r["grad_norm"],
                 r["skipped_by_scaler"], r["seconds"])
    return recs


def _cycle(examples, mb, pad_id, max_len=None):
    import itertools
    i = 0
    for _ in itertools.count():
        rows = [examples[(i + j) % len(examples)] for j in range(mb)]
        i += mb
        yield collate(rows, pad_id, max_len)


def _worst_case_examples(c: Ctx) -> list[dict]:
    """Synthetic filler sequences exactly max_len long (real diagnostic tokens repeated); last 128 supervised."""
    a = c.args
    stream: list[int] = []
    while len(stream) < a.max_len:
        for e in c.examples:
            stream += e["input_ids"]
    ids = stream[: a.max_len]
    labels = [IGNORE] * (a.max_len - 128) + ids[-128:]
    return [{"input_ids": ids, "labels": labels}] * a.micro_batch


def _summ(recs: list[dict], c: Ctx) -> dict:
    ts = [r["seconds"] for r in recs]
    ok = [r for r in recs if not r["skipped_by_scaler"]]
    tot_t = sum(ts)
    return {
        "steps": len(recs), "mean_step_seconds": round(tot_t / len(ts), 4), "min_step_seconds": round(min(ts), 4),
        "max_step_seconds": round(max(ts), 4), "skipped_by_scaler": len(recs) - len(ok),
        "tokens_padded_per_second": round(sum(r["tokens_padded"] for r in recs) / tot_t, 1),
        "tokens_nonpad_per_second": round(sum(r["tokens_nonpad"] for r in recs) / tot_t, 1),
        "supervised_tokens_per_second": round(sum(r["tokens_supervised"] for r in recs) / tot_t, 1),
        "samples_per_second": round(c.args.micro_batch * len(recs) / tot_t, 3),
        "loss_first": recs[0]["loss"], "loss_last": recs[-1]["loss"],
        "all_losses_finite": all(r["loss_finite"] for r in recs),
        "all_grads_finite_nonskipped": all(r["grads_finite"] for r in ok) if ok else False,
        "memory": _mem(c),
    }


def stage_train(c: Ctx) -> dict:
    import torch
    a = c.args
    pm = c.peft_model
    pm.train()
    hub_kernels_train = assert_no_hub_kernels(pm, "train mode")  # transformers re-kernelizes on mode switches if enabled
    params = [p for p in pm.parameters() if p.requires_grad]
    c.opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    c.scaler = torch.amp.GradScaler("cuda") if c.use_cuda else None
    init = {n: p.detach().to("cpu", copy=True) for n, p in pm.named_parameters() if p.requires_grad}
    c.last_time_breakdown = {}
    # ---- natural-length diagnostic batches: warm-up then measured
    gen = _cycle(c.examples, a.micro_batch, c.pad_id)
    if c.use_cuda:
        torch.cuda.reset_peak_memory_stats()
    warm = _run_steps(c, gen, a.warmup_steps, "warmup_natural")
    mem_after_warm = _mem(c)
    if c.use_cuda:
        torch.cuda.reset_peak_memory_stats()
    meas = _run_steps(c, gen, a.measure_steps, "measured_natural")
    res: dict[str, Any] = {
        "precision": {"autocast": "fp16" if c.use_cuda else "none(cpu fp32 debug)", "bf16": False,
                      "grad_scaler": bool(c.scaler), "base_weights": str(next(pm.parameters()).dtype),
                      "adapter_weights": sorted({str(p.dtype) for p in params})},
        "hub_kernels": hub_kernels_train,
        "micro_batch": a.micro_batch, "max_len": a.max_len, "grad_checkpointing": bool(a.grad_ckpt),
        "warmup": {"steps": len(warm), "memory_after_warmup": mem_after_warm,
                   "mean_step_seconds": round(sum(r["seconds"] for r in warm) / len(warm), 4)},
        "natural_length_measured": _summ(meas, c),
        "natural_sequence_lengths": {"mean_tokens": round(sum(len(e["input_ids"]) for e in c.examples) / len(c.examples), 1),
                                     "max_tokens": max(len(e["input_ids"]) for e in c.examples)},
    }
    # ---- natural-length verdict (evaluated BEFORE the worst-case phase so it is attributable to it)
    wrapped = dict(pm.named_parameters())
    changed = sum(1 for n, p in wrapped.items() if p.requires_grad and not torch.equal(init[n], p.detach().cpu()))
    lora_b_nonzero = any(float(p.detach().abs().max()) > 0 for n, p in wrapped.items() if p.requires_grad and "lora_B" in n)
    base_nat = verify_base_frozen(c.base_snapshot, wrapped)
    nat = config_verdict(warm + meas)
    nat.update({"optimizer_step_updated_adapter": changed > 0 and lora_b_nonzero,
                "adapter_tensors_changed": changed, "adapter_tensors_total": len(init),
                "lora_B_nonzero": lora_b_nonzero, "base_frozen_check": base_nat})
    nat["passed"] = bool(nat["passed"] and nat["optimizer_step_updated_adapter"] and base_nat["ok"])
    res["verdict_natural"] = nat
    # ---- max-length configuration (micro_batch x max_len, padded to max): SEPARATE verdict, never merged with natural
    wc_recs: list[dict] = []
    oom = False
    wc: dict[str, Any] = {"config": {"micro_batch": a.micro_batch, "max_len": a.max_len,
                                     "note": "synthetic filler tokens; every row exactly max_len"}}
    try:
        w_rows = _worst_case_examples(c)
        wgen = iter(lambda: collate(w_rows, c.pad_id, a.max_len), None)
        if c.use_cuda:
            torch.cuda.reset_peak_memory_stats()
        wc_recs += _run_steps(c, wgen, 2, "warmup_worstcase")
        if c.use_cuda:
            torch.cuda.reset_peak_memory_stats()
        wmeas = _run_steps(c, wgen, a.measure_steps, "measured_worstcase")
        wc_recs += wmeas
        wc["measured"] = _summ(wmeas, c)
    except torch.cuda.OutOfMemoryError as e:  # recorded honestly, then recover
        oom = True
        wc["error"] = str(e)[:600]
        wc["suggestion"] = "retry with --micro-batch 1 and/or --grad-ckpt (separate run)"
        c.opt.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
    mx = config_verdict(wc_recs, oom)
    mx["base_frozen_check_after"] = verify_base_frozen(c.base_snapshot, dict(pm.named_parameters()))
    mx["passed"] = bool(mx["passed"] and mx["base_frozen_check_after"]["ok"])
    wc["oom"] = oom
    res["max_len_config"] = wc
    res["verdict_max_len_config"] = mx
    c.loss_trace = [r["loss"] for r in warm + meas]
    res["loss_trace_natural"] = [round(x, 4) for x in c.loss_trace]
    res["estimate"] = _estimate(res, a)
    if not nat["passed"]:
        raise AssertionError(f"natural-length training verdict failed: {json.dumps(nat, default=str)[:1500]}")
    if not mx["passed"]:
        res["_status"] = "partial"  # natural feasibility OK, configured max-len NOT proven -> never reported as full success
        LOG.warning("max-len configuration NOT feasible/verified: %s", json.dumps(mx, default=str)[:800])
    return res


def _estimate(res: dict, a) -> dict:
    """ESTIMATE (not an observation): full-run duration from measured step time. Assumptions are explicit."""
    n_train, epochs = a.assume_train_rows, a.assume_epochs
    out: dict[str, Any] = {"is_estimate": True, "assumptions": {
        "train_rows": n_train, "epochs": epochs, "micro_batch": a.micro_batch, "grad_accum": a.grad_accum,
        "note": "forward+backward+optimizer step per micro-batch is timed; the real run's grad-accumulation "
                f"does one optimizer step per {a.grad_accum} micro-batches, so optimizer cost here is a slight overestimate; "
                "no eval/checkpoint time included"}}
    for key, label in (("natural_length_measured", "lower_bound_natural_lengths"),
                       ("max_len_config", "upper_bound_all_rows_padded_to_max_len")):
        m = res.get(key, {}) if key == "natural_length_measured" else res.get("max_len_config", {}).get("measured", {})
        if "mean_step_seconds" in m:
            steps = math.ceil(n_train / a.micro_batch) * epochs
            out[label] = {"micro_batch_steps": steps, "hours": round(steps * m["mean_step_seconds"] / 3600, 2)}
    return out


def stage_persistence(c: Ctx) -> dict:
    import torch
    from peft import PeftModel
    a = c.args
    pm = c.peft_model
    adir = c.work / "adapter"
    pm.eval()
    kernels_a = assert_no_hub_kernels(pm, "persistence, original model")
    batch = {k: v.to(c.device) for k, v in collate(c.examples[: a.micro_batch], c.pad_id).items()}
    prompt_ids = c.tok(build_prompt_text(c.tok, DIAG_EXAMPLES[0][0]), add_special_tokens=False,
                       return_tensors="pt")["input_ids"].to(c.device)

    def fwd_and_gen(m):
        ac = torch.autocast("cuda", dtype=torch.float16) if c.use_cuda else contextlib.nullcontext()
        with torch.no_grad(), ac:
            logits = m(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.float().cpu()
            gen = m.generate(input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids), max_new_tokens=a.gen_tokens,
                             do_sample=False, temperature=None, top_p=None, top_k=None,
                             pad_token_id=c.pad_id, eos_token_id=c.tok.eos_token_id, use_cache=True)
        return logits, gen[0, prompt_ids.shape[1]:].cpu().tolist()

    logits_a, gen_a = fwd_and_gen(pm)
    # save_embedding_layers=False: PEFT's 'auto' mode downloads the base config from the UNPINNED `main` branch to compare
    # vocab sizes; embeddings are never LoRA targets here, so nothing is lost and no unpinned request is made
    pm.save_pretrained(adir, save_embedding_layers=False)
    c.tok.save_pretrained(adir)
    files = sorted(f.name for f in adir.iterdir())
    size = sum(f.stat().st_size for f in adir.iterdir())
    # release
    c.opt = c.scaler = None
    del pm, c.peft_model, c.model
    c.peft_model = c.model = None
    gc.collect()
    if c.use_cuda:
        torch.cuda.empty_cache()
    mem_released = _mem(c)
    # reload same pinned base + adapter
    base = _build_model(c, for_reload=True)
    pm2 = PeftModel.from_pretrained(base, adir)
    pm2.eval()
    kernels_b = hub_kernel_status(pm2)
    from transformers import AutoTokenizer
    tok2 = AutoTokenizer.from_pretrained(adir)  # the SAVED tokenizer config, not the hub copy
    tok_cmp = compare_tokenizers(c.tok, tok2, DIAG_EXAMPLES, a.max_len)
    try:
        acfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
        adapter_base = {"base_model_name_or_path": acfg.get("base_model_name_or_path"), "revision": acfg.get("revision"),
                        "r": acfg.get("r"), "lora_alpha": acfg.get("lora_alpha")}
    except Exception as e:  # noqa: BLE001
        adapter_base = {"error": f"{type(e).__name__}: {e}"}
    logits_b, gen_b = fwd_and_gen(pm2)
    max_diff = float((logits_a - logits_b).abs().max())
    text = c.tok.decode(gen_b, skip_special_tokens=False)
    res = {"adapter_dir_is_temporary": str(adir), "adapter_files": files, "adapter_bytes": size,
           "memory_after_release": mem_released, "logits_max_abs_diff": max_diff, "logits_tolerance": a.logit_tol,
           "logits_match": max_diff <= a.logit_tol, "generated_ids_identical": gen_a == gen_b,
           "generated_token_count": len(gen_b), "generated_text_untrained_diagnostic": text[:300],
           "tokenizer_reload": tok_cmp, "adapter_config_base": adapter_base,
           "reloaded_adapter_dtypes": sorted({str(p.dtype) for n, p in pm2.named_parameters() if "lora_" in n}),
           "hub_kernels": {"original": kernels_a, "reloaded": kernels_b},
           "adapter_config_revision_pinned": a.debug_cpu_tiny or adapter_base.get("revision") == a.revision}
    if (not (res["logits_match"] and res["generated_ids_identical"] and tok_cmp["ok"] and kernels_b["disabled"]
             and res["adapter_config_revision_pinned"])
            or "adapter_model.safetensors" not in files):
        raise AssertionError(f"adapter persistence check failed: {res}")
    return res


# ----------------------------------------------------------------------------- orchestration
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-id", default=DEFAULT_MODEL)
    p.add_argument("--revision", default=None, help="exact HF commit sha (recorded; required for acceptance runs)")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "phase01"),
                   help="base dir; each run writes to <out-dir>/runs/<utc-timestamp>_<model>/ (never overwritten)")
    p.add_argument("--run-dir", default=None, help="exact, NEW (or empty) run directory; overrides --out-dir/runs/...")
    p.add_argument("--work-dir", default=None, help="scratch dir for the diagnostic adapter (never commit)")
    p.add_argument("--max-len", type=int, default=768, help="training max_seq_len (configs/training.yaml); worst case = micro-batch x this")
    p.add_argument("--micro-batch", type=int, default=2, help="training micro_batch_size; fallback 1 (then --grad-accum 16)")
    p.add_argument("--grad-accum", type=int, default=8, help="training gradient_accumulation_steps (recorded as evidence; timing only)")
    p.add_argument("--warmup-steps", type=int, default=3)
    p.add_argument("--measure-steps", type=int, default=8)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gen-tokens", type=int, default=48)
    p.add_argument("--logit-tol", type=float, default=1e-3)
    p.add_argument("--assume-train-rows", type=int, default=1600)
    p.add_argument("--assume-epochs", type=int, default=3)
    p.add_argument("--allow-non-t4", action="store_true", help="diagnostic only; result flagged non-compliant")
    p.add_argument("--debug-cpu-tiny", action="store_true",
                   help="LOCAL logic check: tiny random Qwen3 on CPU; --model-id must give a tokenizer. Not evidence.")
    a = p.parse_args(argv)
    if a.revision is None and not a.debug_cpu_tiny:
        p.error("--revision is required (exact commit sha) for reproducibility")
    return a


def make_run_dir(a) -> Path:
    if a.run_dir:
        return Path(a.run_dir)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = a.model_id.replace("\\", "/").rstrip("/").split("/")[-1].lower()
    return Path(a.out_dir) / "runs" / f"{ts}_{slug}_mb{a.micro_batch}{'_gc' if a.grad_ckpt else ''}"


def main(argv=None) -> int:
    a = parse_args(argv)
    out = make_run_dir(a)
    if out.exists() and any(out.iterdir()):
        print(f"REFUSING to reuse non-empty run dir (evidence is never overwritten): {out}", file=sys.stderr)
        return 3
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out / "smoke_test.log", mode="w", encoding="utf-8")])
    LOG.info("RUN_DIR=%s", out)
    disable_hub_kernels()  # before any model is built (see src.model_loader)
    import numpy as np
    import torch
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    c = Ctx(a, out)
    results: dict[str, Any] = {"run_id": out.name, "run_dir": str(out), "started_utc": now(), "args": vars(a),
                               "overall": "incomplete", "stages": {}}
    jdump(results, out / "smoke_test.json")  # an interrupted run stays visibly 'incomplete', never looks like success
    stages = [("env", stage_env), ("tokenizer", stage_tokenizer), ("model_lora", stage_model),
              ("train", stage_train), ("persistence", stage_persistence)]
    failed = partial = False
    for name, fn in stages:
        if failed:
            results["stages"][name] = {"status": "skipped", "reason": "earlier stage failed"}
            continue
        LOG.info("=== stage: %s", name)
        t0 = time.time()
        try:
            r = fn(c)
            status = "pass"
            if isinstance(r, dict) and r.pop("_status", None) == "partial":
                status, partial = "partial", True
            results["stages"][name] = {"status": status, "seconds": round(time.time() - t0, 2), "result": r}
        except Exception as e:  # noqa: BLE001 - recorded verbatim, never swallowed
            failed = True
            tb = traceback.format_exc()
            LOG.error("stage %s FAILED:\n%s", name, tb)
            results["stages"][name] = {"status": "fail", "seconds": round(time.time() - t0, 2),
                                       "error": f"{type(e).__name__}: {e}"[:2000], "traceback": tb}
        jdump(results, out / "smoke_test.json")
    results["finished_utc"] = now()
    results["overall"] = "fail" if failed else ("partial" if partial else "pass")
    results["compliance"] = compute_compliance(results["stages"], c.env_info, c.gpu_info, c.rev, a.debug_cpu_tiny)
    jdump(results, out / "smoke_test.json")
    mm = {"requested_repo_id": a.model_id, "requested_revision": a.revision, "revision_check": c.rev,
          "resolved_commit_hash_from_loaded_config": c.revision_resolved, "hub": c.hub_meta,
          "timestamp_utc": now(), "tokenizer": results["stages"].get("tokenizer", {}).get("result"),
          "model": c.model_meta, "is_debug_tiny_model": a.debug_cpu_tiny}
    jdump(mm, out / "model_metadata.json")
    LOG.info("OVERALL: %s | technical_gpu_feasibility(natural)=%s | assignment_compliance=%s | failed=%s unresolved=%s",
             results["overall"].upper(), results["compliance"]["technical_gpu_feasibility_natural_length"],
             results["compliance"]["assignment_compliance"], results["compliance"]["failed_checks"],
             results["compliance"]["unresolved_checks"])
    LOG.info("artifacts in %s", out)
    return 1 if failed else (2 if partial else 0)


if __name__ == "__main__":
    sys.exit(main())
