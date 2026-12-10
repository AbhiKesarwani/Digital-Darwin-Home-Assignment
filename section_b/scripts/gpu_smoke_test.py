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
                                         "padding_labels_ignored", "no_truncation"))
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


def finite(t) -> bool:
    import torch
    return bool(torch.isfinite(t).all().item())


# ----------------------------------------------------------------------------- stages
class Ctx:
    """Shared mutable state across stages."""

    def __init__(self, args):
        self.args = args
        self.out = Path(args.out_dir)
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
                     "bf16_supported_by_torch_report": torch.cuda.is_bf16_supported(),
                     "bf16_used": False, "is_t4": "T4" in p.name})
        # real fp16 compute check
        x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
        info["fp16_matmul_finite"] = finite(x @ x)
        env["nvidia_smi"] = _run(["nvidia-smi"])
    else:
        info.update({"gpu_name": None, "is_t4": False})
    env["torch"] = {"version": torch.__version__, "cuda_runtime": torch.version.cuda}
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
        m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    else:
        m = AutoModelForCausalLM.from_pretrained(a.model_id, revision=a.revision, dtype=dtype)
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
        "resolved_commit_hash": c.revision_resolved,
        "attn_implementation": getattr(cfgm, "_attn_implementation", None),
    }
    if missing:
        raise RuntimeError(f"target modules not found: {missing}")
    # snapshot a few base tensors to prove the base stays frozen
    sample_names = [n for n, _ in model.named_parameters()][:2] + [n for n, _ in model.named_parameters()][-3:]
    pdict = dict(model.named_parameters())
    c.base_snapshot = {n: pdict[n].detach().to("cpu", copy=True) for n in sample_names}
    c.q_proj_name = dims[0][0] + ".weight"
    c.base_snapshot[c.q_proj_name] = pdict[c.q_proj_name].detach().to("cpu", copy=True)

    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    lcfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, bias="none",
                      task_type="CAUSAL_LM", target_modules=TARGET_MODULES)
    pm = get_peft_model(model, lcfg)
    c.model, c.peft_model = model, pm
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
    ok = (meta["counts_match"] and meta["trainable_all_lora"] and meta["frozen_has_no_lora"] and lora_b_zero
          and not meta["bf16_params_present"] and (not c.use_cuda or meta["trainable_dtypes"] == ["torch.float32"]))
    if not ok:
        raise AssertionError(f"model/LoRA verification failed: {json.dumps(meta, default=str)[:2000]}")
    return {k: meta[k] for k in ("total_params_base", "fp16_weight_gib_estimate", "trainable_params_counted",
                                 "trainable_params_peft_reported", "trainable_params_expected_from_modules",
                                 "counts_match", "trainable_pct", "trainable_dtypes", "base_dtypes",
                                 "lora_B_zero_at_init", "load_seconds")}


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
        "micro_batch": a.micro_batch, "max_len": a.max_len, "grad_checkpointing": bool(a.grad_ckpt),
        "warmup": {"steps": len(warm), "memory_after_warmup": mem_after_warm,
                   "mean_step_seconds": round(sum(r["seconds"] for r in warm) / len(warm), 4)},
        "natural_length_measured": _summ(meas, c),
        "natural_sequence_lengths": {"mean_tokens": round(sum(len(e["input_ids"]) for e in c.examples) / len(c.examples), 1),
                                     "max_tokens": max(len(e["input_ids"]) for e in c.examples)},
    }
    # ---- worst case: micro_batch x max_len (padded-to-max) -> memory upper bound at this config
    try:
        wc = _worst_case_examples(c)
        wgen = iter(lambda: collate(wc, c.pad_id, a.max_len), None)
        if c.use_cuda:
            torch.cuda.reset_peak_memory_stats()
        _run_steps(c, wgen, 2, "warmup_worstcase")
        if c.use_cuda:
            torch.cuda.reset_peak_memory_stats()
        wmeas = _run_steps(c, wgen, a.measure_steps, "measured_worstcase")
        res["worst_case_maxlen_measured"] = _summ(wmeas, c)
        res["worst_case_maxlen_measured"]["note"] = "synthetic filler tokens, every row exactly max_len, micro_batch rows"
    except torch.cuda.OutOfMemoryError as e:  # recorded honestly, then recover
        res["worst_case_maxlen_measured"] = {"oom": True, "error": str(e)[:600],
                                             "suggestion": "retry with --micro-batch 1 and/or --grad-ckpt"}
        c.opt.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
    # ---- parameter-update / frozen-base verification
    changed = sum(1 for n, p in pm.named_parameters() if p.requires_grad and not torch.equal(init[n], p.detach().cpu()))
    lora_b_nonzero = any(float(p.detach().abs().max()) > 0 for n, p in pm.named_parameters() if p.requires_grad and "lora_B" in n)
    pdict = dict(c.model.named_parameters())
    base_unchanged = all(torch.equal(v, pdict[n].detach().cpu()) for n, v in c.base_snapshot.items() if n in pdict)
    res["updates"] = {"trainable_tensors": len(init), "tensors_changed": changed, "lora_B_nonzero_after_training": lora_b_nonzero,
                      "base_snapshot_tensors_checked": len(c.base_snapshot), "base_params_unchanged": bool(base_unchanged)}
    all_meas = meas
    res["verdict"] = {
        "forward_loss_finite": all(r["loss_finite"] for r in warm + meas),
        "backward_ok_and_grads_finite": all(r["grads_finite"] for r in warm + meas if not r["skipped_by_scaler"]),
        "optimizer_step_updated_adapter": changed > 0 and lora_b_nonzero,
        "base_unchanged": bool(base_unchanged),
        "at_least_one_nonskipped_step": any(not r["skipped_by_scaler"] for r in warm + all_meas),
    }
    c.loss_trace = [r["loss"] for r in warm + meas]
    res["loss_trace_natural"] = [round(x, 4) for x in c.loss_trace]
    res["estimate"] = _estimate(res, a)
    if not all(res["verdict"].values()):
        raise AssertionError(f"training verdict failed: {res['verdict']}")
    return res


def _estimate(res: dict, a) -> dict:
    """ESTIMATE (not an observation): full-run duration from measured step time. Assumptions are explicit."""
    n_train, epochs = a.assume_train_rows, a.assume_epochs
    out: dict[str, Any] = {"is_estimate": True, "assumptions": {
        "train_rows": n_train, "epochs": epochs, "micro_batch": a.micro_batch,
        "note": "forward+backward+optimizer step per micro-batch is timed; the real run's grad-accumulation "
                "does one optimizer step per 8 micro-batches, so optimizer cost here is a slight overestimate; "
                "no eval/checkpoint time included"}}
    for key, label in (("natural_length_measured", "lower_bound_natural_lengths"),
                       ("worst_case_maxlen_measured", "upper_bound_all_rows_padded_to_max_len")):
        m = res.get(key, {})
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
    pm.save_pretrained(adir)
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
    logits_b, gen_b = fwd_and_gen(pm2)
    max_diff = float((logits_a - logits_b).abs().max())
    text = c.tok.decode(gen_b, skip_special_tokens=False)
    res = {"adapter_dir_is_temporary": str(adir), "adapter_files": files, "adapter_bytes": size,
           "memory_after_release": mem_released, "logits_max_abs_diff": max_diff, "logits_tolerance": a.logit_tol,
           "logits_match": max_diff <= a.logit_tol, "generated_ids_identical": gen_a == gen_b,
           "generated_token_count": len(gen_b), "generated_text_untrained_diagnostic": text[:300],
           "reloaded_adapter_dtypes": sorted({str(p.dtype) for n, p in pm2.named_parameters() if "lora_" in n})}
    if not (res["logits_match"] and res["generated_ids_identical"]) or "adapter_model.safetensors" not in files:
        raise AssertionError(f"adapter persistence check failed: {res}")
    return res


# ----------------------------------------------------------------------------- orchestration
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-id", default=DEFAULT_MODEL)
    p.add_argument("--revision", default=None, help="exact HF commit sha (recorded; required for acceptance runs)")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "phase01"))
    p.add_argument("--work-dir", default=None, help="scratch dir for the diagnostic adapter (never commit)")
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--micro-batch", type=int, default=2)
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


def main(argv=None) -> int:
    a = parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out / "smoke_test.log", mode="w", encoding="utf-8")])
    import numpy as np
    import torch
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    c = Ctx(a)
    results: dict[str, Any] = {"started_utc": now(), "args": vars(a), "stages": {},
                               "assignment_compliant_run": not a.debug_cpu_tiny and not a.allow_non_t4}
    stages = [("env", stage_env), ("tokenizer", stage_tokenizer), ("model_lora", stage_model),
              ("train", stage_train), ("persistence", stage_persistence)]
    failed = False
    for name, fn in stages:
        if failed:
            results["stages"][name] = {"status": "skipped", "reason": "earlier stage failed"}
            continue
        LOG.info("=== stage: %s", name)
        t0 = time.time()
        try:
            r = fn(c)
            results["stages"][name] = {"status": "pass", "seconds": round(time.time() - t0, 2), "result": r}
        except Exception as e:  # noqa: BLE001 - recorded verbatim, never swallowed
            failed = True
            tb = traceback.format_exc()
            LOG.error("stage %s FAILED:\n%s", name, tb)
            results["stages"][name] = {"status": "fail", "seconds": round(time.time() - t0, 2),
                                       "error": f"{type(e).__name__}: {e}"[:2000], "traceback": tb}
        jdump(results, out / "smoke_test.json")
    results["finished_utc"] = now()
    results["overall"] = "pass" if not failed else "fail"
    jdump(results, out / "smoke_test.json")
    mm = {"requested_repo_id": a.model_id, "requested_revision": a.revision,
          "resolved_commit_hash_from_loaded_config": c.revision_resolved, "timestamp_utc": now(),
          "tokenizer": results["stages"].get("tokenizer", {}).get("result"), "model": c.model_meta,
          "is_debug_tiny_model": a.debug_cpu_tiny}
    try:
        from huggingface_hub import model_info
        if not a.debug_cpu_tiny:
            mi = model_info(a.model_id, revision=a.revision)
            mm["hub"] = {"sha": mi.sha, "license": (mi.card_data.to_dict() if mi.card_data else {}).get("license"),
                         "gated": mi.gated, "last_modified": str(mi.last_modified),
                         "safetensors_total_params": getattr(getattr(mi, "safetensors", None), "total", None)}
    except Exception as e:  # noqa: BLE001
        mm["hub_error"] = f"{type(e).__name__}: {e}"
    jdump(mm, out / "model_metadata.json")
    LOG.info("OVERALL: %s  (artifacts in %s)", results["overall"].upper(), out)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
