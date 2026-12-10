"""Model/tokenizer loading shared by baseline and fine-tuned evaluation. Heavy imports are lazy."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Any


HUB_KERNELS_ENV = "USE_HUB_KERNELS"


def disable_hub_kernels() -> None:
    """Use native PyTorch layers everywhere (training, validation, reload checks, evaluation).

    transformers 5.x depends on the `kernels` package and, by default, swaps RMSNorm/rotary/SiLU for layers downloaded at
    runtime from the `kernels-community` Hub org, re-kernelizing on every train()/eval() mode switch. On the Phase 01B T4
    run the trained model (kernelized by .train()/.eval()) was compared with a freshly loaded native model: logits
    differed by 0.316 although the adapter was saved correctly. Unpinned remote code also breaks reproducibility.
    Setting the variable is read by every later from_pretrained(); loaders additionally pass use_kernels=False."""
    os.environ[HUB_KERNELS_ENV] = "NO"


def hub_kernel_status(model) -> dict:
    """Every transformers PreTrainedModel inside `model` (also inside a PEFT wrapper) must report use_kernels False."""
    from transformers import PreTrainedModel
    found = [name or "<root>" for name, mod in model.named_modules()
             if isinstance(mod, PreTrainedModel) and getattr(mod, "use_kernels", False)]
    return {"env": os.environ.get(HUB_KERNELS_ENV), "kernelized_models": found, "disabled": not found}


def assert_no_hub_kernels(model, where: str) -> dict:
    st = hub_kernel_status(model)
    if not st["disabled"]:
        raise RuntimeError(f"Hub kernels active ({where}): {st['kernelized_models']}; native layers are required")
    return st


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(name: str, device: str):
    import torch
    table = {"float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16,
             "bf16": torch.bfloat16, "float32": torch.float32, "fp32": torch.float32}
    if name == "auto":
        return torch.float16 if device == "cuda" else torch.float32
    if name not in table:
        raise ValueError(f"unknown dtype {name!r}")
    return table[name]


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    device: str
    dtype: str
    info: dict = field(default_factory=dict)


def chat_template_sha256(tokenizer) -> str | None:
    t = getattr(tokenizer, "chat_template", None)
    return hashlib.sha256(t.encode("utf-8")).hexdigest() if isinstance(t, str) else None


def library_versions() -> dict:
    out = {}
    for name in ("torch", "transformers", "peft", "accelerate", "tokenizers", "pydantic"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001 - optional library
            out[name] = None
    return out


def load_model(model_name: str, revision: str | None, dtype: str = "auto", device: str = "auto",
               adapter_dir: str | None = None, tokenizer_name: str | None = None) -> LoadedModel:
    """Load tokenizer + causal LM. `adapter_dir` (optional) loads a PEFT LoRA adapter for the fine-tuned model."""
    import torch  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer

    disable_hub_kernels()
    dev = resolve_device(device)
    dt = resolve_dtype(dtype, dev)
    tok = AutoTokenizer.from_pretrained(tokenizer_name or model_name, revision=revision)
    tok.padding_side = "left"  # required for batched decoder-only generation
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, dtype=dt, use_kernels=False)
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.to(dev).eval()
    kernels = assert_no_hub_kernels(model, "load_model")
    info = {"model_name": model_name, "requested_revision": revision,
            "resolved_commit": getattr(model.config, "_commit_hash", None), "adapter_dir": adapter_dir,
            "dtype": str(dt).replace("torch.", ""), "device": dev,
            "chat_template_sha256": chat_template_sha256(tok),
            "hub_kernels": kernels, "eos_token_id": tok.eos_token_id, "pad_token_id": tok.pad_token_id,
            "libraries": library_versions()}
    return LoadedModel(model, tok, dev, info["dtype"], info)
