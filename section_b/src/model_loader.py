"""Model/tokenizer loading shared by baseline and fine-tuned evaluation. Heavy imports are lazy."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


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

    dev = resolve_device(device)
    dt = resolve_dtype(dtype, dev)
    tok = AutoTokenizer.from_pretrained(tokenizer_name or model_name, revision=revision)
    tok.padding_side = "left"  # required for batched decoder-only generation
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, dtype=dt)
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.to(dev).eval()
    info = {"model_name": model_name, "requested_revision": revision,
            "resolved_commit": getattr(model.config, "_commit_hash", None), "adapter_dir": adapter_dir,
            "dtype": str(dt).replace("torch.", ""), "device": dev,
            "chat_template_sha256": chat_template_sha256(tok),
            "eos_token_id": tok.eos_token_id, "pad_token_id": tok.pad_token_id,
            "libraries": library_versions()}
    return LoadedModel(model, tok, dev, info["dtype"], info)
