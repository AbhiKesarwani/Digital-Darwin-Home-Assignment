"""Synthetic training fixtures (invented records; never dataset rows) + a tiny CPU training config."""
from __future__ import annotations

import copy

INTENTS = ["late_delivery", "refund_status", "damaged_item", "other"]


def synthetic_records(n: int = 8, prefix: str = "syn") -> list[dict]:
    out = []
    for i in range(n):
        out.append({"id": f"{prefix}-{i:03d}",
                    "input": f"order {100 + i} late hai, Pune me {i * 10 + 5} rs ka atta" + " pls" * (i % 3),
                    "output": {"intent": INTENTS[i % 4], "sentiment": "negative" if i % 2 else "neutral",
                               "order_id": str(100 + i) if i % 3 else None, "product_name": "atta" if i % 2 else None,
                               "city": "Pune" if i % 4 else None, "amount_inr": i * 10 + 5 if i % 2 else None}})
    return out


BASE_CFG = {
    "run_name": "tiny-test",
    "model": {"name": "tiny-random-qwen3", "revision": "none", "dtype": "float32", "device": "cpu"},
    "data": {"profile": "final", "train_split": "train", "validation_split": "validation"},
    "prompt": {"enable_thinking": False},
    "lora": {"r": 4, "alpha": 8, "dropout": 0.05, "bias": "none",
             "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
    "training": {"epochs": 2, "max_steps": None, "micro_batch_size": 2, "gradient_accumulation_steps": 2,
                 "learning_rate": 1e-2, "weight_decay": 0.0, "adam_betas": [0.9, 0.999], "adam_eps": 1e-8,
                 "optimizer": "adamw", "scheduler": "cosine", "warmup_ratio": 0.1, "max_grad_norm": 1.0,
                 "max_seq_len": 4096, "seed": 7, "fp16": False, "gradient_checkpointing": False},
    "logging_steps": 1,
    "evaluation": {"eval_steps": 1, "eval_each_epoch": True, "eval_batch_size": 4, "early_stopping_patience": None,
                   "early_stopping_min_delta": 0.0, "reload_logit_tolerance": 1e-4},
    "checkpointing": {"save_steps": 1, "save_total_limit": 2},
    "safety": {"max_consecutive_skipped_steps": 3, "max_nonfinite_losses": 2},
    "gates": {"gpu_smoke_test_json": None, "baseline_dir": "artifacts/baseline",
              "required_baseline_splits": ["validation", "test"], "min_python": "3.11"},
    "output_dir": "artifacts/training",
}


def cfg(**over) -> dict:
    c = copy.deepcopy(BASE_CFG)
    for path, v in over.items():
        sec, _, key = path.partition("__")
        if key:
            c[sec][key] = v
        else:
            c[sec] = v
    return c
