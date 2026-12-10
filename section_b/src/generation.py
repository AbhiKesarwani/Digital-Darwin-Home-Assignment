"""Deterministic (greedy) batched generation. Inputs carry NO gold output: items are (id, text) only."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable, Sequence

from src.prompts import render_prompt


@dataclass(frozen=True)
class InferenceItem:
    id: str
    text: str


@dataclass
class GenerationResult:
    id: str
    raw_response: str
    n_prompt_tokens: int
    n_new_tokens: int
    finish_reason: str  # "eos" | "max_new_tokens" | "error"
    error: str | None = None

    def to_json(self) -> dict:
        return asdict(self)


def items_from_records(records: Iterable[dict]) -> list[InferenceItem]:
    """Only `id` and `input` are read; `output` is deliberately never touched."""
    return [InferenceItem(id=r["id"], text=r["input"]) for r in records]


def generate(loaded, items: Sequence[InferenceItem], *, batch_size: int = 8, max_new_tokens: int = 128,
             enable_thinking: bool = False, on_batch: Callable[[list[GenerationResult]], None] | None = None,
             ) -> list[GenerationResult]:
    """Greedy decode in input order; only newly generated tokens are decoded. Batch errors fall back to size 1."""
    import torch
    tok, model = loaded.tokenizer, loaded.model
    eos = tok.eos_token_id
    results: list[GenerationResult] = []

    def run(batch: Sequence[InferenceItem]) -> list[GenerationResult]:
        prompts = [render_prompt(tok, it.text, enable_thinking) for it in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id, eos_token_id=eos,
                                 temperature=None, top_p=None, top_k=None)
        plen = enc["input_ids"].shape[1]
        res = []
        for i, it in enumerate(batch):
            new = out[i, plen:].tolist()
            ended = eos in new
            if ended:
                new = new[: new.index(eos)]
            else:  # strip right-padding if pad != eos
                while new and new[-1] == tok.pad_token_id:
                    new.pop()
            res.append(GenerationResult(it.id, tok.decode(new, skip_special_tokens=True),
                                        int(enc["attention_mask"][i].sum()), len(new) + (1 if ended else 0),
                                        "eos" if ended else "max_new_tokens"))
        return res

    for s in range(0, len(items), batch_size):
        batch = items[s:s + batch_size]
        try:
            br = run(batch)
        except Exception as e:  # noqa: BLE001 - record per-item failure, never drop records
            br = []
            for it in batch:
                try:
                    br.extend(run([it]))
                except Exception as e1:  # noqa: BLE001
                    br.append(GenerationResult(it.id, "", 0, 0, "error", f"{type(e1).__name__}: {e1} (batch: {e})"))
        results.extend(br)
        if on_batch:
            on_batch(br)
    return results


def timed(fn: Callable[[], Any]):
    t = time.perf_counter()
    v = fn()
    return v, time.perf_counter() - t
