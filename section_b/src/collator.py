"""Dynamic right-padding collator. Attention mask comes from true lengths (never from the pad id)."""
from __future__ import annotations

from typing import Sequence

from src.training_data import IGNORE_INDEX, TrainExample


class Collator:
    def __init__(self, pad_token_id: int, pad_to_multiple_of: int | None = None):
        if pad_token_id is None:
            raise ValueError("pad_token_id is required")
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, examples: Sequence[TrainExample]) -> dict:
        import torch
        if not examples:
            raise ValueError("empty batch")
        L = max(e.length for e in examples)
        if self.pad_to_multiple_of:
            m = self.pad_to_multiple_of
            L = ((L + m - 1) // m) * m
        ids, labels, att = [], [], []
        for e in examples:
            n = e.length
            ids.append(e.input_ids + [self.pad_token_id] * (L - n))
            labels.append(e.labels + [IGNORE_INDEX] * (L - n))
            att.append([1] * n + [0] * (L - n))
        return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(att, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long)}
