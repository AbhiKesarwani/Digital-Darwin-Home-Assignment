"""Training-example construction: same prompt + non-thinking chat template as evaluation, response-only labels.

Example = render_prompt(text)            -> labels -100 (system, user, assistant prefix incl. empty think block)
        + target_text(output) + EOS      -> labels = token ids (complete JSON + <|im_end|> supervised)
Prompt and completion are tokenized SEPARATELY (exact loss boundary) and the boundary is checked against joint
tokenization. Nothing is ever truncated: an example longer than max_seq_len is an error, not a silent cut.
"""
from __future__ import annotations

import hashlib
import statistics
from dataclasses import dataclass
from typing import Iterable, Sequence

from src.prompts import render_prompt, target_text
from src.schema import ExtractionOutput

IGNORE_INDEX = -100
TRAINING_SPLITS = ("train", "validation")  # the test split is never accepted by this module


class TrainingDataError(ValueError):
    pass


@dataclass
class TrainExample:
    id: str
    input_ids: list[int]
    labels: list[int]
    prompt_len: int
    completion_len: int
    boundary_consistent: bool
    completion_text: str

    @property
    def length(self) -> int:
        return len(self.input_ids)

    @property
    def n_supervised(self) -> int:
        return sum(x != IGNORE_INDEX for x in self.labels)


def build_example(tok, record: dict, enable_thinking: bool = False) -> TrainExample:
    """Tokenize one frozen record. The gold output is validated against the strict schema before use."""
    out = ExtractionOutput.model_validate(record["output"]).model_dump()
    prompt = render_prompt(tok, record["input"], enable_thinking)
    completion = target_text(out) + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(completion, add_special_tokens=False)["input_ids"]
    joint = tok(prompt + completion, add_special_tokens=False)["input_ids"]
    ids = list(p_ids) + list(c_ids)
    return TrainExample(record["id"], ids, [IGNORE_INDEX] * len(p_ids) + list(c_ids), len(p_ids), len(c_ids),
                        joint == ids, completion)


def check_example(tok, ex: TrainExample, max_seq_len: int) -> list[str]:
    """Problems that make an example unusable (each is fatal: no silent truncation, no empty supervision)."""
    errs = []
    if ex.length > max_seq_len:
        errs.append(f"length {ex.length} > max_seq_len {max_seq_len} (would truncate)")
    if ex.n_supervised == 0:
        errs.append("zero supervised tokens")
    if ex.labels and ex.labels[-1] != tok.eos_token_id:
        errs.append("last supervised token is not EOS")
    if not ex.boundary_consistent:
        errs.append("prompt/completion tokenization differs from joint tokenization at the boundary")
    if any(x != IGNORE_INDEX for x in ex.labels[: ex.prompt_len]) or any(x == IGNORE_INDEX for x in ex.labels[ex.prompt_len:]):
        errs.append("label mask does not match prompt/completion split")
    if tok.decode([x for x in ex.labels if x != IGNORE_INDEX]) != ex.completion_text:
        errs.append("supervised tokens do not decode to the target text")
    return errs


def _stats(xs: Sequence[int]) -> dict:
    if not xs:
        return {"n": 0}
    s = sorted(xs)

    def q(p: float) -> int:
        return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]
    return {"n": len(s), "min": s[0], "mean": round(statistics.fmean(s), 2), "p50": q(0.5), "p90": q(0.9),
            "p95": q(0.95), "p99": q(0.99), "max": s[-1]}


def length_report(examples: Sequence[TrainExample], max_seq_len: int | None = None) -> dict:
    rep = {"total": _stats([e.length for e in examples]), "prompt": _stats([e.prompt_len for e in examples]),
           "completion": _stats([e.completion_len for e in examples]),
           "supervised_tokens": sum(e.n_supervised for e in examples)}
    if max_seq_len is not None:
        rep["max_seq_len"] = max_seq_len
        rep["n_over_max_seq_len"] = sum(e.length > max_seq_len for e in examples)
        rep["headroom_tokens"] = max_seq_len - rep["total"]["max"] if examples else None
    return rep


def prepare_split(tok, records: Iterable[dict], max_seq_len: int, split: str, enable_thinking: bool = False
                  ) -> tuple[list[TrainExample], dict]:
    """Build and verify every example of a training split; raise TrainingDataError listing ALL problems."""
    if split not in TRAINING_SPLITS:
        raise TrainingDataError(f"split {split!r} may not be used for training/selection (allowed: {TRAINING_SPLITS})")
    exs, problems = [], []
    for r in records:
        ex = build_example(tok, r, enable_thinking)
        errs = check_example(tok, ex, max_seq_len)
        if errs:
            problems.append({"id": r["id"], "errors": errs})
        exs.append(ex)
    ids = [e.id for e in exs]
    if len(set(ids)) != len(ids):
        problems.append({"id": "*", "errors": ["duplicate record ids"]})
    rep = {"split": split, "n_examples": len(exs), **length_report(exs, max_seq_len), "problems": problems}
    if problems:
        raise TrainingDataError(f"{split}: {len(problems)} unusable examples, first: {problems[:3]}")
    return exs, rep


def text_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()


def assert_no_overlap(train_records: Sequence[dict], val_records: Sequence[dict], test_inputs: Sequence[str]) -> dict:
    """Leakage guard: no shared ids between train/validation and no input text shared with any other split.
    Only hashes of the test INPUT texts are compared; test labels are never read."""
    tr = {text_hash(r["input"]) for r in train_records}
    va = {text_hash(r["input"]) for r in val_records}
    te = {text_hash(t) for t in test_inputs}
    rep = {"train_val_id_overlap": len({r["id"] for r in train_records} & {r["id"] for r in val_records}),
           "train_val_text_overlap": len(tr & va), "train_test_text_overlap": len(tr & te), "val_test_text_overlap": len(va & te)}
    if any(rep.values()):
        raise TrainingDataError(f"split leakage detected: {rep}")
    return rep
