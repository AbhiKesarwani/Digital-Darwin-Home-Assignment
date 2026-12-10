import pytest

torch = pytest.importorskip("torch")

from src.collator import Collator  # noqa: E402
from src.prompts import render_prompt, target_text  # noqa: E402
from src.tiny_model import make_tokenizer  # noqa: E402
from src.training_data import (IGNORE_INDEX, TrainingDataError, assert_no_overlap, build_example,  # noqa: E402
                               check_example, length_report, prepare_split)
from tests.training_fixtures import synthetic_records  # noqa: E402

TOK = make_tokenizer()
RECS = synthetic_records(6)


def test_response_only_masking_and_eos():
    ex = build_example(TOK, RECS[1])
    prompt_ids = TOK(render_prompt(TOK, RECS[1]["input"]), add_special_tokens=False)["input_ids"]
    assert ex.prompt_len == len(prompt_ids) and ex.input_ids[: ex.prompt_len] == prompt_ids
    assert all(x == IGNORE_INDEX for x in ex.labels[: ex.prompt_len])          # system, user, assistant prefix masked
    assert all(x != IGNORE_INDEX for x in ex.labels[ex.prompt_len:])           # whole JSON + EOS supervised
    assert ex.labels[-1] == TOK.eos_token_id and ex.input_ids[-1] == TOK.eos_token_id
    sup = TOK.decode([x for x in ex.labels if x != IGNORE_INDEX])
    assert sup == target_text(RECS[1]["output"]) + TOK.eos_token
    assert ex.completion_text.startswith('{"intent"') and ex.boundary_consistent
    assert check_example(TOK, ex, 10**6) == []


def test_assistant_prefix_and_think_block_are_masked():
    ex = build_example(TOK, RECS[0])
    masked_text = TOK.decode(ex.input_ids[: ex.prompt_len])
    assert masked_text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "<think>" not in TOK.decode([x for x in ex.labels if x != IGNORE_INDEX])


def test_target_is_exactly_six_fields_valid_json():
    import json
    ex = build_example(TOK, RECS[2])
    obj = json.loads(ex.completion_text[: -len(TOK.eos_token)])
    assert list(obj) == ["intent", "sentiment", "order_id", "product_name", "city", "amount_inr"]


def test_invalid_gold_rejected():
    bad = dict(RECS[0], output={**RECS[0]["output"], "intent": "nonsense"})
    with pytest.raises(Exception):
        build_example(TOK, bad)


def test_no_silent_truncation():
    ex = build_example(TOK, RECS[0])
    errs = check_example(TOK, ex, ex.length - 1)
    assert any("would truncate" in e for e in errs)
    with pytest.raises(TrainingDataError):
        prepare_split(TOK, RECS, ex.length - 1, "train")
    exs, rep = prepare_split(TOK, RECS, 10**6, "train")
    assert rep["n_over_max_seq_len"] == 0 and len(exs) == len(RECS) and [e.id for e in exs] == [r["id"] for r in RECS]


def test_zero_supervision_and_bad_mask_detected():
    ex = build_example(TOK, RECS[0])
    ex.labels = [IGNORE_INDEX] * len(ex.labels)
    errs = check_example(TOK, ex, 10**6)
    assert "zero supervised tokens" in errs and any("EOS" in e for e in errs)


def test_test_split_refused():
    with pytest.raises(TrainingDataError):
        prepare_split(TOK, RECS, 10**6, "test")


def test_duplicate_ids_refused():
    with pytest.raises(TrainingDataError):
        prepare_split(TOK, [RECS[0], RECS[0]], 10**6, "train")


def test_leakage_guard():
    va = synthetic_records(3, "val")
    for r, s in zip(va, ["a unique one", "b unique two", "c unique three"]):
        r["input"] = s
    assert sum(assert_no_overlap(RECS, va, ["completely different"]).values()) == 0
    with pytest.raises(TrainingDataError):
        assert_no_overlap(RECS, va, ["  " + RECS[0]["input"].upper() + " "])   # normalized text match with test input
    with pytest.raises(TrainingDataError):
        assert_no_overlap(RECS, [RECS[1]], [])


def test_collator_dynamic_padding_and_masks():
    exs = [build_example(TOK, r) for r in RECS[:3]]
    b = Collator(TOK.pad_token_id)(exs)
    L = max(e.length for e in exs)
    assert b["input_ids"].shape == (3, L)                                         # dynamic: longest in batch, not max_seq_len
    for i, e in enumerate(exs):
        assert b["attention_mask"][i].sum() == e.length
        assert (b["labels"][i, e.length:] == IGNORE_INDEX).all() and (b["input_ids"][i, e.length:] == TOK.pad_token_id).all()
        assert b["labels"][i, : e.length].tolist() == e.labels
    assert (((b["attention_mask"] == 0) <= (b["labels"] == IGNORE_INDEX)).all())
    assert Collator(TOK.pad_token_id, 64)(exs)["input_ids"].shape[1] % 64 == 0


def test_pad_differs_from_eos_and_mask_not_derived_from_pad():
    assert TOK.pad_token_id != TOK.eos_token_id
    ex = build_example(TOK, RECS[0])
    ex2 = build_example(TOK, RECS[1])
    b = Collator(TOK.eos_token_id)([ex, ex2])   # even if pad == eos, EOS label stays supervised
    i = 0 if ex.length < ex2.length else 1
    e = [ex, ex2][i]
    assert b["labels"][i, e.length - 1] == TOK.eos_token_id and b["attention_mask"][i, e.length - 1] == 1


def test_length_report():
    exs = [build_example(TOK, r) for r in RECS]
    rep = length_report(exs, 10**6)
    assert rep["total"]["max"] == max(e.length for e in exs) and rep["supervised_tokens"] == sum(e.completion_len for e in exs)
