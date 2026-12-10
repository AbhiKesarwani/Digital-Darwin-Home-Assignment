import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from src.generation import InferenceItem, generate, items_from_records  # noqa: E402
from src.model_loader import LoadedModel  # noqa: E402
from src.prompts import render_prompt  # noqa: E402
from tests.tiny_model import make_model, make_tokenizer  # noqa: E402


@pytest.fixture(scope="module")
def loaded():
    tok = make_tokenizer()
    return LoadedModel(make_model(tok), tok, "cpu", "float32", {})


ITEMS = [InferenceItem(f"id{i}", t) for i, t in enumerate(["order late", "refund kab milega?? 450", "x"])]


def test_order_and_ids_preserved(loaded):
    r = generate(loaded, ITEMS, batch_size=2, max_new_tokens=6)
    assert [x.id for x in r] == [i.id for i in ITEMS]
    assert all(x.finish_reason in ("eos", "max_new_tokens") and x.n_new_tokens <= 6 for x in r)


def test_deterministic(loaded):
    a = generate(loaded, ITEMS, batch_size=2, max_new_tokens=8)
    b = generate(loaded, ITEMS, batch_size=2, max_new_tokens=8)
    assert [x.raw_response for x in a] == [x.raw_response for x in b]


def test_only_new_tokens_decoded(loaded):
    r = generate(loaded, ITEMS[:1], batch_size=1, max_new_tokens=5)[0]
    assert "<|im_start|>" not in r.raw_response and "order late" not in r.raw_response
    assert r.n_prompt_tokens == len(loaded.tokenizer(render_prompt(loaded.tokenizer, "order late"), add_special_tokens=False)["input_ids"])


def test_empty_inputs(loaded):
    assert generate(loaded, [], batch_size=4, max_new_tokens=4) == []


def test_callback_sees_every_batch(loaded):
    seen = []
    generate(loaded, ITEMS, batch_size=2, max_new_tokens=3, on_batch=lambda b: seen.extend(x.id for x in b))
    assert seen == [i.id for i in ITEMS]


def test_failed_generation_recorded_not_dropped(loaded):
    class Boom:
        tokenizer = loaded.tokenizer
        class model:  # noqa: N801
            device = "cpu"
            @staticmethod
            def generate(**kw):
                raise RuntimeError("oom")
    r = generate(Boom, ITEMS, batch_size=2, max_new_tokens=3)
    assert [x.id for x in r] == [i.id for i in ITEMS] and all(x.finish_reason == "error" and "oom" in x.error for x in r)


def test_items_never_contain_gold_output():
    recs = [{"id": "a", "input": "hello", "output": {"intent": "SECRET_GOLD"}}]
    items = items_from_records(recs)
    assert not hasattr(items[0], "output") and "SECRET_GOLD" not in json.dumps([vars(i) for i in items])
    assert "SECRET_GOLD" not in render_prompt(make_tokenizer(), items[0].text)
