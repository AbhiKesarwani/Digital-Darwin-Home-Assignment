from src.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_messages, prompt_sha256, render_prompt, target_text
from src.schema import INTENTS, OUTPUT_FIELDS, SENTIMENTS
from tests.tiny_model import make_tokenizer


def test_system_prompt_has_schema_and_labels():
    for f in OUTPUT_FIELDS:
        assert f in SYSTEM_PROMPT
    for lab in INTENTS + SENTIMENTS:
        assert lab in SYSTEM_PROMPT


def test_messages_contain_only_system_and_user_text():
    m = build_messages("mera order late hai")
    assert [x["role"] for x in m] == ["system", "user"]
    assert m[1]["content"] == "mera order late hai"


def test_render_disables_thinking_and_adds_generation_prompt():
    p = render_prompt(make_tokenizer(), "hello")
    assert p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "hello" in p


def test_render_thinking_enabled_differs():
    assert render_prompt(make_tokenizer(), "x", enable_thinking=True) != render_prompt(make_tokenizer(), "x")


def test_prompt_hash_stable_and_version():
    assert prompt_sha256() == prompt_sha256() and len(prompt_sha256()) == 64 and PROMPT_VERSION


def test_target_text_fixed_key_order():
    out = {"intent": "other", "sentiment": "neutral", "order_id": None, "product_name": None, "city": None, "amount_inr": 450}
    t = target_text({k: out[k] for k in reversed(list(out))})
    assert t.startswith('{"intent"') and '"amount_inr":450' in t.replace(" ", "")
