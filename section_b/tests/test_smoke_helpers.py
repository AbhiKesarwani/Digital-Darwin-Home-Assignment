"""CPU-only tests for non-GPU helpers in scripts/gpu_smoke_test.py (no model download)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gpu_smoke_test", ROOT / "scripts" / "gpu_smoke_test.py")
smoke = importlib.util.module_from_spec(spec)
sys.modules["gpu_smoke_test"] = smoke
spec.loader.exec_module(smoke)


class StubTok:
    """Minimal char-level stand-in: each char is a token; '<|im_end|>' is one special token (id 1)."""
    eos_token, eos_token_id, pad_token_id = "<|im_end|>", 1, 0

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is False and add_generation_prompt and enable_thinking is False
        return "".join(f"<{m['role']}>{m['content']}" for m in msgs) + "<assistant><think></think>"

    def _enc(self, s):
        out, i = [], 0
        while i < len(s):
            if s.startswith(self.eos_token, i):
                out.append(1); i += len(self.eos_token)
            else:
                out.append(1000 + ord(s[i])); i += 1
        return out

    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": self._enc(s)}

    def decode(self, ids):
        return "".join(self.eos_token if i == 1 else chr(i - 1000) for i in ids)


def test_lora_count_matches_hand_computation():
    # Hand-computed (qwen3-1.7B-shaped config): per layer 622,592; x28 = 17,432,576
    r = smoke.lora_params_from_config(2048, 28, 16, 8, 128, 6144, 16)
    assert r["per_layer"] == 622_592 and r["total"] == 17_432_576
    assert r["per_layer.k_proj"] == 16 * (2048 + 1024)
    dims = [("q", 2048, 2048), ("k", 2048, 1024)]
    assert smoke.lora_expected_params(dims, 16) == 16 * (4096 + 3072)


def test_build_example_masks_prompt_and_keeps_eos():
    tok = StubTok()
    e = smoke.build_example(tok, "hello", {"intent": "other"}, max_len=512)
    assert all(x == -100 for x in e["labels"][: e["prompt_len"]])
    assert all(x != -100 for x in e["labels"][e["prompt_len"]:])
    assert e["labels"][-1] == tok.eos_token_id
    assert tok.decode([x for x in e["labels"] if x != -100]) == e["completion_text"]
    assert json.loads(e["completion_text"].replace(tok.eos_token, "")) == {"intent": "other"}
    assert not e["truncated"]
    assert smoke.build_example(tok, "hello", {"intent": "other"}, max_len=10)["truncated"] is True


def test_collate_padding_is_masked():
    pytest.importorskip("torch")
    tok = StubTok()
    exs = [smoke.build_example(tok, t, {"a": 1}, 512) for t in ("hi", "a much longer message here")]
    b = smoke.collate(exs, pad_id=0)
    assert b["input_ids"].shape == b["labels"].shape == b["attention_mask"].shape
    pad = b["attention_mask"] == 0
    assert pad.any() and bool((b["labels"][pad] == -100).all())
    res = smoke.verify_masking(tok, exs, b, 0)
    assert res["passed"], res


def test_cli_requires_revision_for_real_runs():
    with pytest.raises(SystemExit):
        smoke.parse_args(["--model-id", "x/y"])
    a = smoke.parse_args(["--model-id", "x/y", "--revision", "abc"])
    assert a.micro_batch == 2 and a.max_len == 512 and a.lora_r == 16 and a.lora_alpha == 32
    assert smoke.parse_args(["--debug-cpu-tiny"]).revision is None


def test_diag_examples_are_schema_shaped():
    keys = {"intent", "sentiment", "order_id", "product_name", "city", "amount_inr"}
    for text, out in smoke.DIAG_EXAMPLES:
        assert set(out) == keys
        assert out["amount_inr"] is None or isinstance(out["amount_inr"], (int, float))


def test_notebook_is_valid_json_and_has_no_secrets():
    nb = ROOT / "notebooks" / "phase01_gpu_verification.ipynb"
    if not nb.exists():
        pytest.skip("notebook not created yet")
    data = json.loads(nb.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    text = nb.read_text(encoding="utf-8")
    assert "hf_" not in text.replace("huggingface", "").replace("hf_hub", "").replace("hf_token", "").replace("hf_xet", "")
