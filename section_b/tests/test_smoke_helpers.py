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
    assert a.micro_batch == 2 and a.max_len == 768 and a.grad_accum == 8 and a.lora_r == 16 and a.lora_alpha == 32  # = configs/training.yaml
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


# ===================== Phase 01A corrections: regression tests =====================
def _stub(**over):
    t = StubTok()
    t.chat_template, t.padding_side, t.pad_token = "T", "right", "<pad>"
    t.__class__ = type("S2", (StubTok,), {"__len__": lambda self: 5000})
    for k, v in over.items():
        setattr(t, k, v)
    return t


def test_masking_acceptance_requires_token_boundary_consistency():  # corr #5
    torch = pytest.importorskip("torch")
    tok = StubTok()
    exs = [smoke.build_example(tok, "hi", {"a": 1}, 512)]
    b = smoke.collate(exs, 0)
    assert smoke.verify_masking(tok, exs, b, 0)["passed"]
    exs[0]["boundary_consistent"] = False
    res = smoke.verify_masking(tok, exs, b, 0)
    assert res["token_boundary_consistent"] is False and res["passed"] is False
    assert torch is not None


def _tiny_peft():
    pytest.importorskip("torch")
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model("qwen3", vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True)
    m = AutoModelForCausalLM.from_config(cfg)
    snap = smoke.snapshot_base_params(dict(m.named_parameters()))
    names_before = set(dict(m.named_parameters()))
    pm = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, target_modules=smoke.TARGET_MODULES, task_type="CAUSAL_LM"))
    return pm, snap, names_before


def test_base_frozen_resolves_peft_renamed_parameters():  # corr #4
    pm, snap, before = _tiny_peft()
    wrapped = dict(pm.named_parameters())
    # the original naive lookup would have silently skipped the renamed projections:
    assert sum(n in wrapped for n in snap) < len(snap)
    assert any(n.endswith("q_proj.weight") for n in snap)
    res = smoke.verify_base_frozen(snap, wrapped)
    assert res["ok"] and res["checked"] == res["expected"] == len(snap) and not res["missing"]
    assert any(".base_layer." in w for w in res["resolved_examples"].values())


def test_base_frozen_no_vacuous_success():  # corr #4
    pm, snap, _ = _tiny_peft()
    wrapped = dict(pm.named_parameters())
    assert smoke.verify_base_frozen({}, wrapped)["ok"] is False              # empty snapshot
    bogus = dict(snap)
    bogus["model.layers.0.nonexistent.weight"] = next(iter(snap.values()))
    r = smoke.verify_base_frozen(bogus, wrapped)
    assert r["ok"] is False and r["missing"] == ["model.layers.0.nonexistent.weight"]


def test_base_frozen_detects_modification_and_unfrozen():  # corr #4
    import torch
    pm, snap, _ = _tiny_peft()
    wrapped = dict(pm.named_parameters())
    qname = next(n for n in snap if n.endswith("q_proj.weight"))
    w = smoke.resolve_wrapped_name(qname, wrapped)
    orig = wrapped[w].detach().clone()
    with torch.no_grad():
        wrapped[w].add_(1.0)
    r = smoke.verify_base_frozen(snap, wrapped)
    assert r["ok"] is False and qname in r["changed"]
    with torch.no_grad():
        wrapped[w].copy_(orig)
    assert smoke.verify_base_frozen(snap, wrapped)["ok"]
    wrapped[w].requires_grad_(True)
    r = smoke.verify_base_frozen(snap, wrapped)
    assert r["ok"] is False and w in r["not_frozen"]


def _rec(loss_finite=True, grads=True, skipped=False):
    return {"loss_finite": loss_finite, "grads_finite": grads, "skipped_by_scaler": skipped}


def test_config_verdict_never_passes_on_oom_or_bad_numerics():  # corr #3
    good = [_rec() for _ in range(4)]
    assert smoke.config_verdict(good)["passed"]
    assert not smoke.config_verdict(good, oom=True)["passed"]
    assert not smoke.config_verdict([])["passed"]
    assert not smoke.config_verdict(good + [_rec(loss_finite=False)])["passed"]
    assert not smoke.config_verdict(good + [_rec(grads=False)])["passed"]
    assert not smoke.config_verdict([_rec(skipped=True)] * 3)["passed"]          # no optimizer step ever applied
    assert smoke.config_verdict(good + [_rec(grads=False, skipped=True)])["passed"]  # skipped step may have inf grads


def _stages(nat=True, mx=True, native=True):
    def v(p):
        return {"passed": p}
    k = {"disabled": native}
    return {"tokenizer": {"status": "pass", "result": {}},
            "model_lora": {"status": "pass", "result": {"bf16_params_present": False, "hub_kernels": k}},
            "train": {"status": "pass" if mx else "partial",
                      "result": {"precision": {"bf16": False}, "verdict_natural": v(nat), "verdict_max_len_config": v(mx),
                                 "hub_kernels": k}},
            "persistence": {"status": "pass", "result": {}}}


def test_compliance_separates_feasibility_from_assignment_compliance():  # corr #7
    env = {"python_is_3_11": True, "python_version_tuple": [3, 11, 9]}
    gpu = {"is_t4": True, "cuda_available": True}
    ok = smoke.compute_compliance(_stages(), env, gpu, {"ok": True}, False)
    assert ok["assignment_compliance"] == "full" and ok["technical_gpu_feasibility_natural_length"]
    py = smoke.compute_compliance(_stages(), {"python_is_3_11": False, "python_version_tuple": [3, 12, 12]}, gpu,
                                  {"ok": True}, False)
    assert py["assignment_compliance"] == "incomplete" and "python_is_3_11" in py["failed_checks"]
    assert "3.12.12" in py["python_version_mismatch"] and py["technical_gpu_feasibility_natural_length"]
    oom = smoke.compute_compliance(_stages(mx=False), env, gpu, {"ok": True}, False)
    assert oom["assignment_compliance"] == "incomplete" and "max_len_config_training_ok" in oom["failed_checks"]
    assert oom["technical_gpu_feasibility_natural_length"] is True
    unres = smoke.compute_compliance(_stages(), env, gpu, {"ok": None}, False)
    assert unres["assignment_compliance"] == "incomplete" and "model_revision_verified" in unres["unresolved_checks"]
    assert smoke.compute_compliance(_stages(), env, gpu, None, True)["assignment_compliance"] == "incomplete"
    nat_fail = smoke.compute_compliance(_stages(nat=False), env, gpu, {"ok": True}, False)
    assert nat_fail["technical_gpu_feasibility_natural_length"] is False
    t4 = smoke.compute_compliance(_stages(), env, {"is_t4": False, "cuda_available": True}, {"ok": True}, False)
    assert t4["assignment_compliance"] == "incomplete" and "gpu_is_t4" in t4["failed_checks"]
    kern = smoke.compute_compliance(_stages(native=False), env, gpu, {"ok": True}, False)   # Phase 01B T4 failure mode
    assert kern["assignment_compliance"] == "incomplete" and "native_layers_no_hub_kernels" in kern["failed_checks"]


def test_revision_check():  # corr #10
    sha = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    assert smoke.revision_check(sha, sha, sha)["ok"] is True
    assert smoke.revision_check(sha, sha, None)["ok"] is True                        # hub metadata alone is enough
    assert smoke.revision_check(sha, "f" * 40, None)["ok"] is False
    assert smoke.revision_check(sha, sha, "e" * 40)["ok"] is False
    assert smoke.revision_check(sha[:8], sha, sha)["ok"] is True                      # short sha prefix
    assert smoke.revision_check("main", sha, sha)["requested_is_symbolic_ref"] is True
    assert smoke.revision_check(sha, None, None)["ok"] is None                       # unverifiable, not "ok"


def test_tokenizer_reload_comparison():  # corr #11
    a, b = _stub(), _stub()
    assert smoke.compare_tokenizers(a, b, smoke.DIAG_EXAMPLES[:2], 512)["ok"]
    assert not smoke.compare_tokenizers(a, _stub(chat_template="OTHER"), smoke.DIAG_EXAMPLES[:1], 512)["ok"]
    assert not smoke.compare_tokenizers(a, _stub(pad_token_id=7), smoke.DIAG_EXAMPLES[:1], 512)["ok"]
    assert not smoke.compare_tokenizers(a, _stub(eos_token_id=2), smoke.DIAG_EXAMPLES[:1], 512)["ok"]


def test_run_dir_unique_and_never_overwritten(tmp_path):  # corr #6
    a = smoke.parse_args(["--model-id", "Qwen/Qwen3-1.7B", "--revision", "abc", "--out-dir", str(tmp_path)])
    d = smoke.make_run_dir(a)
    assert d.parent == tmp_path / "runs" and "qwen3-1.7b" in d.name and d.name[:2] == "20"
    a2 = smoke.parse_args(["--model-id", "Qwen/Qwen3-1.7B", "--revision", "abc", "--grad-ckpt", "--out-dir", str(tmp_path)])
    assert smoke.make_run_dir(a2).name.endswith("_gc")
    used = tmp_path / "used"
    used.mkdir()
    (used / "smoke_test.log").write_text("previous failure evidence")
    rc = smoke.main(["--model-id", "x", "--revision", "abc", "--run-dir", str(used)])
    assert rc == 3 and (used / "smoke_test.log").read_text() == "previous failure evidence"


def test_bf16_report_is_split_native_vs_emulated():  # corr #9
    class FakeCuda:
        calls = []

        @staticmethod
        def get_device_capability(i):
            return (7, 5)

        @staticmethod
        def is_bf16_supported(including_emulation=True):
            return including_emulation

    class FakeTorch:
        cuda = FakeCuda
    r = smoke._bf16_report(FakeTorch)
    assert r["bf16_native_hardware_capability_ge_8_0"] is False          # T4 = 7.5
    assert r["bf16_supported_including_emulation"] is True and r["bf16_supported_excluding_emulation"] is False


def _nb_cells():
    nb = json.loads((ROOT / "notebooks" / "phase01_gpu_verification.ipynb").read_text(encoding="utf-8"))
    return [("".join(c["source"]), c["cell_type"]) for c in nb["cells"]]


def test_notebook_corrections():  # corr #1,#2,#6,#8
    cells = [t for t, k in _nb_cells() if k == "code"]
    allsrc = "\n".join(cells)
    assert "!pip" not in allsrc and "\n!" not in allsrc
    inst = next(t for t in cells if "'install'" in t)
    assert "sys.executable, '-m', 'pip'" in inst and "returncode != 0" in inst and "raise" in inst
    cfg = next(t for t in cells if "DRIVE_SRC" in t and "REPO_URL" in t and "clone" in t)
    assert "REPO_URL and DRIVE_SRC" in cfg and "SystemExit" in cfg
    run = next(t for t in cells if "Popen" in t)
    assert "proc.wait()" in run and "exit_code.json" in run and "RUN_ID" in run and "--run-dir" in run
    show = next(t for t in cells if "smoke_test.json" in t and "run_id" in t)
    assert "RUN_DIR" in show and "run_id') == RUN_ID" in show.replace('"', "'")
    export = next(t for t in cells if "make_archive" in t)
    assert "RC" not in export.replace("RUN_DIR", "")                         # export is unconditional
    assert any("assert RC == 0" in t for t in cells)
    md = " ".join(t for t, k in _nb_cells() if k == "markdown")
    assert "MUST be set to `''` (empty)" in md
