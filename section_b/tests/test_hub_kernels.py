"""Regression tests for the Phase 01B persistence failure (GPU.F01-F04).

T4 run 20261210T195131Z_qwen3-1.7b_2x8: transformers 5.27 kernelized the trained model with remote `kernels-community`
layers on .train()/.eval(), while the freshly reloaded model kept native layers -> logits differed by 0.316 although the
adapter was saved correctly. PEFT's save_embedding_layers='auto' also fetched the base config from the unpinned `main`
branch, and adapter_config.json recorded revision None. CPU cannot reproduce the numeric gap (no CPU kernels are swapped
in), so these tests pin the *mechanism*: kernel state, the pinned revision and the absence of unpinned Hub requests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import model_loader as ml  # noqa: E402
from src.tiny_model import make_model, make_tokenizer  # noqa: E402

FAILED_EVIDENCE = ROOT / "artifacts" / "phase01" / "failed_20261210T195131Z_2x8" / "smoke_test.json"


@pytest.fixture()
def tiny_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    tok = make_tokenizer()
    d = tmp_path / "tiny"
    make_model(tok).save_pretrained(d)
    tok.save_pretrained(d)
    return d


def test_default_transformers_load_is_kernelized_and_guard_detects_it(tiny_dir, monkeypatch):
    """The failure mode exists in the pinned transformers: default load => use_kernels True (remote kernels on CUDA)."""
    from transformers import AutoModelForCausalLM
    monkeypatch.setenv(ml.HUB_KERNELS_ENV, "YES")
    m = AutoModelForCausalLM.from_pretrained(tiny_dir)
    if not getattr(m, "use_kernels", False):
        pytest.skip("installed transformers does not kernelize by default")
    assert ml.hub_kernel_status(m)["disabled"] is False
    with pytest.raises(RuntimeError, match="Hub kernels active"):
        ml.assert_no_hub_kernels(m, "test")


def test_load_model_uses_native_layers_across_mode_switches(tiny_dir, monkeypatch):
    monkeypatch.setenv(ml.HUB_KERNELS_ENV, "YES")      # even if the environment asks for them
    lm = ml.load_model(str(tiny_dir), None, "float32", "cpu")
    assert lm.info["hub_kernels"]["disabled"] is True
    import os
    assert os.environ[ml.HUB_KERNELS_ENV] == "NO"
    for _ in range(2):                                   # transformers re-kernelizes on mode switches when enabled
        lm.model.train()
        assert ml.hub_kernel_status(lm.model)["disabled"]
        lm.model.eval()
        assert ml.hub_kernel_status(lm.model)["disabled"]


def _lora(tok, revision):
    from tests.training_fixtures import cfg as make_cfg
    from src.training import attach_lora
    return attach_lora(make_model(tok), make_cfg(), revision=revision)


def test_adapter_records_pinned_revision_and_save_makes_no_hub_request(tmp_path, monkeypatch):
    import peft.utils.save_and_load as sl
    from src.training import save_adapter
    calls = []
    monkeypatch.setattr(sl, "check_file_exists_on_hf_hub", lambda *a, **k: calls.append(a) or True)
    tok = make_tokenizer()
    pm, rep = _lora(tok, "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    assert rep["report"]["hub_kernels"]["disabled"] is True
    pm.peft_config["default"].base_model_name_or_path = "Qwen/Qwen3-1.7B"   # as on Colab
    save_adapter(pm, tok, tmp_path / "best_adapter", {"step": 1})
    assert calls == [], "adapter save must not query the Hub (PEFT 'auto' mode reads the unpinned main branch)"
    cfg = json.loads((tmp_path / "best_adapter" / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["revision"] == "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    # sensitivity: PEFT's default would have made the unpinned lookup
    try:
        pm.save_pretrained(tmp_path / "default_mode")
    except Exception:  # noqa: BLE001 - from_pretrained('Qwen/...') offline may fail after the lookup; the lookup is what counts
        pass
    assert calls, "test lost sensitivity: PEFT no longer performs the lookup in 'auto' mode"


def _make_smoke_tokenizer_dir(tmp_path):
    tok = make_tokenizer()
    d = tmp_path / "tok"
    tok.save_pretrained(d)
    return d


def test_smoke_test_tiny_run_records_native_layers_and_passes_persistence(tmp_path, monkeypatch):
    import importlib.util
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv(ml.HUB_KERNELS_ENV, "YES")
    spec = importlib.util.spec_from_file_location("smoke_kernels", ROOT / "scripts/gpu_smoke_test.py")
    sm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm)
    run = tmp_path / "run"
    rc = sm.main(["--debug-cpu-tiny", "--model-id", str(_make_smoke_tokenizer_dir(tmp_path)), "--run-dir", str(run),
                  "--work-dir", str(tmp_path / "work"), "--max-len", "768", "--warmup-steps", "1", "--measure-steps", "1",
                  "--gen-tokens", "4"])
    st = json.loads((run / "smoke_test.json").read_text(encoding="utf-8"))
    pers = st["stages"]["persistence"]
    assert pers["status"] == "pass", pers
    r = pers["result"]
    assert r["hub_kernels"]["original"]["disabled"] and r["hub_kernels"]["reloaded"]["disabled"]
    assert r["logits_max_abs_diff"] <= r["logits_tolerance"]
    assert st["stages"]["model_lora"]["result"]["hub_kernels"]["disabled"]
    assert st["stages"]["train"]["result"]["hub_kernels"]["disabled"]
    assert st["compliance"]["checks"]["native_layers_no_hub_kernels"] is True
    assert rc in (0, 2) and st["compliance"]["checks"]["real_gpu_run_not_debug"] is False  # debug: never evidence


@pytest.mark.skipif(not FAILED_EVIDENCE.exists(), reason="failed T4 evidence not present")
def test_failed_t4_evidence_is_refused_by_production_gate(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_cli_k", ROOT / "scripts/train.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    from tests.training_fixtures import cfg as make_cfg
    cfg = make_cfg()
    cfg["model"]["name"], cfg["model"]["revision"] = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    cfg["gates"] = dict(cfg.get("gates") or {}, gpu_smoke_test_json=str(FAILED_EVIDENCE))
    errs = tr.check_gpu_evidence(cfg)
    assert any("native layers" in e for e in errs) and any("save/reload" in e for e in errs)
