"""Production safeguards of scripts/train.py. All evidence files here are FAKE fixtures built in tmp dirs."""
import json
from pathlib import Path

import pytest

pytest.importorskip("torch")

import scripts.evaluate as ev  # noqa: E402
import scripts.train as tr  # noqa: E402
from src.dataset_io import load_yaml  # noqa: E402
from src.generation import GenerationResult  # noqa: E402
from src.schema import load_jsonl_strict  # noqa: E402

ROOT = Path(tr.ROOT)
DATA = ROOT / "data"
CFG = str(ROOT / "configs/training.yaml")


def real_cfg():
    return load_yaml(ROOT / "configs/training.yaml")


def test_production_refuses_without_evidence(capsys):
    assert tr.main(["--config", CFG]) == 5
    err = capsys.readouterr().err
    assert "gpu_smoke_test_json is not set" in err and "baseline validation" in err


def test_diagnostic_flags_need_diagnostic():
    assert tr.main(["--config", CFG, "--tiny-model"]) == 2
    assert tr.main(["--config", CFG, "--max-steps", "3"]) == 2


def test_diagnostic_cannot_write_to_production_dir(tmp_path):
    assert tr.main(["--config", CFG, "--diagnostic", "--tiny-model", "--output-dir", str(ROOT / "artifacts/training")]) == 2


def test_check_config_reports_gates(capsys):
    assert tr.main(["--config", CFG, "--check-config"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["production_gates"]["passed"] is False and out["total_optimizer_steps"] == 300
    assert sum(out["leakage_check"].values()) == 0


def test_tampered_dataset_refused(tmp_path):
    import shutil
    root = tmp_path / "d"
    shutil.copytree(DATA, root)
    (root / "train.jsonl").write_text("x\n", encoding="utf-8")
    assert tr.main(["--config", CFG, "--check-config", "--data-root", str(root)]) == 3


def test_diagnostic_tiny_run_end_to_end(tmp_path):
    rc = tr.main(["--config", CFG, "--diagnostic", "--tiny-model", "--max-steps", "2", "--limit-train", "8",
                  "--limit-val", "2", "--output-dir", str(tmp_path)])
    assert rc == 0
    run = tmp_path / real_cfg()["run_name"]
    meta = json.loads((run / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["mode"].startswith("DIAGNOSTIC") and meta["gates"]["bypassed"] and meta["fingerprint"]["mode"] == "diagnostic"
    assert json.loads((run / "training_summary.json").read_text(encoding="utf-8"))["mode"].startswith("DIAGNOSTIC")
    assert (run / "loss_curve.png").exists() and (run / "best_adapter/adapter_model.safetensors").exists()


# ---------------------------------------------------------------- GPU evidence gate
def _smoke(tmp_path, cfg_over=None, **kw):
    """Fake smoke_test.json matching the selected training config (default 2 x 768, accum 8, no grad ckpt, LoRA 16/32/0.05)."""
    c = real_cfg()
    for k, v in (cfg_over or {}).items():
        c["training"][k] = v
    t, lo = c["training"], c["lora"]
    st = {"args": {"model_id": "Qwen/Qwen3-1.7B", "revision": c["model"]["revision"], "debug_cpu_tiny": False,
                   "max_len": t["max_seq_len"], "micro_batch": t["micro_batch_size"], "grad_accum": t["gradient_accumulation_steps"],
                   "grad_ckpt": t["gradient_checkpointing"], "lora_r": lo["r"], "lora_alpha": lo["alpha"], "lora_dropout": lo["dropout"]},
          "compliance": {"technical_gpu_feasibility_natural_length": True,
                         "checks": {"fp16_only_no_bf16": True, "max_len_config_training_ok": True,
                                                               "native_layers_no_hub_kernels": True, "adapter_save_reload_and_tokenizer_ok": True}}}
    st["args"].update(kw.get("args", {}))
    st["compliance"].update(kw.get("compliance", {}))
    d = tmp_path / f"smoke_{abs(hash(json.dumps(st, sort_keys=True)))}"   # distinct file per evidence variant
    d.mkdir(exist_ok=True)
    p = d / "smoke_test.json"
    p.write_text(json.dumps(st), encoding="utf-8")
    c["gates"]["gpu_smoke_test_json"] = str(p)
    return c


def test_gpu_evidence_gate(tmp_path):
    assert tr.check_gpu_evidence(_smoke(tmp_path)) == []
    assert tr.check_gpu_evidence(_smoke(tmp_path, args={"debug_cpu_tiny": True}))
    assert tr.check_gpu_evidence(_smoke(tmp_path, args={"revision": "deadbeef"}))
    assert tr.check_gpu_evidence(_smoke(tmp_path, compliance={"technical_gpu_feasibility_natural_length": False}))
    assert any("max_len" in e for e in tr.check_gpu_evidence(_smoke(tmp_path, args={"max_len": 512})))
    assert any("grad_accum" in e for e in tr.check_gpu_evidence(_smoke(tmp_path, args={"grad_accum": None})))
    assert any("LoRA" in e for e in tr.check_gpu_evidence(_smoke(tmp_path, args={"lora_r": 8})))
    assert tr.check_gpu_evidence(_smoke(tmp_path, compliance={"checks": {"fp16_only_no_bf16": True,
                                                                         "max_len_config_training_ok": False}}))
    assert tr.check_gpu_evidence(_smoke(tmp_path, compliance={"checks": {"fp16_only_no_bf16": False,
                                                                         "max_len_config_training_ok": True}}))


def test_gpu_evidence_must_match_selected_memory_fallback(tmp_path):
    """Evidence for one shape never approves another: micro-batch 2 evidence cannot approve 1x16 and vice versa; same for grad ckpt."""
    two = _smoke(tmp_path)                                     # evidence for 2 x 8
    one_cfg = {"micro_batch_size": 1, "gradient_accumulation_steps": 16}
    c = real_cfg(); c["training"].update(one_cfg); c["gates"]["gpu_smoke_test_json"] = two["gates"]["gpu_smoke_test_json"]
    errs = tr.check_gpu_evidence(c)
    assert any("micro-batch" in e for e in errs) and any("grad_accum" in e for e in errs)
    assert tr.check_gpu_evidence(_smoke(tmp_path, cfg_over=one_cfg)) == []             # 1 x 16 evidence approves 1 x 16
    assert tr.check_gpu_evidence({**_smoke(tmp_path, cfg_over=one_cfg), "training": {**real_cfg()["training"]}})  # ... but not 2 x 8
    ck = {"gradient_checkpointing": True}
    assert tr.check_gpu_evidence(_smoke(tmp_path, cfg_over=ck)) == []                  # grad-ckpt evidence approves grad-ckpt
    c2 = real_cfg(); c2["training"].update(ck); c2["gates"]["gpu_smoke_test_json"] = two["gates"]["gpu_smoke_test_json"]
    assert any("gradient checkpointing" in e for e in tr.check_gpu_evidence(c2))       # plain evidence cannot approve grad-ckpt
    c3 = _smoke(tmp_path, cfg_over=ck); c3["training"] = real_cfg()["training"]
    assert any("gradient checkpointing" in e for e in tr.check_gpu_evidence(c3))       # grad-ckpt evidence cannot approve plain


def test_memory_fallback_configs_validate_with_same_effective_batch():
    from src.training import validate_config, total_steps
    base = real_cfg()
    for upd in ({"micro_batch_size": 1, "gradient_accumulation_steps": 16}, {"gradient_checkpointing": True},
                {"micro_batch_size": 1, "gradient_accumulation_steps": 16, "gradient_checkpointing": True}):
        c = real_cfg(); c["training"].update(upd)
        assert validate_config(c) == []
        t = c["training"]
        assert t["micro_batch_size"] * t["gradient_accumulation_steps"] == 16 == base["training"]["micro_batch_size"] * base["training"]["gradient_accumulation_steps"]
        assert total_steps(c, 1600) == 300


def test_smoke_defaults_and_notebook_match_training_config():
    import importlib.util
    spec = importlib.util.spec_from_file_location("smoke_cli", ROOT / "scripts/gpu_smoke_test.py")
    sm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)
    a = sm.parse_args(["--revision", "x"])
    t = real_cfg()["training"]
    assert (a.max_len, a.micro_batch, a.grad_accum, a.grad_ckpt) == (t["max_seq_len"], t["micro_batch_size"], t["gradient_accumulation_steps"], False)
    nb = json.loads((ROOT / "notebooks/phase01_gpu_verification.ipynb").read_text(encoding="utf-8"))
    src = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "MICRO_BATCH, GRAD_ACCUM, MAX_LEN, GRAD_CKPT = 2, 8, 768, False" in src and "'--max-len', str(MAX_LEN)" in src
    assert "--grad-accum" in src and "'--grad-ckpt'" in src


def test_verify_checkpoints_cli(tmp_path, capsys):
    rc = tr.main(["--verify-checkpoints", str(tmp_path)])
    assert rc == 9 and json.loads(capsys.readouterr().out)["resumable"] is False


# ---------------------------------------------------------------- baseline evidence gate
def _fake_baseline(tmp_path, split, limit=None, revision=None, adapter=None):
    """Runs the REAL evaluate_split with a fake generator ('{}' answers) -> structurally genuine artifacts, fake content."""
    c = load_yaml(ROOT / "configs/baseline.yaml")
    if revision:
        c["model"]["revision"] = revision
    c["model"]["adapter_dir"] = adapter
    recs = load_jsonl_strict(DATA / f"{split}.jsonl")[:limit]

    def fn(items, sink):
        res = [GenerationResult(i.id, "{}", 1, 1, "eos") for i in items]
        sink(res)
        return res
    ev.evaluate_split(split, recs, [None] * len(recs), fn, tmp_path / split, partial=limit is not None,
                      fingerprint=ev.build_fingerprint(c, split, DATA))


def _cfg_with_baseline(tmp_path):
    c = real_cfg()
    c["gates"]["baseline_dir"] = str(tmp_path)
    return c


def test_baseline_gate_passes_with_complete_matching_runs(tmp_path):
    for s in ("validation", "test"):
        _fake_baseline(tmp_path, s)
    assert tr.check_baseline_evidence(_cfg_with_baseline(tmp_path), DATA) == []


def test_baseline_gate_rejects_partial_wrong_model_adapter_or_missing(tmp_path):
    _fake_baseline(tmp_path, "validation", limit=5)
    errs = tr.check_baseline_evidence(_cfg_with_baseline(tmp_path), DATA)
    assert any("complete" in e for e in errs) and any("baseline test" in e for e in errs)
    for kw, word in (({"revision": "0" * 40}, "same model"), ({"adapter": "some/adapter"}, "no adapter")):
        d = tmp_path / word.replace(" ", "_")
        for s in ("validation", "test"):
            _fake_baseline(d, s, **kw)
        errs = tr.check_baseline_evidence(_cfg_with_baseline(d), DATA)
        assert any(word in e for e in errs), (word, errs)


def test_baseline_gate_rejects_prompt_change(tmp_path, monkeypatch):
    for s in ("validation", "test"):
        _fake_baseline(tmp_path, s)
    monkeypatch.setattr(tr, "prompt_sha256", lambda: "changed")
    assert any("same prompt" in e for e in tr.check_baseline_evidence(_cfg_with_baseline(tmp_path), DATA))


def test_runtime_gate_on_cpu():
    errs = tr.check_runtime(real_cfg())
    import torch
    assert ("CUDA not available (production training needs a GPU)" in errs) == (not torch.cuda.is_available())
    c = real_cfg()
    c["gates"]["min_python"] = "9.0"
    assert any("Python" in e for e in tr.check_runtime(c))


def test_gpu_evidence_flag_overrides_config(tmp_path, capsys):
    c = _smoke(tmp_path)
    assert tr.main(["--config", CFG, "--check-config", "--gpu-evidence", c["gates"]["gpu_smoke_test_json"]]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["production_gates"]["gpu_evidence"] == [] and out["production_gates"]["passed"] is False  # baseline still missing
