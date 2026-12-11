import json
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from scripts.gpu_smoke_test import lora_params_from_config, verify_base_frozen  # noqa: E402
from src.collator import Collator  # noqa: E402
from src.tiny_model import make_model, make_tokenizer  # noqa: E402
from src.training import (TrainingAbort, accumulate_window, attach_lora, config_fingerprint, epoch_windows,  # noqa: E402
                          evaluate_loss, list_checkpoints, steps_per_epoch, supervised_loss_sum, total_steps, train,
                          validate_config)
from src.training_data import IGNORE_INDEX, prepare_split  # noqa: E402
from tests.training_fixtures import cfg as make_cfg  # noqa: E402
from tests.training_fixtures import synthetic_records  # noqa: E402

TOK = make_tokenizer()
TRAIN, _ = prepare_split(TOK, synthetic_records(8, "tr"), 10**6, "train")
VAL, _ = prepare_split(TOK, synthetic_records(3, "va"), 10**6, "validation")


def build(c, seed=0):
    torch.manual_seed(seed)
    base = make_model(TOK, seed=seed)
    return attach_lora(base, c)


def fp(c):
    return config_fingerprint(c, {"train": "x"})


def factory(seed=0):
    return lambda: make_model(TOK, seed=seed)


def run(c, out, resume=False, log=lambda m: None, seed=0):
    model, info = build(c, seed)
    s = train(c, model, TOK, TRAIN, VAL, out, fingerprint=fp(c), device="cpu", resume=resume, base_factory=factory(seed), log=log)
    return model, info, s


def trainable(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def test_config_validation():
    assert validate_config(make_cfg()) == []
    assert any("test is never used" in e for e in validate_config(make_cfg(data__train_split="test")))
    assert validate_config(make_cfg(training__fp16=True)) != []            # fp16 needs float16 weights
    assert validate_config(make_cfg(model__dtype="bfloat16")) != []
    assert validate_config(make_cfg(lora__target_modules=["q_proj", "nonexistent"])) != []
    c = make_cfg()
    del c["training"]["seed"]
    assert "missing training.seed" in validate_config(c)


def test_real_config_is_valid():
    from src.dataset_io import load_yaml
    from scripts.train import ROOT
    c = load_yaml(ROOT / "configs/training.yaml")
    assert validate_config(c) == []
    t = c["training"]
    assert (c["lora"]["r"], c["lora"]["alpha"], t["learning_rate"], t["epochs"], t["micro_batch_size"] * t["gradient_accumulation_steps"],
            t["seed"], t["fp16"], c["model"]["revision"]) == (16, 32, 2e-4, 3, 16, 42, True, "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    assert total_steps(c, 1600) == 300 and steps_per_epoch(1600, 2, 8) == 100


def test_lora_counts_init_and_frozen_base():
    c = make_cfg()
    model, info = build(c)
    rep = info["report"]
    mc = model.base_model.model.config
    expected = lora_params_from_config(mc.hidden_size, mc.num_hidden_layers, mc.num_attention_heads, mc.num_key_value_heads,
                                       mc.head_dim, mc.intermediate_size, c["lora"]["r"])["total"]
    assert rep["trainable_params"] == rep["trainable_params_expected"] == expected
    assert rep["lora_B_zero_at_init"] and rep["trainable_all_lora"] and rep["trainable_dtypes"] == ["torch.float32"]
    assert rep["n_adapted_linears"] == 7 * mc.num_hidden_layers and rep["problems"] == []
    assert all(not p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)


def test_missing_target_module_refused():
    with pytest.raises(TrainingAbort):
        build(make_cfg(lora__target_modules=["q_proj", "w_fake"]))  # attach_lora checks the real module names


def test_loss_only_on_supervised_tokens():
    logits = torch.randn(1, 5, 7)
    labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 3, 4, IGNORE_INDEX]])
    s, n = supervised_loss_sum(logits, labels)
    ref = torch.nn.functional.cross_entropy(logits[0, 1:3], torch.tensor([3, 4]), reduction="sum")
    assert n == 2 and torch.allclose(s, ref)
    s0, n0 = supervised_loss_sum(logits, torch.full((1, 5), IGNORE_INDEX))
    assert n0 == 0 and float(s0) == 0.0


def test_gradient_accumulation_equals_big_batch():
    c = make_cfg(lora__dropout=0.0)
    col = Collator(TOK.pad_token_id)
    grads = []
    for parts in ([[TRAIN[0]], [TRAIN[1]], [TRAIN[2]]], [[TRAIN[0], TRAIN[1], TRAIN[2]]]):
        model, _ = build(c)
        # make lora_B non-zero so lora_A also receives gradient
        with torch.no_grad():
            g = torch.Generator().manual_seed(1)
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.1)
        ls, n_sup, _, bad = accumulate_window(model, parts, col, "cpu", False)
        assert not bad and n_sup == sum(e.n_supervised for e in TRAIN[:3])
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad})
    for n in grads[0]:
        assert torch.allclose(grads[0][n], grads[1][n], atol=1e-6, rtol=1e-4), n


def test_epoch_windows_deterministic_and_complete():
    w = epoch_windows(8, 2, 2, seed=7, epoch=0)
    flat = [i for win in w for mb in win for i in mb]
    assert sorted(flat) == list(range(8)) and w == epoch_windows(8, 2, 2, 7, 0) and w != epoch_windows(8, 2, 2, 7, 1)
    assert len(epoch_windows(7, 2, 3, 7, 0)) == steps_per_epoch(7, 2, 3) == 2


def test_training_updates_adapter_only_finite_and_selects_best(tmp_path):
    c = make_cfg()
    model, info, s = run(c, tmp_path)
    assert s["finished"] and s["global_step"] == total_steps(c, len(TRAIN)) == 4
    assert verify_base_frozen(info["base_snapshot"], dict(model.named_parameters()))["ok"]      # base unchanged
    assert any(float(p.detach().abs().max()) > 0 for n, p in model.named_parameters() if "lora_B" in n)  # adapter moved
    hist = json.loads((tmp_path / "loss_history.json").read_text())
    assert all(math.isfinite(h["loss"]) and h["grads_finite"] and not h["skipped"] for h in hist["train"])
    vals = hist["validation"]
    best = min(vals, key=lambda v: v["val_loss"])
    assert s["best_step"] == best["step"] and s["best_val_loss"] == best["val_loss"]
    meta = json.loads((tmp_path / "best_adapter/adapter_metadata.json").read_text())
    assert meta["step"] == s["best_step"] and meta["selection"] == "lowest validation loss"
    assert vals[-1]["val_loss"] < vals[0]["val_loss"]                       # tiny model learns the synthetic targets
    lrs = [h["lr"] for h in hist["train"]]
    assert lrs[0] == 0.0 and max(lrs) == pytest.approx(c["training"]["learning_rate"]) and lrs[-1] < max(lrs)  # warmup + cosine


def test_adapter_and_tokenizer_reload(tmp_path):
    _, _, s = run(make_cfg(), tmp_path)
    r = s["adapter_reload_check"]
    assert r["ok"] and r["max_abs_logit_diff"] <= 1e-4 and r["argmax_identical"] and r["tokenizer_identical"]
    files = {p.name for p in (tmp_path / "best_adapter").iterdir()}
    assert {"adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json", "adapter_metadata.json"} <= files


def test_loss_curve_png_and_artifacts(tmp_path):
    run(make_cfg(), tmp_path)
    assert (tmp_path / "loss_curve.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    summ = json.loads((tmp_path / "training_summary.json").read_text())
    for k in ("train_seconds_total", "tokens_per_second", "examples_per_second", "total_steps", "effective_batch_size"):
        assert summ[k] is not None
    assert len((tmp_path / "train_log.jsonl").read_text().splitlines()) == summ["global_step"]


def test_resume_after_crash_matches_uninterrupted(tmp_path):
    c = make_cfg()
    full, _, s_full = run(c, tmp_path / "full")

    class Crash(Exception):
        pass

    def crash_at_3(msg):
        if msg.startswith("step 3/"):
            raise Crash
    with pytest.raises(Crash):
        run(c, tmp_path / "res", log=crash_at_3)
    assert [p.name for p in list_checkpoints(tmp_path / "res")][-1] == "step-000002"
    with pytest.raises(TrainingAbort):                       # existing checkpoints and no resume -> refuse
        run(c, tmp_path / "res")
    resumed, _, s_res = run(c, tmp_path / "res", resume=True)
    a, b = trainable(full), trainable(resumed)
    assert all(torch.allclose(a[n], b[n], atol=1e-6) for n in a)
    assert s_res["global_step"] == s_full["global_step"] and s_res["best_step"] == s_full["best_step"]
    assert s_res["best_val_loss"] == pytest.approx(s_full["best_val_loss"], abs=1e-6)
    steps = [json.loads(x)["step"] for x in (tmp_path / "res/train_log.jsonl").read_text().splitlines()]
    assert steps == list(range(1, s_full["global_step"] + 1))  # no duplicated steps after resume
    assert len(list_checkpoints(tmp_path / "res")) <= c["checkpointing"]["save_total_limit"]


@pytest.mark.parametrize("change", [{"training__learning_rate": 5e-3}, {"lora__r": 8}, {"training__max_seq_len": 2048}])
def test_resume_refuses_changed_config(tmp_path, change):
    c = make_cfg()

    def crash(msg):
        if msg.startswith("step 2/"):
            raise RuntimeError("crash")
    with pytest.raises(RuntimeError):
        run(c, tmp_path, log=crash)
    with pytest.raises(TrainingAbort, match="fingerprint"):
        run(make_cfg(**change), tmp_path, resume=True)


def test_resume_refuses_changed_data_hash(tmp_path):
    c = make_cfg()

    def crash(msg):
        if msg.startswith("step 2/"):
            raise RuntimeError("crash")
    with pytest.raises(RuntimeError):
        run(c, tmp_path, log=crash)
    model, _ = build(c)
    with pytest.raises(TrainingAbort, match="fingerprint"):
        train(c, model, TOK, TRAIN, VAL, tmp_path, fingerprint=config_fingerprint(c, {"train": "other"}), device="cpu", resume=True)


def test_early_stopping(tmp_path):
    c = make_cfg(evaluation__early_stopping_patience=1, evaluation__early_stopping_min_delta=1e9)
    _, _, s = run(c, tmp_path)
    assert s["early_stopped"] and s["global_step"] == 2 and s["best_step"] == 1


def test_early_stopping_disabled_by_default(tmp_path):
    _, _, s = run(make_cfg(), tmp_path)
    assert not s["early_stopped"] and s["global_step"] == 4


def test_nonfinite_loss_aborts(tmp_path, monkeypatch):
    import src.training as T
    real = T.supervised_loss_sum

    def nan_loss(logits, labels):
        s, n = real(logits, labels)
        return s * float("nan"), n
    monkeypatch.setattr(T, "supervised_loss_sum", nan_loss)
    c = make_cfg(safety={"max_consecutive_skipped_steps": 100, "max_nonfinite_losses": 1}, training__epochs=3)
    with pytest.raises(TrainingAbort, match="non-finite"):
        run(c, tmp_path)
    hist = [json.loads(x) for x in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert all(h["skipped"] and h["loss"] is None for h in hist)          # never applied a NaN update


def test_validation_loss_is_token_weighted():
    model, _ = build(make_cfg())
    col = Collator(TOK.pad_token_id)
    r_all = evaluate_loss(model, VAL, col, 2, "cpu", False)
    parts = [evaluate_loss(model, [e], col, 1, "cpu", False) for e in VAL]
    weighted = sum(p["loss"] * p["supervised_tokens"] for p in parts) / sum(p["supervised_tokens"] for p in parts)
    assert r_all["loss"] == pytest.approx(weighted, rel=1e-5) and r_all["supervised_tokens"] == sum(e.n_supervised for e in VAL)


def test_fp16_requires_cuda(tmp_path):
    c = make_cfg(training__fp16=True, model__dtype="float16")
    model, _ = build(make_cfg())
    with pytest.raises(TrainingAbort, match="CUDA"):
        train(c, model, TOK, TRAIN, VAL, tmp_path, fingerprint=fp(c), device="cpu")


# ============================================================ Phase 05 closure: best adapter + checkpoint integrity
import shutil  # noqa: E402

import src.training as T  # noqa: E402


def _crash_on(substr):
    def f(msg):
        if msg.startswith(substr):
            raise RuntimeError("simulated disconnect")
    return f


def _best_meta(out):
    return json.loads((out / "best_adapter/adapter_metadata.json").read_text())


def test_best_adapter_survives_checkpoint_rotation(tmp_path):
    """save_total_limit=1 prunes all but the newest checkpoint; the best adapter (earlier step) must stay intact."""
    c = make_cfg(checkpointing={"save_steps": 1, "save_total_limit": 1})
    c["evaluation"]["eval_steps"] = 1
    _, _, s = run(c, tmp_path)
    assert [p.name for p in list_checkpoints(tmp_path)] == [f"step-{s['global_step']:06d}"]   # rotated: only the last
    assert T.verify_dir(tmp_path / "best_adapter") == []
    assert _best_meta(tmp_path)["step"] == s["best_step"]


def test_best_adapter_not_overwritten_by_worse_eval(tmp_path, monkeypatch):
    real = T.evaluate_loss
    calls = {"n": 0}

    def fake(*a, **k):
        r = real(*a, **k)
        calls["n"] += 1
        r["loss"] = 1.0 + (0.0 if calls["n"] == 1 else 1.0)       # first eval best (1.0), every later eval worse
        return r
    monkeypatch.setattr(T, "evaluate_loss", fake)
    c = make_cfg(checkpointing={"save_steps": 1, "save_total_limit": 1})
    _, _, s = run(c, tmp_path)
    assert s["best_step"] == 1 and _best_meta(tmp_path)["step"] == 1 and _best_meta(tmp_path)["val_loss"] == 1.0
    assert [p.name for p in list_checkpoints(tmp_path)] == ["step-000004"]   # step-1 checkpoint is gone; best adapter is not
    assert T.verify_dir(tmp_path / "best_adapter") == []


def test_best_adapter_survives_interrupt_and_resume(tmp_path):
    c = make_cfg()
    _, _, full = run(c, tmp_path / "full")
    with pytest.raises(RuntimeError):
        run(c, tmp_path / "res", log=_crash_on("step 3/"))
    before = _best_meta(tmp_path / "res")
    _, _, s = run(c, tmp_path / "res", resume=True)
    assert T.verify_dir(tmp_path / "res/best_adapter") == []
    assert _best_meta(tmp_path / "res")["step"] == s["best_step"] == full["best_step"] and before["step"] <= s["best_step"]
    assert s["adapter_reload_check"]["ok"]


def test_crash_between_best_save_and_checkpoint_adopts_newer_best(tmp_path, monkeypatch):
    """New best adapter written at step 3, process dies before the step-3 checkpoint -> resume from step 2 keeps/adopts it."""
    c = make_cfg()
    _, _, full = run(c, tmp_path / "full")
    real = T.save_checkpoint

    def dying(out_dir, model, opt, sched, scaler, state, *a, **k):
        if state.global_step == 3:
            raise RuntimeError("killed before checkpoint 3")
        return real(out_dir, model, opt, sched, scaler, state, *a, **k)
    monkeypatch.setattr(T, "save_checkpoint", dying)
    with pytest.raises(RuntimeError):
        run(c, tmp_path / "res")
    monkeypatch.setattr(T, "save_checkpoint", real)
    assert _best_meta(tmp_path / "res")["step"] == 3 and list_checkpoints(tmp_path / "res")[-1].name == "step-000002"
    msgs = []
    _, _, s = run(c, tmp_path / "res", resume=True, log=msgs.append)
    assert any("newer than the checkpoint" in m for m in msgs)
    assert s["best_step"] == full["best_step"] and s["best_val_loss"] == pytest.approx(full["best_val_loss"], abs=1e-6)
    assert T.verify_dir(tmp_path / "res/best_adapter") == []


def test_interrupted_adapter_swap_is_recovered(tmp_path):
    run(make_cfg(), tmp_path)
    best = tmp_path / "best_adapter"
    shutil.copytree(best, tmp_path / "best_adapter.old")           # crash after rename(best -> .old) but before tmp -> best
    shutil.rmtree(best)
    (tmp_path / "best_adapter.tmp").mkdir()
    (tmp_path / "best_adapter.tmp" / "partial.bin").write_bytes(b"xx")
    assert T.recover_adapter_dir(best)
    assert T.verify_dir(best) == [] and not (tmp_path / "best_adapter.tmp").exists() and not (tmp_path / "best_adapter.old").exists()


def test_corrupt_best_adapter_blocks_resume(tmp_path):
    c = make_cfg()
    with pytest.raises(RuntimeError):
        run(c, tmp_path, log=_crash_on("step 3/"))
    w = tmp_path / "best_adapter/adapter_model.safetensors"
    w.write_bytes(w.read_bytes()[:-8] + b"CORRUPT!")
    with pytest.raises(TrainingAbort, match="corrupt"):
        run(c, tmp_path, resume=True)
    shutil.rmtree(tmp_path / "best_adapter")
    with pytest.raises(TrainingAbort, match="missing"):
        run(c, tmp_path, resume=True)


def test_checkpoint_integrity_detection(tmp_path):
    c = make_cfg()
    run(c, tmp_path)
    ok, bad = T.valid_checkpoints(tmp_path)
    assert len(ok) == 2 and not bad
    ck = ok[-1]
    assert T.verify_dir(ck) == []
    # 1) bit-flip inside the weights/optimizer blob (same size) -> sha mismatch
    f = ck / "training_state.pt"
    raw = bytearray(f.read_bytes()); raw[len(raw) // 2] ^= 0xFF; f.write_bytes(bytes(raw))
    assert any("sha256 mismatch" in e for e in T.verify_dir(ck))
    # 2) truncated file (partial Drive upload) -> size mismatch
    f.write_bytes(bytes(raw)[:100])
    assert any("size" in e for e in T.verify_dir(ck))
    # 3) missing file, 4) missing COMPLETE marker, 5) tampered manifest, 6) extra file
    ck2 = ok[0]
    (ck2 / "trainer_state.json").unlink()
    assert any("missing" in e for e in T.verify_dir(ck2))
    shutil.rmtree(ck2)
    shutil.copytree(ck, ck2)
    (ck2 / "COMPLETE").unlink()
    assert any("incomplete" in e for e in T.verify_dir(ck2))
    (ck2 / "COMPLETE").write_text("ok")
    assert any("does not match" in e for e in T.verify_dir(ck2))
    run(c, tmp_path / "fresh")
    good = T.valid_checkpoints(tmp_path / "fresh")[0][-1]
    (good / "stray.bin").write_bytes(b"1")
    assert any("not in manifest" in e for e in T.verify_dir(good))


def test_resume_skips_corrupt_latest_checkpoint_and_quarantines(tmp_path):
    c = make_cfg(training__epochs=2)
    full, _, s_full = run(c, tmp_path / "full")
    with pytest.raises(RuntimeError):
        run(c, tmp_path / "res", log=_crash_on("step 4/"))
    cks = list_checkpoints(tmp_path / "res")
    assert [p.name for p in cks] == ["step-000002", "step-000003"] or len(cks) == 2
    latest = cks[-1]
    f = latest / "training_state.pt"
    raw = bytearray(f.read_bytes()); raw[-5] ^= 0xFF; f.write_bytes(bytes(raw))        # corrupt the newest copy
    msgs = []
    resumed, _, s = run(c, tmp_path / "res", resume=True, log=msgs.append)
    assert any("REJECTED checkpoint" in m for m in msgs) and any(f"resumed from {cks[0].name}" in m for m in msgs)
    assert (tmp_path / "res/checkpoints/rejected").exists()
    a, b = trainable(full), trainable(resumed)
    assert all(torch.allclose(a[n], b[n], atol=1e-6) for n in a) and s["global_step"] == s_full["global_step"]


def test_resume_refuses_when_every_checkpoint_corrupt(tmp_path):
    c = make_cfg()
    with pytest.raises(RuntimeError):
        run(c, tmp_path, log=_crash_on("step 3/"))
    for p in list_checkpoints(tmp_path):
        (p / "training_state.pt").write_bytes(b"garbage")
    with pytest.raises(TrainingAbort, match="every checkpoint is corrupt"):
        run(c, tmp_path, resume=True)
    with pytest.raises(TrainingAbort, match="unusable checkpoints"):
        run(c, tmp_path)                                                          # and a fresh start refuses too


def test_incomplete_tmp_checkpoint_is_ignored(tmp_path):
    c = make_cfg()
    with pytest.raises(RuntimeError):
        run(c, tmp_path, log=_crash_on("step 3/"))
    junk = tmp_path / "checkpoints" / ".tmp-step-000003"
    junk.mkdir()
    (junk / "training_state.pt").write_bytes(b"half written")
    half = tmp_path / "checkpoints" / "step-000003"                               # renamed but never finalized (no COMPLETE)
    half.mkdir()
    (half / "training_state.pt").write_bytes(b"half written")
    ok, bad = T.valid_checkpoints(tmp_path)
    assert "step-000003" in bad and ok[-1].name == "step-000002"
    _, _, s = run(c, tmp_path, resume=True)
    assert s["finished"] and not junk.exists() and T.verify_dir(tmp_path / "checkpoints" / "step-000003") == []


def test_resume_before_first_checkpoint_restarts_cleanly(tmp_path):
    c = make_cfg(checkpointing={"save_steps": 99, "save_total_limit": 2}, evaluation__eval_each_epoch=False,
                 evaluation__eval_steps=1)
    with pytest.raises(RuntimeError):
        run(c, tmp_path, log=_crash_on("step 2/"))
    assert not list_checkpoints(tmp_path) and (tmp_path / "best_adapter").exists()
    _, _, s = run(c, tmp_path, resume=True)
    steps = [json.loads(x)["step"] for x in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert steps == list(range(1, s["global_step"] + 1)) and s["adapter_reload_check"]["ok"]


def test_summary_records_best_adapter_integrity(tmp_path):
    _, _, s = run(make_cfg(), tmp_path)
    assert s["best_adapter_integrity_errors"] == []


def test_verify_checkpoints_cli_on_real_run(tmp_path, capsys):
    import scripts.train as tr
    run(make_cfg(), tmp_path)
    assert tr.main(["--verify-checkpoints", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["best_adapter"] == "intact"
    f = tmp_path / "best_adapter/adapter_model.safetensors"
    f.write_bytes(f.read_bytes()[:-4] + b"BAD!")
    assert tr.main(["--verify-checkpoints", str(tmp_path)]) == 9


def test_accumulation_equivalence_is_numerical_not_bitwise_and_dropout_breaks_it():
    """Documents the corrected claim: with dropout 0 grads agree within fp32 tolerance; with dropout > 0 they do not."""
    col = Collator(TOK.pad_token_id)
    outs = []
    for parts in ([[TRAIN[0]], [TRAIN[1]]], [[TRAIN[0], TRAIN[1]]]):
        model, _ = build(make_cfg(lora__dropout=0.5))
        with torch.no_grad():
            g = torch.Generator().manual_seed(1)
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.1)
        torch.manual_seed(123)
        accumulate_window(model, parts, col, "cpu", False)
        outs.append({n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad})
    assert any(not torch.allclose(outs[0][n], outs[1][n], atol=1e-6, rtol=1e-4) for n in outs[0])


def test_progress_eta_and_projection_logged(tmp_path):
    msgs = []
    run(make_cfg(training__epochs=3), tmp_path, log=msgs.append)         # 6 steps -> projection at step 5
    step_lines = [m for m in msgs if m.startswith("step ")]
    assert step_lines and all("s/step" in m and "ETA" in m and "peak GPU" in m for m in step_lines)
    assert any(m.startswith("[projection]") for m in msgs)
    pr = json.loads((tmp_path / "progress.json").read_text())
    assert pr["total_steps"] == 6 and pr["step"] >= 5 and pr["eta_seconds_steps_only"] >= 0 and pr["mean_step_seconds_recent"] > 0


def test_hms():
    assert T._hms(3725) == "1:02:05" and T._hms(-5) == "0:00:00"


def test_epochs_completed_counts_full_epochs_not_zero_based_index():
    from src.training import epochs_completed
    assert epochs_completed(2, 100, 100) == 3   # finished the last of 3 epochs (the Kaggle run reported 2 before the fix)
    assert epochs_completed(1, 50, 100) == 1    # stopped half-way through the second epoch
    assert epochs_completed(2, 0, 100) == 2     # just advanced into epoch index 2
    assert epochs_completed(0, 100, 100) == 1


def test_real_tiny_run_reports_full_epoch_count(tmp_path):
    c = make_cfg()
    _, _, s = run(c, tmp_path)
    assert s["finished"] and s["epochs_completed"] == c["training"]["epochs"]
    assert s["last_epoch_index_zero_based"] == c["training"]["epochs"] - 1
