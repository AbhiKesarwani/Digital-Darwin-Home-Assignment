"""Offline tests of scripts/colab_support.py and of the notebook's stage-to-stage command flow (fake generator + fake GPU evidence).
Nothing here is GPU evidence."""
import json
import zipfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import scripts.colab_support as cs  # noqa: E402
import scripts.evaluate as ev  # noqa: E402
import scripts.make_source_zip as msz  # noqa: E402
import scripts.train as tr  # noqa: E402
from src.dataset_io import load_yaml  # noqa: E402
from src.generation import GenerationResult  # noqa: E402

ROOT = Path(cs.ROOT)


def call(capsys, argv):
    capsys.readouterr()                      # drop anything printed by earlier steps (evaluate.py etc.)
    rc = cs.main(argv)
    out = capsys.readouterr().out
    return rc, json.loads(out)


# ---------------------------------------------------------------------------------------------- env / storage / gpu
def test_env_reports_json_and_matches_gpu_presence(capsys):
    rc, r = call(capsys, ["env"])
    assert r["python_is_3_11"] == (cs.sys.version_info[:2] == (3, 11)) and rc == (0 if r["gpu"] else 1) and r["ok"] == bool(r["gpu"])


def test_storage_check_roundtrip_and_failure(tmp_path, capsys):
    rc, r = call(capsys, ["storage-check", "--path", str(tmp_path / "persist"), "--mib", "1"])
    assert rc == 0 and r["write_read_roundtrip_ok"] and not list((tmp_path / "persist").glob(".storage_check_*"))
    blocker = tmp_path / "file"
    blocker.write_text("x")
    rc, r = call(capsys, ["storage-check", "--path", str(blocker / "sub"), "--mib", "1"])      # cannot create a dir under a file
    assert rc == 1 and r["ok"] is False and "error" in r


def test_gpu_check_fails_cleanly_without_cuda(capsys):
    rc, r = call(capsys, ["gpu-check"])
    if torch.cuda.is_available():
        pytest.skip("a CUDA GPU is present here: gate behaviour on a real T4 is not testable offline")
    assert rc == 1 and r["ok"] is False and "is_available" in r["error"]


def test_gpu_idle_gate(monkeypatch, capsys):
    monkeypatch.setattr(cs, "_smi", lambda q: [["120", "15360"]])
    assert call(capsys, ["gpu-idle", "--max-mib", "500"])[0] == 0
    monkeypatch.setattr(cs, "_smi", lambda q: [["9000", "15360"]])
    rc, r = call(capsys, ["gpu-idle", "--max-mib", "500"])
    assert rc == 1 and "still in use" in r["error"]
    monkeypatch.setattr(cs, "_smi", lambda q: None)
    assert call(capsys, ["gpu-idle"])[0] == 1


# ---------------------------------------------------------------------------------------------- source identity
@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    d = tmp_path_factory.mktemp("snap")
    r = msz.build(ROOT, d / "dist")
    zipfile.ZipFile(r["zip"]).extractall(d / "x")
    return {"zip": r["zip"], "sha": r["zip_sha256"], "root": d / "x" / "section_b", "commit": r["git_commit"], "dir": d}


def test_verify_source_accepts_good_snapshot(snapshot, capsys):
    rc, r = call(capsys, ["verify-source", "--root", str(snapshot["root"]), "--zip", snapshot["zip"], "--expect-zip-sha256", snapshot["sha"],
                          "--allow-dirty"])
    assert rc == 0 and r["dataset"]["mismatch"] == [] and r["dataset"]["files_checked"] == 18 and r["source"]["ok"]


def test_verify_source_rejects_wrong_zip_hash_commit_and_dirty(snapshot, capsys, tmp_path):
    base = ["verify-source", "--root", str(snapshot["root"]), "--allow-dirty"]
    rc, r = call(capsys, base + ["--zip", snapshot["zip"], "--expect-zip-sha256", "0" * 64])
    assert rc == 1 and any("zip sha256" in e for e in r["errors"])
    if snapshot["commit"]:
        rc, r = call(capsys, base + ["--expect-commit", "f" * 40])
        assert rc == 1 and any("expected" in e for e in r["errors"])
    # a manifest that claims a dirty tree is refused unless explicitly allowed
    import shutil
    copy = tmp_path / "copy"
    shutil.copytree(snapshot["root"], copy)
    m = json.loads((copy / "SOURCE_MANIFEST.json").read_text())
    m["git_dirty"] = True
    (copy / "SOURCE_MANIFEST.json").write_text(json.dumps(m))
    rc, r = call(capsys, ["verify-source", "--root", str(copy)])
    assert rc == 1 and any("DIRTY" in e for e in r["errors"])
    assert call(capsys, ["verify-source", "--root", str(copy), "--allow-dirty"])[0] == 0


def test_verify_source_rejects_tampered_dataset_and_source(snapshot, capsys, tmp_path):
    import shutil
    for victim, needle in (("data/test.jsonl", "frozen dataset"), ("src/training.py", "differ from SOURCE_MANIFEST")):
        copy = tmp_path / victim.replace("/", "_")
        shutil.copytree(snapshot["root"], copy)
        with open(copy / victim, "ab") as f:
            f.write(b"\n# tampered\n")
        rc, r = call(capsys, ["verify-source", "--root", str(copy), "--allow-dirty"])
        assert rc == 1 and any(needle in e for e in r["errors"]), r["errors"]


def test_verify_github_requires_full_pinned_clean_commit(tmp_path, capsys):
    import subprocess
    d = tmp_path / "r"
    d.mkdir()
    g = lambda *a: subprocess.run(["git", *a], cwd=d, check=True, capture_output=True, text=True).stdout.strip()  # noqa: E731
    g("init", "-q")
    (d / "a").write_text("x")
    g("add", ".")
    g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "x")
    head = g("rev-parse", "HEAD")
    assert call(capsys, ["verify-github", "--root", str(d), "--expect-commit", head])[0] == 0
    assert call(capsys, ["verify-github", "--root", str(d), "--expect-commit", head[:10]])[0] == 1      # abbreviated sha refused
    assert call(capsys, ["verify-github", "--root", str(d), "--expect-commit", "a" * 40])[0] == 1
    (d / "a").write_text("changed")
    assert call(capsys, ["verify-github", "--root", str(d), "--expect-commit", head])[0] == 1           # dirty tree refused


# ---------------------------------------------------------------------------------------------- profiles / configs
@pytest.mark.parametrize("profile", ["2x8", "1x16", "1x16_gc", "0.6b"])
def test_profile_config_smoke_args_and_gate_are_consistent(profile, tmp_path, capsys):
    """For each profile: the generated training config validates, and the smoke-test command line the notebook runs produces
    evidence (args) that the production GPU gate accepts for that same config — i.e. smoke evidence matches training exactly."""
    import importlib.util
    rc, sel = call(capsys, ["make-config", "--profile", profile, "--persist-root", str(tmp_path / "P"), "--out-dir", str(tmp_path / "sel"),
                            "--user-approved-0p6b"])
    assert rc == 0 and sel["config_problems"] == [] and sel["effective_batch"] == 16
    spec = importlib.util.spec_from_file_location("smoke_cli2", ROOT / "scripts/gpu_smoke_test.py")
    sm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm)
    a = sm.parse_args(["--run-dir", str(tmp_path / "run")] + sel["smoke_args"])
    cfg = load_yaml(Path(sel["training_config"]))
    evidence = {"args": vars(a), "compliance": {"technical_gpu_feasibility_natural_length": True,
                                                 "checks": {"fp16_only_no_bf16": True, "max_len_config_training_ok": True,
                                                               "native_layers_no_hub_kernels": True, "adapter_save_reload_and_tokenizer_ok": True}}}
    p = tmp_path / "smoke_test.json"
    p.write_text(json.dumps(evidence), encoding="utf-8")
    cfg["gates"]["gpu_smoke_test_json"] = str(p)
    assert tr.check_gpu_evidence(cfg) == []
    t = cfg["training"]
    assert (t["micro_batch_size"], t["gradient_accumulation_steps"], t["gradient_checkpointing"], t["max_seq_len"], t["fp16"]) == \
           (sel["micro_batch"], sel["grad_accum"], sel["gradient_checkpointing"], 768, True)
    # evidence for ANOTHER profile must not pass this config
    other = "1x16" if profile != "1x16" else "2x8"
    om, og, ogc = {"2x8": (2, 8, False), "1x16": (1, 16, False)}[other] if other in ("2x8", "1x16") else (2, 8, False)
    evidence["args"].update({"micro_batch": om, "grad_accum": og, "grad_ckpt": ogc})
    p.write_text(json.dumps(evidence), encoding="utf-8")
    assert tr.check_gpu_evidence(cfg)


def test_06b_profile_needs_explicit_user_approval(tmp_path, capsys):
    rc, r = call(capsys, ["make-config", "--profile", "0.6b", "--persist-root", str(tmp_path), "--out-dir", str(tmp_path / "s")])
    assert rc == 1 and "explicit user approval" in r["error"] and not (tmp_path / "s/training.yaml").exists()
    rc, r = call(capsys, ["make-config", "--profile", "bogus", "--persist-root", str(tmp_path), "--out-dir", str(tmp_path / "s")])
    assert rc == 1


def test_selected_configs_keep_prompt_data_and_gates(tmp_path, capsys):
    call(capsys, ["make-config", "--profile", "2x8", "--persist-root", str(tmp_path / "P"), "--out-dir", str(tmp_path / "sel")])
    tcfg, bcfg = load_yaml(tmp_path / "sel/training.yaml"), load_yaml(tmp_path / "sel/baseline.yaml")
    base_t, base_b = load_yaml(ROOT / "configs/training.yaml"), load_yaml(ROOT / "configs/baseline.yaml")
    assert tcfg["data"] == base_t["data"] and tcfg["prompt"] == base_t["prompt"] and tcfg["lora"] == base_t["lora"]
    assert bcfg["generation"] == base_b["generation"] and bcfg["data"] == base_b["data"]
    assert tcfg["gates"]["baseline_dir"] == bcfg["output_dir"] == str(tmp_path / "P" / "baseline")
    assert tcfg["model"]["revision"] == bcfg["model"]["revision"] == "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


# ---------------------------------------------------------------------------------------------- smoke gate (01B/01C)
def fake_smoke(cfg, overall="pass", compliance="full", **args):
    t, lo = cfg["training"], cfg["lora"]
    a = {"model_id": cfg["model"]["name"], "revision": cfg["model"]["revision"], "debug_cpu_tiny": False, "max_len": t["max_seq_len"],
         "micro_batch": t["micro_batch_size"], "grad_accum": t["gradient_accumulation_steps"], "grad_ckpt": t["gradient_checkpointing"],
         "lora_r": lo["r"], "lora_alpha": lo["alpha"], "lora_dropout": lo["dropout"]}
    a.update(args)
    meas = {"mean_step_seconds": 0.5, "samples_per_second": 4.0, "all_losses_finite": True, "all_grads_finite_nonskipped": True,
            "memory": {"peak_allocated_gib": 9.1}}
    return {"overall": overall, "args": a, "stages": {
        "env": {"status": "pass", "result": {"gpu_name": "Tesla T4", "is_t4": True, "python": "3.11.15", "python_is_3_11": True}},
        "model_lora": {"status": "pass", "result": {"counts_match": True, "trainable_params_counted": 17432576}},
        "train": {"status": "pass", "result": {"natural_length_measured": meas, "max_len_config": {"measured": meas},
                                                "verdict_natural": {"passed": True}, "verdict_max_len_config": {"passed": True}}},
        "persistence": {"status": "pass", "result": {"logits_match": True, "generated_ids_identical": True, "tokenizer_reload": {"ok": True}}}},
        "compliance": {"technical_gpu_feasibility_natural_length": True, "assignment_compliance": compliance, "failed_checks": [], "unresolved_checks": [],
                       "checks": {"fp16_only_no_bf16": True, "max_len_config_training_ok": True,
                                                               "native_layers_no_hub_kernels": True, "adapter_save_reload_and_tokenizer_ok": True}}}


def test_check_smoke_gate(tmp_path, capsys):
    cfg = load_yaml(ROOT / "configs/training.yaml")
    cases = {"full": (fake_smoke(cfg), 0), "partial": (fake_smoke(cfg, overall="partial"), 1),
             "noncompliant": (fake_smoke(cfg, compliance="incomplete"), 1), "wrong_shape": (fake_smoke(cfg, micro_batch=1), 1)}
    for name, (ev_json, want) in cases.items():
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(ev_json), encoding="utf-8")
        rc, r = call(capsys, ["check-smoke", "--smoke-json", str(p), "--config", str(ROOT / "configs/training.yaml")])
        assert rc == want, (name, r["errors"])
    assert r["throughput_natural"]["mean_step_seconds"] == 0.5 and r["gpu_memory_gib_max_len_config_peak"] == 9.1     # last case still summarizes


def test_freeze_env_structure(tmp_path, capsys):
    rc, r = call(capsys, ["freeze-env", "--out-dir", str(tmp_path)])
    assert (tmp_path / "pip_freeze_colab.txt").exists() and (tmp_path / "environment_lock.json").exists()
    assert set(r) >= {"pin_mismatches", "pins_not_installed", "freeze_sha256", "python_is_3_11", "ok"}
    assert r["ok"] == (rc == 0) and r["python_is_3_11"]
    assert not r["pins_not_installed"] or all(isinstance(x, str) for x in r["pins_not_installed"])


# ---------------------------------------------------------------------------------------------- the notebook's stage flow (fake model)
def _fake_gen(finish="eos"):
    def fn(items, sink):
        res = [GenerationResult(i.id, "{}", 5, 4, finish) for i in items]
        sink(res)
        return res
    return fn


@pytest.fixture()
def flow(tmp_path, capsys):
    persist = tmp_path / "P"
    rc, sel = call(capsys, ["make-config", "--profile", "2x8", "--persist-root", str(persist), "--out-dir", str(tmp_path / "sel")])
    assert rc == 0
    return {"persist": persist, "sel": sel, "base_cfg": sel["baseline_config"], "train_cfg": sel["training_config"], "tmp": tmp_path}


def test_stage_c_flow_pilot_validation_report_approval_test_then_training_gates(flow, capsys):
    pilot, base = flow["tmp"] / "pilot", flow["persist"] / "baseline"
    # C1 pilot (separate dir, partial)
    assert ev.main(["--config", flow["base_cfg"], "--split", "validation", "--limit", "16", "--output-dir", str(pilot)], generate_fn=_fake_gen()) == 0
    rc, r = call(capsys, ["report-baseline", "--dir", str(pilot), "--split", "validation"])
    assert r["partial_run"] is True and r["n_records"] == 16 and r["truncation_rate(max_new_tokens)"] == 0.0 and r["eos_completion_rate"] == 1.0
    # test is refused before validation approval, and approval is refused for a partial pilot
    assert ev.main(["--config", flow["base_cfg"], "--split", "test", "--confirm-test"], generate_fn=_fake_gen()) == 2
    assert call(capsys, ["approve-inference", "--dir", str(pilot)])[0] == 1
    # C2 full validation, C3 report
    assert ev.main(["--config", flow["base_cfg"], "--split", "validation"], generate_fn=_fake_gen()) == 0
    rc, r = call(capsys, ["report-baseline", "--dir", str(base), "--split", "validation"])
    assert r["n_records"] == 240 and r["partial_run"] is False and r["json_validity_rate(raw, strict)"] == 1.0 and r["schema_validity_rate"] == 0.0  # '{}' = valid JSON object, wrong schema
    assert r["inference_speed"]["records_generated_this_session"] == 240 and r["settings"]["generation"]["max_new_tokens"] == 128
    # training gates: GPU evidence and baseline test still missing
    pg = json.loads(_run_cli_json(tr, ["--config", flow["train_cfg"], "--check-config"], capsys))["production_gates"]
    assert pg["baseline_evidence"] and pg["gpu_evidence"] and not pg["dataset"]
    # C4 approval, then C5 test
    rc, r = call(capsys, ["approve-inference", "--dir", str(base), "--note", "reviewed validation"])
    assert rc == 0 and (base / "inference_approval.json").exists() and "VALIDATION results only" in r["approval"]["statement"]
    assert ev.main(["--config", flow["base_cfg"], "--split", "test", "--confirm-test", "--approval", str(base / "inference_approval.json")],
                   generate_fn=_fake_gen()) == 0
    assert (flow["persist"] / "test_run_log.jsonl").exists()
    # B3 fake smoke evidence for this shape + C6: everything passes except the CUDA runtime check (no GPU offline)
    tcfg = load_yaml(flow["train_cfg"])
    sj = flow["tmp"] / "smoke_test.json"
    sj.write_text(json.dumps(fake_smoke(tcfg)), encoding="utf-8")
    tcfg["gates"]["gpu_smoke_test_json"] = str(sj)
    import yaml
    Path(flow["train_cfg"]).write_text(yaml.safe_dump(tcfg, sort_keys=False), encoding="utf-8")
    pg = json.loads(_run_cli_json(tr, ["--config", flow["train_cfg"], "--check-config"], capsys))["production_gates"]
    assert pg["dataset"] == [] and pg["gpu_evidence"] == [] and pg["baseline_evidence"] == []
    assert pg["passed"] == (pg["runtime"] == [])                                 # only the runtime (CUDA) gate may still fail offline
    if not pg["passed"]:                                                           # offline: production training refuses (exit 5)
        assert tr.main(["--config", flow["train_cfg"]]) == 5


def _run_cli_json(mod, argv, capsys):
    capsys.readouterr()
    assert mod.main(argv) == 0
    return capsys.readouterr().out


def test_approval_rejects_truncation_errors_and_changed_settings(flow, capsys):
    base = flow["persist"] / "baseline"
    assert ev.main(["--config", flow["base_cfg"], "--split", "validation"], generate_fn=_fake_gen("max_new_tokens")) == 0
    rc, r = call(capsys, ["approve-inference", "--dir", str(base)])
    assert rc == 1 and any("truncation_rate" in e for e in r["errors"]) and not (base / "inference_approval.json").exists()
    rc, r = call(capsys, ["approve-inference", "--dir", str(base), "--accept-truncation"])
    assert rc == 0 and r["approval"]["accepted_truncation"] is True
    # settings edited after approval -> the test run is refused (exit 4) even with the approval file present
    import yaml
    b = load_yaml(flow["base_cfg"])
    b["generation"]["max_new_tokens"] = 999
    changed = flow["tmp"] / "baseline_changed.yaml"
    changed.write_text(yaml.safe_dump(b, sort_keys=False), encoding="utf-8")
    assert ev.main(["--config", str(changed), "--split", "test", "--confirm-test", "--approval", str(base / "inference_approval.json")],
                   generate_fn=_fake_gen()) == 4


def test_generation_errors_block_approval(flow, capsys):
    def err(items, sink):
        res = [GenerationResult(i.id, "", 0, 0, "error", "boom") for i in items]
        sink(res)
        return res
    assert ev.main(["--config", flow["base_cfg"], "--split", "validation"], generate_fn=err) == 0
    rc, r = call(capsys, ["approve-inference", "--dir", str(flow["persist"] / "baseline"), "--accept-truncation"])
    assert rc == 1 and any("generation errors" in e for e in r["errors"])


# ---------------------------------------------------------------------------------------------- export / restore
@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    """A real (tiny, CPU) training run laid out like the Colab PERSIST dir."""
    import tests.test_training as tt
    persist = tmp_path_factory.mktemp("persist")
    run_dir = persist / "training" / "tiny"
    tt.run(tt.make_cfg(), run_dir)
    (persist / "baseline").mkdir()
    (persist / "baseline" / "metrics.json").write_text('{"ok": 1}')
    (persist / "phase01").mkdir()
    (persist / "phase01" / "pip_freeze_colab.txt").write_text("torch==0\n")
    return persist, run_dir


def test_export_archives_contents_and_exclusions(tiny_run, tmp_path, capsys):
    persist, run_dir = tiny_run
    (persist / "phase01" / "leak.json").write_text(json.dumps({"k": "hf_" + "Ab9" * 12}))            # credential-like -> must be skipped
    (persist / "phase01" / "huge.json").write_bytes(b"0" * (cs.CAP_EVIDENCE + 1))                   # too big -> must be skipped
    (persist / "phase01" / "stray.pt").write_bytes(b"w")                                             # tensors are not evidence
    rc, r = call(capsys, ["export", "--persist-root", str(persist), "--out-dir", str(tmp_path / "ex"), "--training-run", str(run_dir)])
    assert rc == 0 and set(r["archives"]) == {"evidence", "adapter", "checkpoints"}
    ev_zip = zipfile.ZipFile(r["archives"]["evidence"]["path"])
    names = ev_zip.namelist()
    assert "ARCHIVE_MANIFEST.json" in names and "persist/baseline/metrics.json" in names and "persist/phase01/pip_freeze_colab.txt" in names
    assert not any(n.endswith((".safetensors", ".pt")) or "/checkpoints/" in n or "/best_adapter/" in n for n in names)
    skipped = " ".join(r["skipped_files"])
    assert "leak.json" in skipped and "huge.json" in skipped and "stray.pt" in skipped
    ad = zipfile.ZipFile(r["archives"]["adapter"]["path"]).namelist()
    assert "best_adapter/adapter_model.safetensors" in ad and "best_adapter/MANIFEST.json" in ad and "run/training_summary.json" in ad
    assert all(not n.startswith("checkpoints/") for n in ad)
    ck = zipfile.ZipFile(r["archives"]["checkpoints"]["path"]).namelist()
    assert any(n.startswith("checkpoints/step-") and n.endswith("training_state.pt") for n in ck) and "best_adapter/adapter_model.safetensors" in ck
    assert len({n.split("/")[1] for n in ck if n.startswith("checkpoints/")}) <= 2                   # newest intact two only
    for kind in ("evidence", "adapter", "checkpoints"):                                              # manifest hashes match the archive bytes
        z = zipfile.ZipFile(r["archives"][kind]["path"])
        man = json.loads(z.read("ARCHIVE_MANIFEST.json"))["files"]
        import hashlib
        assert all(hashlib.sha256(z.read(n)).hexdigest() == m["sha256"] for n, m in man.items())


def test_export_never_ships_full_weights(tiny_run, tmp_path, capsys, monkeypatch):
    persist, run_dir = tiny_run
    monkeypatch.setattr(cs, "CAP_ADAPTER", 1000)                                                    # simulate "model-sized" files
    monkeypatch.setattr(cs, "CAP_CHECKPOINT", 1000)
    rc, r = call(capsys, ["export", "--persist-root", str(persist), "--out-dir", str(tmp_path / "ex"), "--training-run", str(run_dir), "--kind", "adapter"])
    z = zipfile.ZipFile(r["archives"]["adapter"]["path"])
    assert "best_adapter/adapter_model.safetensors" not in z.namelist() and any("looks like model weights" in s for s in r["skipped_files"])


def test_export_refuses_corrupt_best_adapter_and_no_checkpoint(tiny_run, tmp_path, capsys):
    import shutil
    persist, run_dir = tiny_run
    bad = tmp_path / "bad"
    shutil.copytree(run_dir, bad)
    w = bad / "best_adapter/adapter_model.safetensors"
    w.write_bytes(w.read_bytes()[:-4] + b"BAD!")
    rc, r = call(capsys, ["export", "--persist-root", str(persist), "--out-dir", str(tmp_path / "ex"), "--training-run", str(bad), "--kind", "adapter"])
    assert rc == 1 and "not intact" in r["error"]
    shutil.rmtree(bad / "checkpoints")
    rc, r = call(capsys, ["export", "--persist-root", str(persist), "--out-dir", str(tmp_path / "ex2"), "--training-run", str(bad), "--kind", "checkpoints"])
    assert rc == 1 and "no intact checkpoint" in r["error"]


def test_restore_roundtrip_enables_resume_and_rejects_tampering(tiny_run, tmp_path, capsys):
    persist, run_dir = tiny_run
    rc, r = call(capsys, ["export", "--persist-root", str(persist), "--out-dir", str(tmp_path / "ex"), "--training-run", str(run_dir), "--kind", "checkpoints"])
    z = r["archives"]["checkpoints"]["path"]
    dest = tmp_path / "fresh_runtime" / "training" / "tiny"
    rc, r = call(capsys, ["restore", "--zip", z, "--dest", str(dest)])
    assert rc == 0 and r["intact_checkpoints"] and (dest / "best_adapter" / "adapter_model.safetensors").exists()
    from src.training import valid_checkpoints, verify_dir
    assert valid_checkpoints(dest)[1] == {} and verify_dir(dest / "best_adapter") == []
    # tampered archive member -> restore fails verification
    bad = tmp_path / "tampered.zip"
    with zipfile.ZipFile(z) as zin, zipfile.ZipFile(bad, "w") as zout:
        for it in zin.infolist():
            data = zin.read(it.filename)
            if it.filename.endswith("training_state.pt"):
                data = data[:-4] + b"BAD!"
            zout.writestr(it, data)
    rc, r = call(capsys, ["restore", "--zip", str(bad), "--dest", str(tmp_path / "x2")])
    assert rc == 1 and r["errors"]
    # path traversal and wrong archive kind are refused
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("ARCHIVE_MANIFEST.json", json.dumps({"kind": "checkpoints", "files": {}}))
        zf.writestr("../escape.txt", "x")
    rc, r = call(capsys, ["restore", "--zip", str(evil), "--dest", str(tmp_path / "x3")])
    assert rc == 1 and "unsafe path" in r["error"] and not (tmp_path / "escape.txt").exists()
    rc, r = call(capsys, ["restore", "--zip", str(call(capsys, ["export", "--persist-root", str(persist), "--out-dir", str(tmp_path / "ex3"), "--kind", "evidence"])[1]["archives"]["evidence"]["path"]),
                          "--dest", str(tmp_path / "x4")])
    assert rc == 1 and "expected 'checkpoints'" in r["error"]


def test_restored_run_actually_resumes(tiny_run, tmp_path, capsys):
    """Restore into a fresh directory, then the SAME training call with resume=True continues from the restored checkpoint."""
    import tests.test_training as tt
    persist, run_dir = tiny_run
    z = call(capsys, ["export", "--persist-root", str(persist), "--out-dir", str(tmp_path / "ex"), "--training-run", str(run_dir), "--kind", "checkpoints"])[1]["archives"]["checkpoints"]["path"]
    dest = tmp_path / "res"
    assert call(capsys, ["restore", "--zip", z, "--dest", str(dest)])[0] == 0
    msgs = []
    _, _, s = tt.run(tt.make_cfg(), dest, resume=True, log=msgs.append)
    assert any(m.startswith("resumed from step-") for m in msgs) and s["finished"] and s["adapter_reload_check"]["ok"]


def test_evidence_archive_does_not_nest_previous_exports(tiny_run, tmp_path, capsys):
    persist, run_dir = tiny_run
    ex = persist / "exports"
    call(capsys, ["export", "--persist-root", str(persist), "--out-dir", str(ex), "--training-run", str(run_dir), "--kind", "evidence"])
    r = call(capsys, ["export", "--persist-root", str(persist), "--out-dir", str(ex), "--training-run", str(run_dir), "--kind", "evidence"])[1]
    assert not [n for n in zipfile.ZipFile(r["archives"]["evidence"]["path"]).namelist() if "exports/" in n or n.endswith(".zip")]
