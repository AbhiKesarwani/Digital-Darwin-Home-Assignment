import json
import shutil
from pathlib import Path

import pytest

import scripts.evaluate as ev
from src.generation import GenerationResult

G1 = {"intent": "late_delivery", "sentiment": "negative", "order_id": "11", "product_name": "Atta", "city": "Pune", "amount_inr": 100}
G2 = {"intent": "other", "sentiment": "neutral", "order_id": None, "product_name": None, "city": None, "amount_inr": None}
RECS = [{"id": "r1", "input": "text one", "output": G1}, {"id": "r2", "input": "text two", "output": G2}]
REAL_ROOT = Path(__file__).resolve().parents[1] / "data"


def fake(responses, calls=None):
    def fn(items, sink):
        if calls is not None:
            calls.extend(i.id for i in items)
        res = [GenerationResult(i.id, responses[i.id], 5, 5, "eos") for i in items]
        sink(res)
        return res
    return fn


def test_evaluate_split_artifacts_and_order(tmp_path):
    resp = {"r1": json.dumps(G1), "r2": "```json\n" + json.dumps(G2) + "\n```"}
    s = ev.evaluate_split("validation", RECS, ["english", "hinglish"], fake(resp), tmp_path)
    for f in ("raw_predictions.jsonl", "parsed_predictions.jsonl", "metrics.json", "per_field_metrics.json",
              "confusion_matrices.json", "failed_predictions.jsonl", "run_config.json"):
        assert (tmp_path / f).exists()
    raw = [json.loads(x) for x in (tmp_path / "raw_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in raw] == ["r1", "r2"] and raw[1]["raw_response"].startswith("```")  # raw preserved verbatim
    assert s["headline"]["valid_json_rate"] == 0.5 and s["headline"]["exact_match"] == 0.5  # strict: fence NOT repaired
    assert s["metrics"]["recovered_normalized"]["exact_match"] == 1 and s["metrics"]["recovered_normalized"]["n_repaired"] == 1
    failed = [json.loads(x) for x in (tmp_path / "failed_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [f["id"] for f in failed] == ["r2"]


def test_resume_skips_done_and_rescore_needs_no_model(tmp_path):
    resp = {"r1": json.dumps(G1), "r2": json.dumps(G2)}
    ev.evaluate_split("validation", RECS[:1], [None], fake(resp), tmp_path)
    calls = []
    ev.evaluate_split("validation", RECS, [None, None], fake(resp, calls), tmp_path)
    assert calls == ["r2"]
    s = ev.evaluate_split("validation", RECS, [None, None], None, tmp_path, rescore=True)
    assert s["headline"]["exact_match"] == 1


def test_rescore_missing_raw_fails(tmp_path):
    with pytest.raises(SystemExit):
        ev.evaluate_split("validation", RECS, [None, None], None, tmp_path, rescore=True)


def test_generation_failure_counts_in_denominator(tmp_path):
    def fn(items, sink):
        res = [GenerationResult(i.id, "", 0, 0, "error", "boom") for i in items]
        sink(res)
        return res
    s = ev.evaluate_split("validation", RECS, [None, None], fn, tmp_path)
    assert s["n_records"] == 2 and s["headline"]["exact_match"] == 0 and s["n_failed_records"] == 2


def test_dataset_hash_verification(tmp_path):
    assert ev.verify_dataset(REAL_ROOT) == []
    root = tmp_path / "d"
    shutil.copytree(REAL_ROOT, root, ignore=shutil.ignore_patterns("raw", "batches", "scenarios"))
    (root / "validation.jsonl").write_text("tampered\n", encoding="utf-8")
    assert "validation.jsonl" in ev.verify_dataset(root)


def _cfg(tmp_path, root):
    return ["--config", str(Path(ev.ROOT) / "configs/baseline.yaml"), "--data-root", str(root), "--output-dir", str(tmp_path / "out")]


def test_cli_refuses_tampered_dataset_and_test_without_confirm(tmp_path, capsys):
    root = tmp_path / "d"
    shutil.copytree(REAL_ROOT, root)
    assert ev.main(_cfg(tmp_path, root) + ["--check-only"]) == 0
    assert ev.main(_cfg(tmp_path, root) + ["--split", "test"]) == 2
    (root / "test.jsonl").write_text("x\n", encoding="utf-8")
    assert ev.main(_cfg(tmp_path, root) + ["--check-only"]) == 3


def test_cli_end_to_end_with_fake_generator_limit(tmp_path):
    def fn(items, sink):
        res = [GenerationResult(i.id, "{}", 1, 1, "eos") for i in items]
        sink(res)
        return res
    assert ev.main(_cfg(tmp_path, REAL_ROOT) + ["--split", "validation", "--limit", "5"], generate_fn=fn) == 0
    m = json.loads((tmp_path / "out/validation/metrics.json").read_text(encoding="utf-8"))
    assert m["n_records"] == 5 and m["partial_run"] is True and m["headline"]["schema_valid_rate"] == 0
    rc = json.loads((tmp_path / "out/validation/run_config.json").read_text(encoding="utf-8"))
    assert rc["dataset_verified_against_manifest"] is True and rc["prompt_sha256"] and rc["config"]["model"]["revision"]


def _approval(tmp_path, **override):
    cfg = ev.load_yaml(Path(ev.ROOT) / "configs/baseline.yaml")
    fp = ev.build_fingerprint(cfg, "validation", REAL_ROOT)
    fp.update(override)
    p = tmp_path / "inference_approval.json"
    p.write_text(json.dumps({"kind": "inference_settings_approval", "approved_split": "validation", "fingerprint": fp}), encoding="utf-8")
    return str(p)


def test_test_split_needs_matching_validation_approval(tmp_path):
    def fn(items, sink):
        res = [GenerationResult(i.id, "{}", 1, 1, "eos") for i in items]
        sink(res)
        return res
    base = _cfg(tmp_path, REAL_ROOT) + ["--split", "test", "--confirm-test", "--limit", "2"]
    assert ev.main(base, generate_fn=fn) == 2                                            # no approval at all
    assert ev.main(base + ["--approval", str(tmp_path / "missing.json")], generate_fn=fn) == 4
    for bad in ({"prompt_sha256": "x"}, {"model_revision": "0" * 40}, {"generation": {"batch_size": 8, "max_new_tokens": 999, "do_sample": False, "enable_thinking": False}}):
        assert ev.main(base + ["--approval", _approval(tmp_path, **bad)], generate_fn=fn) == 4
    assert not (tmp_path / "out/test/raw_predictions.jsonl").exists()                     # nothing generated when refused
    assert ev.main(base + ["--approval", _approval(tmp_path)], generate_fn=fn) == 0


def test_inference_speed_reported_and_resume_aware(tmp_path):
    resp = {"r1": json.dumps(G1), "r2": json.dumps(G2)}
    s1 = ev.evaluate_split("validation", RECS[:1], [None], fake(resp), tmp_path)
    sp = s1["inference_speed"]
    assert sp["records_generated_this_session"] == 1 and sp["new_tokens_per_second"] >= 0 and sp["generation_wall_seconds"] >= 0
    s2 = ev.evaluate_split("validation", RECS, [None, None], fake(resp), tmp_path)
    assert s2["inference_speed"]["records_generated_this_session"] == 1                  # only the resumed record
    s3 = ev.evaluate_split("validation", RECS, [None, None], None, tmp_path, rescore=True)
    assert s3["inference_speed"] is None


def test_test_run_is_logged(tmp_path):
    def fn(items, sink):
        res = [GenerationResult(i.id, "{}", 1, 1, "eos") for i in items]
        sink(res)
        return res
    assert ev.main(_cfg(tmp_path, REAL_ROOT) + ["--split", "test", "--confirm-test", "--limit", "2",
                                                  "--approval", _approval(tmp_path)], generate_fn=fn) == 0
    assert (tmp_path / "test_run_log.jsonl").exists()


def test_gold_not_used_by_generator_input():
    seen = []
    def fn(items, sink):
        seen.extend(items)
        return []
    try:
        ev.evaluate_split("validation", RECS, [None, None], fn, Path(__import__("tempfile").mkdtemp()))
    except KeyError:
        pass  # fake returned nothing; we only inspect what the generator received
    assert seen and all(set(vars(i)) == {"id", "text"} for i in seen)


def test_malformed_penalized_and_kept_in_denominator(tmp_path):
    good = {"r1": json.dumps(G1), "r2": json.dumps(G2)}
    bad = {"r1": json.dumps(G1), "r2": "not json"}
    a = ev.evaluate_split("validation", RECS, [None, None], fake(good), tmp_path / "a")
    b = ev.evaluate_split("validation", RECS, [None, None], fake(bad), tmp_path / "b")
    assert b["n_records"] == 2 and b["metrics"]["strict"]["n_records"] == 2
    assert b["headline"]["field_f1_micro"] < a["headline"]["field_f1_micro"] == 1
    assert b["metrics"]["strict"]["per_field"]["intent"]["fn"] == 1  # gold intent non-null, unparsable => FN


def _fp(**kw):
    cfg = {"model": {"name": "m", "revision": "r1", "adapter_dir": None, "dtype": "float16", "device": "auto"},
           "generation": {"batch_size": 8, "max_new_tokens": 128, "do_sample": False, "enable_thinking": False}}
    for k, v in kw.items():
        sect = "generation" if k in cfg["generation"] else "model"
        cfg[sect][k] = v
    return ev.build_fingerprint(cfg, "validation", REAL_ROOT)


@pytest.mark.parametrize("change", [{"revision": "r2"}, {"adapter_dir": "ckpt"}, {"max_new_tokens": 64}, {"batch_size": 1}, {"dtype": "float32"}])
def test_resume_refuses_mixed_settings(tmp_path, change):
    resp = {"r1": json.dumps(G1), "r2": json.dumps(G2)}
    ev.evaluate_split("validation", RECS[:1], [None], fake(resp), tmp_path, fingerprint=_fp())
    with pytest.raises(SystemExit):
        ev.evaluate_split("validation", RECS, [None, None], fake(resp), tmp_path, fingerprint=_fp(**change))
    with pytest.raises(SystemExit):
        ev.evaluate_split("validation", RECS, [None, None], None, tmp_path, rescore=True, fingerprint=_fp(**change))
    ev.evaluate_split("validation", RECS, [None, None], fake(resp), tmp_path, fingerprint=_fp())  # same settings resume fine


def test_resume_refuses_dataset_or_prompt_change(tmp_path, monkeypatch):
    resp = {"r1": json.dumps(G1), "r2": json.dumps(G2)}
    ev.evaluate_split("validation", RECS[:1], [None], fake(resp), tmp_path, fingerprint=_fp())
    fp = _fp()
    for key in ("split_sha256", "prompt_sha256", "prompt_version"):
        with pytest.raises(SystemExit):
            ev.evaluate_split("validation", RECS, [None, None], fake(resp), tmp_path, fingerprint={**fp, key: "other"})


def test_raw_without_fingerprint_refused(tmp_path):
    (tmp_path / "raw_predictions.jsonl").write_text(json.dumps({"id": "r1", "raw_response": "{}", "n_prompt_tokens": 1, "n_new_tokens": 1, "finish_reason": "eos"}) + "\n")
    with pytest.raises(SystemExit):
        ev.evaluate_split("validation", RECS, [None, None], fake({}), tmp_path, fingerprint=_fp())


def test_generation_diagnostics(tmp_path):
    def fn(items, sink):
        res = [GenerationResult("r1", json.dumps(G1), 5, 30, "eos"), GenerationResult("r2", '{"intent": "oth', 5, 128, "max_new_tokens")]
        sink(res)
        return res
    d = ev.evaluate_split("validation", RECS, [None, None], fn, tmp_path)["generation_diagnostics"]
    assert d["finish_reasons"] == {"eos": 1, "max_new_tokens": 1} and d["truncation_rate"] == 0.5 and d["eos_completion_rate"] == 0.5
    assert d["truncated_but_schema_valid"] == 0 and d["new_tokens"]["max"] == 128
