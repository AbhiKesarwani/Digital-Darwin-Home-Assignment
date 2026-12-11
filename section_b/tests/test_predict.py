"""predict.py: input validation, model-source resolution, device policy, malformed-output policy, ordering, no gold leakage,
atomic output, and an end-to-end run through the REAL loader/generator on a tiny random local Qwen3 + a real saved PEFT adapter
(CPU; proves the plumbing, says nothing about model quality -- the real-model smoke test is recorded separately)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import predict as P  # noqa: E402
from src.generation import GenerationResult  # noqa: E402
from src.schema import OUTPUT_FIELDS, validate_record  # noqa: E402

GOOD = {"intent": "late_delivery", "sentiment": "negative", "order_id": "OD1", "product_name": "rice", "city": None, "amount_inr": 450}


def write(p: Path, rows):
    p.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows), encoding="utf-8")
    return p


def fake_loader(*args):
    return object()


def scripted(responses: dict, seen: list | None = None):
    """generate_fn returning scripted raw text per id; records which texts / batch sizes it was given."""
    def gen(loaded, items, batch_size, max_new_tokens, enable_thinking, on_batch):
        assert (max_new_tokens, enable_thinking) == (128, False)
        for s in range(0, len(items), batch_size):
            b = items[s:s + batch_size]
            if seen is not None:
                seen.append([(it.id, it.text) for it in b])
            on_batch([GenerationResult(it.id, responses.get(it.id, json.dumps(GOOD)), 10, 5, "eos") for it in b])
    return gen


def run(tmp_path, rows, responses=None, extra=(), seen=None, model_dir=None):
    inp = write(tmp_path / "in.jsonl", rows)
    out = tmp_path / "out.jsonl"
    md = model_dir or str(tmp_path)
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": P.DEFAULT_BASE}), encoding="utf-8")
    rc = P.main(["--model-dir", md, "--input", str(inp), "--output", str(out), *extra], load_fn=fake_loader,
                generate_fn=scripted(responses or {}, seen))
    return rc, out


def read(out):
    return [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]


def test_help_mentions_interface(capsys):
    with pytest.raises(SystemExit) as e:
        P.main(["--help"])
    assert e.value.code == 0
    t = capsys.readouterr().out
    for s in ("--model-dir", "--input", "--output", "--device", "--skip-invalid", "--diagnostics"):
        assert s in t


def test_order_ids_batches_and_output_schema(tmp_path):
    rows = [{"id": f"r{i}", "input": f"message {i}"} for i in range(19)][::-1]  # unusual order, 3 batches of 8
    seen = []
    rc, out = run(tmp_path, rows, seen=seen)
    assert rc == 0
    got = read(out)
    assert [g["id"] for g in got] == [r["id"] for r in rows]
    assert [len(b) for b in seen] == [8, 8, 3]
    for g in got:
        assert set(g) == {"id", "output"} and list(g["output"]) == list(OUTPUT_FIELDS)
        assert validate_record({"id": g["id"], "input": "x", "output": g["output"]}) == []


def test_gold_output_never_reaches_the_model_and_is_not_required(tmp_path):
    secret = "GOLD-LEAK-CANARY"
    rows = [{"id": "a", "input": "msg a", "output": {"intent": secret}}, {"id": "b", "input": "msg b"},
            {"id": "c", "input": "msg c", "output": "not even an object"}]
    seen = []
    rc, out = run(tmp_path, rows, seen=seen)
    assert rc == 0 and len(read(out)) == 3
    assert secret not in json.dumps(seen) and all(isinstance(t, str) for b in seen for _, t in b)
    assert "output" not in json.dumps(seen)


def test_empty_input_gives_empty_output_without_loading_a_model(tmp_path):
    inp = write(tmp_path / "in.jsonl", [])
    out = tmp_path / "o" / "out.jsonl"

    def boom(*a):
        raise AssertionError("model must not be loaded for empty input")
    assert P.main(["--model-dir", "x/y", "--input", str(inp), "--output", str(out)], load_fn=boom) == 0
    assert out.read_text() == ""


@pytest.mark.parametrize("rows,msg", [
    (['{"id": "a", "input": "ok"}', "{not json"], "malformed JSON"),
    ([{"id": "a"}], "`input` must be a string"),
    ([{"id": 5, "input": "x"}], "`id` must be a non-empty string"),
    ([{"id": "a", "input": "x"}, {"id": "a", "input": "y"}], "duplicate id"),
    (["[1, 2]"], "expected a JSON object"),
])
def test_malformed_input_is_fatal_and_writes_nothing(tmp_path, rows, msg, capsys):
    rc, out = run(tmp_path, rows)
    assert rc == P.EXIT_INPUT and not out.exists()
    assert msg in capsys.readouterr().err
    assert not list(tmp_path.glob("*.partial"))


def test_skip_invalid_keeps_valid_records_in_order(tmp_path, capsys):
    rc, out = run(tmp_path, [{"id": "a", "input": "x"}, "garbage", {"id": "b", "input": "y"}], extra=["--skip-invalid"])
    assert rc == 0 and [g["id"] for g in read(out)] == ["a", "b"]
    assert "skipped invalid input" in capsys.readouterr().err


def test_missing_input_file_and_same_in_out(tmp_path, capsys):
    assert P.main(["--model-dir", "a/b", "--input", str(tmp_path / "nope.jsonl"), "--output", str(tmp_path / "o")]) == P.EXIT_INPUT
    f = write(tmp_path / "x.jsonl", [{"id": "a", "input": "t"}])
    assert P.main(["--model-dir", "a/b", "--input", str(f), "--output", str(f)]) == P.EXIT_USAGE


@pytest.mark.parametrize("raw,status", [
    (json.dumps(GOOD), "model_strict"),
    ("```json\n" + json.dumps(GOOD) + "\n```", "model_recovered"),
    ("Sure! " + json.dumps(GOOD) + " hope this helps", "model_recovered"),
    ("I cannot do that", "fallback_unparseable"),
    ("", "fallback_unparseable"),
    (json.dumps({**GOOD, "intent": "nonsense"}), "fallback_unparseable"),
    (json.dumps({"intent": "other"}), "fallback_unparseable"),
    ("[1, 2, 3]", "fallback_unparseable"),
    (json.dumps({**GOOD, "amount_inr": "450"}), "fallback_unparseable"),
])
def test_postprocess_policy(raw, status):
    r = P.postprocess(raw)
    assert r["status"] == status
    if status.startswith("fallback"):
        assert r["output"] == P.FALLBACK_OUTPUT and r["output"]["order_id"] is None  # nothing invented
    else:
        assert r["output"] == GOOD


def test_fallback_is_flagged_not_hidden(tmp_path, capsys):
    rows = [{"id": "ok", "input": "a"}, {"id": "bad", "input": "b"}, {"id": "blank", "input": "   "}]
    diag = tmp_path / "d.jsonl"
    rc, out = run(tmp_path, rows, {"bad": "garbage"}, extra=["--diagnostics", str(diag)])
    assert rc == 0
    got = {g["id"]: g["output"] for g in read(out)}
    assert got["bad"] == P.FALLBACK_OUTPUT and got["blank"] == P.FALLBACK_OUTPUT and got["ok"] == GOOD
    st = {d["id"]: d["status"] for d in read(diag)}
    assert st == {"ok": "model_strict", "bad": "fallback_unparseable", "blank": "fallback_blank_input"}
    assert "FALLBACK" in capsys.readouterr().err
    rc2, _ = run(tmp_path, rows, {"bad": "garbage"}, extra=["--fail-on-fallback"])
    assert rc2 == P.EXIT_FALLBACK


def test_null_semantics_and_numeric_types_survive(tmp_path):
    rows = [{"id": "i", "input": "a"}, {"id": "f", "input": "b"}, {"id": "n", "input": "c"}]
    resp = {"i": json.dumps({**GOOD, "amount_inr": 1299}), "f": json.dumps({**GOOD, "amount_inr": 1299.5}),
            "n": json.dumps({**GOOD, "order_id": None, "product_name": None, "amount_inr": None})}
    rc, out = run(tmp_path, rows, resp)
    text = out.read_text(encoding="utf-8")
    got = {g["id"]: g["output"] for g in read(out)}
    assert isinstance(got["i"]["amount_inr"], int) and got["f"]["amount_inr"] == 1299.5 and isinstance(got["f"]["amount_inr"], float)
    assert got["n"]["order_id"] is None and got["n"]["amount_inr"] is None
    assert '"amount_inr": 1299,' in text or '"amount_inr": 1299}' in text


def test_generation_error_becomes_fallback_and_unicode_is_preserved(tmp_path):
    def gen(loaded, items, **kw):
        kw["on_batch"]([GenerationResult(items[0].id, "", 0, 0, "error", "boom")])
    inp = write(tmp_path / "in.jsonl", [{"id": "h", "input": "नमस्ते order"}])
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    rc = P.main(["--model-dir", str(tmp_path), "--input", str(inp), "--output", str(tmp_path / "o.jsonl")], load_fn=fake_loader, generate_fn=gen)
    assert rc == 0 and read(tmp_path / "o.jsonl")[0]["output"] == P.FALLBACK_OUTPUT


def test_fatal_generation_failure_leaves_no_output_and_keeps_old_file(tmp_path, capsys):
    inp = write(tmp_path / "in.jsonl", [{"id": "a", "input": "x"}])
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    out.write_text("OLD\n", encoding="utf-8")

    def gen(*a, **k):
        raise RuntimeError("CUDA out of memory")
    rc = P.main(["--model-dir", str(tmp_path), "--input", str(inp), "--output", str(out)], load_fn=fake_loader, generate_fn=gen)
    assert rc == P.EXIT_MODEL and out.read_text() == "OLD\n" and not list(tmp_path.glob("*.partial"))
    assert "generation failed" in capsys.readouterr().err

    def bad_load(*a):
        raise OSError("no such weights")
    assert P.main(["--model-dir", str(tmp_path), "--input", str(inp), "--output", str(out)], load_fn=bad_load) == P.EXIT_MODEL
    assert out.read_text() == "OLD\n"


# ---- model source resolution -------------------------------------------------------------------
def test_resolve_local_adapter_merged_and_nested(tmp_path):
    a = tmp_path / "ad"
    (a / "best_adapter").mkdir(parents=True)
    (a / "best_adapter" / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": P.DEFAULT_BASE, "revision": "abc"}))
    s = P.resolve_model_source(str(a))  # parent of best_adapter/ is accepted
    assert s["kind"] == "adapter" and s["revision"] == "abc" and s["location"].endswith("best_adapter")
    (a / "best_adapter" / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": P.DEFAULT_BASE}))
    assert P.resolve_model_source(str(a / "best_adapter"))["revision"] == P.DEFAULT_REVISION  # pinned default
    m = tmp_path / "merged"
    m.mkdir()
    (m / "config.json").write_text("{}")
    assert P.resolve_model_source(str(m))["kind"] == "merged"
    e = tmp_path / "empty"
    e.mkdir()
    with pytest.raises(P.CliError):
        P.resolve_model_source(str(e))


def test_resolve_hub_repo_adapter_and_merged_and_errors(tmp_path):
    cfg = tmp_path / "adapter_config.json"
    cfg.write_text(json.dumps({"base_model_name_or_path": P.DEFAULT_BASE}))
    s = P.resolve_model_source("owner/adapter", lambda r: ["adapter_config.json", "adapter_model.safetensors"], lambda r, f: str(cfg))
    assert (s["kind"], s["origin"], s["location"], s["revision"]) == ("adapter", "hub", "owner/adapter", P.DEFAULT_REVISION)
    assert P.resolve_model_source("owner/full", lambda r: ["config.json", "model.safetensors"])["kind"] == "merged"
    with pytest.raises(P.CliError) as e:
        P.resolve_model_source("owner/none", lambda r: ["README.md"])
    assert e.value.code == P.EXIT_USAGE

    def offline(r):
        raise ConnectionError("offline")
    with pytest.raises(P.CliError) as e:
        P.resolve_model_source("owner/x", offline)
    assert e.value.code == P.EXIT_MODEL and "offline" in e.value.msg
    for bad in ("not-a-repo", "./missing/dir", "C:/nope/x", "a/b/c"):
        with pytest.raises(P.CliError) as e:
            P.resolve_model_source(bad)
        assert e.value.code == P.EXIT_USAGE


def test_hub_repo_id_is_passed_to_loader_as_adapter(tmp_path, monkeypatch):
    cfg = tmp_path / "ac.json"
    cfg.write_text(json.dumps({"base_model_name_or_path": P.DEFAULT_BASE}))
    monkeypatch.setattr(P, "resolve_model_source", lambda md: P._adapter_source(md, json.loads(cfg.read_text()), "hub"))
    calls = []
    inp = write(tmp_path / "in.jsonl", [{"id": "a", "input": "x"}])
    rc = P.main(["--model-dir", "owner/repo", "--input", str(inp), "--output", str(tmp_path / "o.jsonl"), "--device", "cpu"],
                load_fn=lambda *a: calls.append(a) or object(), generate_fn=scripted({}))
    assert rc == 0 and calls == [(P.DEFAULT_BASE, P.DEFAULT_REVISION, "float32", "cpu", "owner/repo")]


# ---- device policy ------------------------------------------------------------------------------
@pytest.mark.parametrize("req,cuda,expect", [("auto", True, ("cuda", "float16")), ("auto", False, ("cpu", "float32")),
                                             ("cpu", True, ("cpu", "float32")), ("cuda", True, ("cuda", "float16"))])
def test_device_selection(req, cuda, expect):
    assert P.choose_device(req, cuda) == expect


def test_cuda_requested_without_cuda_is_actionable():
    with pytest.raises(P.CliError) as e:
        P.choose_device("cuda", False)
    assert "--device cpu" in e.value.msg


# ---- real loader + generator on a tiny random model with a real saved adapter ------------------------
def _tiny_adapter(tmp_path):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from src.tiny_model import make_model, make_tokenizer
    tok = make_tokenizer()
    base = tmp_path / "base"
    make_model(tok).save_pretrained(base)
    tok.save_pretrained(base)
    m = AutoModelForCausalLM.from_pretrained(str(base))
    pm = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    ad = tmp_path / "adapter"
    pm.save_pretrained(ad)
    return ad


def test_end_to_end_local_adapter_real_loader_and_generator(tmp_path):
    ad = _tiny_adapter(tmp_path)
    assert json.loads((ad / "adapter_config.json").read_text())["base_model_name_or_path"].endswith("base")
    inp = write(tmp_path / "in.jsonl", [{"id": "a", "input": "Order OD1 late", "output": {"intent": "x"}}, {"id": "b", "input": "hello"}])
    out, diag = tmp_path / "out.jsonl", tmp_path / "diag.jsonl"
    r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "predict.py"), "--model-dir", str(ad), "--input", str(inp),
                        "--output", str(out), "--device", "cpu", "--diagnostics", str(diag), "--batch-size", "1"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    got = read(out)
    assert [g["id"] for g in got] == ["a", "b"] and all(list(g["output"]) == list(OUTPUT_FIELDS) for g in got)
    assert "device=cpu dtype=float32" in r.stderr
    # a random tiny model cannot produce valid JSON: the documented fallback is applied and reported, never hidden
    assert {d["status"] for d in read(diag)} <= {"fallback_unparseable", "model_strict", "model_recovered"}
    assert all(d["raw_response"] is not None for d in read(diag))
