"""The exact CLI, run as a subprocess with the real MCP servers.

A tiny local OpenAI-compatible HTTP server stands in for the model (it searches the
knowledge base once and answers from the article), so these tests are deterministic
and offline. They check the command, files, schema, isolation and failure handling;
model quality is checked with live runs (README.md).
"""

import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from app.schemas import validate_result, word_count
from core.trace import EVENTS, FIELDS
from services.db import DEFAULT_DB, DEFAULT_DOCS, PROJECT_ROOT

SECRET = "sk-cli-test-secret"


def _brain(request: dict) -> dict:
    tools = {t["function"]["name"] for t in request.get("tools", [])}
    messages = request["messages"]

    def call(name, args):
        return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{len(messages)}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}]}

    if "submit_plan" in tools:
        return call("submit_plan", {"language": "english", "request_summary": "s",
                                    "delegations": [{"to": "triage_agent", "goal": "find the article", "inputs": {}}]})
    if "submit_final" in tools:
        return call("submit_final", {"status": "answered", "category": "other", "request_type": "information",
                                     "reply_draft": "Please see our help article for the details."})
    results = [m for m in messages if m["role"] == "tool"]
    if "kb_search" in tools and not results:
        text = messages[1]["content"].split("<<<MESSAGE", 1)[1].split("MESSAGE>>>", 1)[0]
        return call("kb_search", {"query": " ".join(text.split()[:8])})
    found = json.loads(results[-1]["content"]).get("results", []) if results else []
    return call("submit_findings", {"summary": "searched", "outcome": "complete", "category": "other",
                                    "request_type": "information",
                                    "supporting_article_ids": [r["article_id"] for r in found[:1]]})


class _Handler(BaseHTTPRequestHandler):
    seen_keys: list[str] = []
    seen_max_tokens: list[int] = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.seen_keys.append(self.headers.get("Authorization", ""))
        _Handler.seen_max_tokens.append(body.get("max_tokens"))
        data = json.dumps(_brain(body)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def fake_llm():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


def run_cli(input_path: Path, out: Path, **env: str) -> subprocess.CompletedProcess:
    full_env = {**os.environ, "LLM_API_KEY": SECRET, "LLM_MODEL": "fake-model", "DATA_DB": str(DEFAULT_DB),
                "DOCS_DIR": str(DEFAULT_DOCS), "PYTHONIOENCODING": "utf-8",
                "LLM_FALLBACK_MODEL": "",  # tests never inherit a fallback from a developer's .env
                **env}
    return subprocess.run([sys.executable, "-m", "app.run", "--input", str(input_path), "--output", str(out)],
                          cwd=PROJECT_ROOT, env=full_env, capture_output=True, text=True, timeout=300, encoding="utf-8")


def write_lines(path: Path, lines: list) -> Path:
    path.write_text("\n".join(l if isinstance(l, str) else json.dumps(l) for l in lines) + "\n", encoding="utf-8")
    return path


def case(case_id, text, as_of="2026-12-01T10:00:00+05:30"):
    body = {"text": text} if as_of is None else {"text": text, "as_of": as_of}
    return {"case_id": case_id, "input": body}


def read_results(out: Path) -> list[dict]:
    return [json.loads(l) for l in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()]


def test_cli_end_to_end_with_awkward_input(tmp_path, fake_llm):
    cases = write_lines(tmp_path / "cases.jsonl", [
        case("C-1", "How long do I have to report spoiled milk?"),
        "this line is not json",
        {"input": {"text": "no case id"}},
        case("C-1", "duplicate id, skipped"),
        case("C-2", "Gold membership ke fayde kya hain?", as_of=None),       # missing as_of: now
        case("C-3", "Refund window for rice?", as_of="next tuesday"),        # invalid as_of: never replaced
        case("../../escape", "What is the delivery fee policy?"),
        {"case_id": "C-5", "input": {"text": ""}},
    ])
    proc = run_cli(cases, tmp_path / "out", LLM_BASE_URL=fake_llm)
    assert proc.returncode == 0, proc.stderr
    results = read_results(tmp_path / "out")
    assert [r["case_id"] for r in results] == ["C-1", "C-2", "C-3", "../../escape", "C-5"]
    for result in results:
        validate_result(result)
        assert word_count(result["final_answer"]["reply_draft"]) <= 100
    by_id = {r["case_id"]: r for r in results}
    assert by_id["C-1"]["status"] == "answered" and by_id["C-1"]["final_answer"]["kb_article_ids"]
    assert by_id["C-2"]["status"] == "answered"
    assert by_id["C-3"]["status"] == "abstained" and by_id["C-5"]["status"] == "abstained"
    assert "skipped line 2: not JSON" in proc.stderr and "duplicate case_id 'C-1'" in proc.stderr

    traces = sorted(p.name for p in (tmp_path / "out" / "traces").iterdir())
    assert len(traces) == 5 and "C-1.jsonl" in traces
    assert all(re.fullmatch(r"[A-Za-z0-9._-]+\.jsonl", name) for name in traces)
    assert not (tmp_path / "escape.jsonl").exists() and not list(tmp_path.glob("*.jsonl"))[1:]  # nothing escaped
    for name in traces:
        lines = [json.loads(l) for l in (tmp_path / "out" / "traces" / name).read_text(encoding="utf-8").splitlines()]
        assert all(tuple(l) == FIELDS and l["event"] in EVENTS for l in lines)
        assert lines[-1]["event"] == "final" and [l["step"] for l in lines] == list(range(1, len(lines) + 1))
        assert lines[-1]["args"]["llm_requests_used"] <= 10

    written = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "out").rglob("*.jsonl"))
    assert SECRET not in written and SECRET not in proc.stderr
    assert any(SECRET in k for k in _Handler.seen_keys)  # the key was used for the model only


def test_missing_llm_settings_abstain_every_case(tmp_path):
    cases = write_lines(tmp_path / "cases.jsonl", [case("A", "hello"), case("B", "refund?")])
    proc = run_cli(cases, tmp_path / "out", LLM_BASE_URL="", LLM_MODEL="")
    assert proc.returncode == 2 and "configuration error" in proc.stderr
    results = read_results(tmp_path / "out")
    assert [(r["case_id"], r["status"]) for r in results] == [("A", "abstained"), ("B", "abstained")]
    assert sorted(p.name for p in (tmp_path / "out" / "traces").iterdir()) == ["A.jsonl", "B.jsonl"]


def test_mcp_startup_failure_abstains_every_case(tmp_path, fake_llm):
    cases = write_lines(tmp_path / "cases.jsonl", [case("A", "hello")])
    proc = run_cli(cases, tmp_path / "out", LLM_BASE_URL=fake_llm, DATA_DB=str(tmp_path / "missing.db"))
    assert proc.returncode == 2 and "DATA_DB does not exist" in proc.stderr
    assert read_results(tmp_path / "out")[0]["status"] == "abstained"
    assert not (tmp_path / "missing.db").exists()


def test_unreachable_model_fails_each_case_safely_and_the_run_continues(tmp_path):
    cases = write_lines(tmp_path / "cases.jsonl", [case("A", "hello"), case("B", "refund for order O1201?")])
    proc = run_cli(cases, tmp_path / "out", LLM_BASE_URL="http://127.0.0.1:9/v1", LLM_TIMEOUT_S="5")
    assert proc.returncode == 0
    results = read_results(tmp_path / "out")
    assert [r["status"] for r in results] == ["abstained", "abstained"]
    for case_id in ("A", "B"):
        lines = [json.loads(l) for l in (tmp_path / "out" / "traces" / f"{case_id}.jsonl").read_text().splitlines()]
        assert [l["status"] for l in lines if l["event"] == "error"][:2] == ["llm_error", "llm_error"]
        assert lines[-1]["args"]["llm_requests_used"] == 2  # one plan request and one counted retry


def test_bundled_cases_file_is_accepted(tmp_path, fake_llm):
    subset = tmp_path / "cases.jsonl"
    lines = (PROJECT_ROOT / "data" / "cases.jsonl").read_text(encoding="utf-8").splitlines()[:2]
    subset.write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = run_cli(subset, tmp_path / "out", LLM_BASE_URL=fake_llm)
    assert proc.returncode == 0
    assert [r["case_id"] for r in read_results(tmp_path / "out")] == ["G01", "G02"]


def test_output_token_limit_is_sent_and_configurable(tmp_path, fake_llm):
    cases = write_lines(tmp_path / "cases.jsonl", [case("A", "How long do I have to report spoiled milk?")])
    _Handler.seen_max_tokens.clear()
    assert run_cli(cases, tmp_path / "a", LLM_BASE_URL=fake_llm).returncode == 0
    assert set(_Handler.seen_max_tokens) == {2048}
    _Handler.seen_max_tokens.clear()
    assert run_cli(cases, tmp_path / "b", LLM_BASE_URL=fake_llm, LLM_MAX_TOKENS="700").returncode == 0
    assert set(_Handler.seen_max_tokens) == {700}


def test_invalid_output_token_limit_is_a_configuration_error(tmp_path, fake_llm):
    cases = write_lines(tmp_path / "cases.jsonl", [case("A", "hello")])
    proc = run_cli(cases, tmp_path / "out", LLM_BASE_URL=fake_llm, LLM_MAX_TOKENS="lots")
    assert proc.returncode == 2 and "LLM_MAX_TOKENS must be a whole number" in proc.stderr
    assert read_results(tmp_path / "out")[0]["status"] == "abstained"


def test_eval_command_runs_the_application_and_writes_results(tmp_path, fake_llm):
    """The live path of `python -m eval.evaluate`, against the local fake model (no paid calls)."""
    results_file = PROJECT_ROOT / "eval" / "results.json"
    real_results_before = results_file.read_bytes() if results_file.exists() else b""
    subset = tmp_path / "cases.jsonl"
    lines = (PROJECT_ROOT / "data" / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    subset.write_text("\n".join(l for l in lines if '"G16"' in l or '"G17"' in l) + "\n", encoding="utf-8")
    env = {**os.environ, "LLM_BASE_URL": fake_llm, "LLM_API_KEY": SECRET, "LLM_MODEL": "fake-model",
           "DATA_DB": str(DEFAULT_DB), "DOCS_DIR": str(DEFAULT_DOCS), "PYTHONIOENCODING": "utf-8", "LLM_FALLBACK_MODEL": ""}
    proc = subprocess.run([sys.executable, "-m", "eval.evaluate", "--cases", str(subset), "--run-dir", str(tmp_path / "run"),
                           "--results", str(tmp_path / "results.json")],
                          cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=300, encoding="utf-8")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    document = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert document["mode"] == "live_run" and document["model"] == "fake-model" and document["cases_scored"] == 20
    assert document["metrics"]["answer_accuracy"]["denominator"] == 20
    by_id = {c["case_id"]: c for c in document["cases"]}
    assert by_id["G16"]["actual_status"] == "answered" and by_id["G01"]["schema_violations"] == ["no result line"]
    assert document["llm_requests"]["max"] <= 10 and SECRET not in json.dumps(document)
    assert (results_file.read_bytes() if results_file.exists() else b"") == real_results_before  # never touched
    assert "answer_accuracy" in proc.stdout


def test_eval_command_reports_missing_configuration(tmp_path):
    env = {**os.environ, "LLM_BASE_URL": "", "LLM_MODEL": "", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run([sys.executable, "-m", "eval.evaluate", "--results", str(tmp_path / "r.json")], cwd=PROJECT_ROOT,
                          env=env, capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert proc.returncode == 2 and "configuration error" in proc.stderr and not (tmp_path / "r.json").exists()
