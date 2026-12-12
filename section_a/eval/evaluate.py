"""Run the 20 golden cases through the application and score them.

    python -m eval.evaluate                       # live run (calls the paid model), then score
    python -m eval.evaluate --score-only RUN_DIR --results OUT.json   # score an existing run, no model calls

`make eval` runs the first form. Output: eval/results.json (live run) and the raw
application output in eval/run/ (results.jsonl and traces/). The application is given only
the cases file; the expected answers are read here, after the run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics import Reference, aggregate, load_jsonl, score_case  # noqa: E402
from services.db import db_path, docs_dir  # noqa: E402

DEFAULT_CASES = ROOT / "data" / "cases.jsonl"
DEFAULT_EXPECTED = ROOT / "data" / "expected.jsonl"
DEFAULT_RULES = ROOT / "eval" / "reply_rules.json"
DEFAULT_RUN_DIR = ROOT / "eval" / "run"
DEFAULT_RESULTS = ROOT / "eval" / "results.json"

DEFINITIONS = {
    "answer_accuracy": "cases with status, category, priority, refund_eligible, refund_amount_inr and reply checks all correct / all cases",
    "correct_abstained": "expected-abstained cases correctly abstained (no infrastructure failure) / expected-abstained cases",
    "sub_agent_accuracy": "cases where every expected sub-agent actually executed (planned or skipped delegations do not count) / cases with expected sub-agents",
    "tool_choice_accuracy": "cases with every expected tool called (listed alternatives accepted) and no forbidden tool called / cases with expected or forbidden tools",
    "citation_accuracy": "cases whose citations were all returned by tools in the case, exist, belong to the case's order and customer, include the required ones and an acceptable article when answered / all cases",
    "clarification_accuracy": "expected-clarification cases with right status, category, a question and no leaked data / expected-clarification cases",
}


def load_run(run_dir: Path) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    results = {}
    path = run_dir / "results.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                record = json.loads(line)
                results[record.get("case_id")] = record
    traces = {}
    from app.schemas import trace_filename

    for case_id in results:
        trace_path = run_dir / "traces" / trace_filename(case_id)
        if trace_path.is_file():
            traces[case_id] = [json.loads(l) for l in trace_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return results, traces


def score_run(run_dir: Path, cases_path: Path = DEFAULT_CASES, expected_path: Path = DEFAULT_EXPECTED,
              rules_path: Path = DEFAULT_RULES, db: Path | None = None, docs: Path | None = None) -> dict[str, Any]:
    expected = load_jsonl(expected_path)
    messages = {c["case_id"]: c["input"]["text"] for c in load_jsonl(cases_path)}
    rules = json.loads(rules_path.read_text(encoding="utf-8")) if rules_path.is_file() else {}
    results, traces = load_run(run_dir)
    ref = Reference(Path(db or db_path()), Path(docs or docs_dir()))
    scores = [score_case(e, results.get(e["case_id"]), traces.get(e["case_id"]), messages.get(e["case_id"], ""),
                         rules.get(e["case_id"], {}), ref) for e in expected]
    summary = aggregate(scores)
    summary["cases"] = [s.to_dict() for s in scores]
    summary["unexpected_result_ids"] = sorted(set(results) - {e["case_id"] for e in expected})
    return summary


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def tree_dirty() -> bool | None:
    """True if source files differ from the commit (benchmark outputs excluded)."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", ".", ":!eval/run", ":!eval/results.json",
                              ":!eval/diagnostics"], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout
        return bool(out.strip())
    except (OSError, subprocess.SubprocessError):
        return None


def _portable(path: Path) -> str:
    """Path relative to the project when inside it, so results.json holds no machine-specific path."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def write_results(summary: dict[str, Any], path: Path, *, mode: str, model: str | None, run_dir: Path) -> None:
    document = {
        "mode": mode,  # live_run: produced by this command's own application run; score_only: scored an existing run
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model, "git_commit": git_commit(), "working_tree_dirty": tree_dirty(), "run_dir": _portable(run_dir),
        "cases_scored": len(summary["cases"]),
        "definitions": DEFINITIONS,
        **summary,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def print_report(summary: dict[str, Any]) -> None:
    print("metric                      value   (numerator/denominator)")
    for name, metric in summary["metrics"].items():
        value = "n/a" if metric["value"] is None else f"{metric['value']:.3f}"
        print(f"  {name:<24} {value:>6}   ({metric['numerator']}/{metric['denominator']})")
    infra = summary["infrastructure"]
    print(f"infrastructure failures: {infra['failed_cases']} {infra['case_ids']}"
          + ("" if infra["evaluation_complete"] else "  -> evaluation is INCOMPLETE; scores include them as failures"))
    print(f"LLM requests: total {summary['llm_requests']['total']}, max per case {summary['llm_requests']['max']}, "
          f"over limit: {summary['llm_requests']['cases_over_limit']}")
    if summary["schema_violations"]:
        print("schema violations:", summary["schema_violations"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.evaluate")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--expected", type=Path, default=DEFAULT_EXPECTED)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="where the application output goes")
    parser.add_argument("--results", type=Path, default=None, help="metrics file (default eval/results.json)")
    parser.add_argument("--score-only", type=Path, default=None, metavar="RUN_DIR",
                        help="score an existing run instead of running the application (no model calls)")
    args = parser.parse_args(argv)

    if args.score_only:
        if args.results is None:
            print("--score-only needs --results: eval/results.json is reserved for live runs", file=sys.stderr)
            return 2
        summary = score_run(args.score_only, args.cases, args.expected)
        write_results(summary, args.results, mode="score_only", model=None, run_dir=args.score_only)
    else:
        from app.config import ConfigError, load_settings
        from app.run import run

        try:
            settings = load_settings()
        except ConfigError as exc:
            print(f"configuration error: {exc}", file=sys.stderr)
            return 2
        if args.run_dir.exists():
            for old in list(args.run_dir.glob("results.jsonl")) + list((args.run_dir / "traces").glob("*.jsonl")):
                old.unlink()
        asyncio.run(run(args.cases, args.run_dir, settings=settings))
        summary = score_run(args.run_dir, args.cases, args.expected, db=settings.data_db, docs=settings.docs_dir)
        write_results(summary, args.results or DEFAULT_RESULTS, mode="live_run", model=settings.llm_model,
                      run_dir=args.run_dir)
    print_report(summary)
    print(f"wrote {args.results or DEFAULT_RESULTS}")
    return 0 if summary["infrastructure"]["evaluation_complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
