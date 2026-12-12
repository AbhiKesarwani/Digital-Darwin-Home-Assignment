"""Command line: python -m app.run --input cases.jsonl --output out/

Writes out/results.jsonl (one line per valid case) and out/traces/<case_id>.jsonl.

Input handling
  * A line that is not JSON, or has no usable case_id, cannot be answered and is
    reported on stderr (the result file has no line for it).
  * A record with a case_id but an invalid body (no text, invalid as_of, ...) gets an
    abstained result. A missing as_of means "now"; an invalid one is never replaced.
  * A repeated case_id is processed once (first occurrence); later copies are reported
    on stderr and skipped, so results.jsonl never holds two answers for one ID.
  * Trace file names are sanitized (app.schemas.trace_filename): an ID can never write
    outside out/traces/.
Global failures (missing LLM settings, an MCP server that will not start) do not stop
the output: every valid case gets an abstained result and a trace, and the exit code is 2.
One failing case never stops the others.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.graph import RECURSION_LIMIT, abstained_result, build_graph
from agents.worker import CaseRuntime
from app.config import ConfigError, Settings, load_settings
from app.schemas import CaseInput, InputError, parse_case, trace_filename, validate_result
from core.llm import Budget, LLMClient
from core.mcp_client import McpClientError, McpClientManager
from core.trace import Trace


@dataclass
class RunSummary:
    results: list[dict] = field(default_factory=list)
    llm_requests: dict[str, int] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)
    exit_code: int = 0


def read_cases(path: Path, summary: RunSummary) -> list[tuple[str, CaseInput | str]]:
    """(case_id, parsed case or the reason it is invalid), in file order."""
    cases: list[tuple[str, CaseInput | str]] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            summary.skipped.append(f"line {number}: not JSON ({exc.msg})")
            continue
        case_id = record.get("case_id") if isinstance(record, dict) else None
        if not isinstance(case_id, str) or not case_id.strip():
            summary.skipped.append(f"line {number}: no case_id")
            continue
        if case_id in seen:
            summary.skipped.append(f"line {number}: duplicate case_id {case_id!r} skipped")
            continue
        seen.add(case_id)
        try:
            cases.append((case_id, parse_case(record)))
        except InputError as exc:
            cases.append((case_id, str(exc)))
    return cases


async def run(input_path: Path, output_dir: Path, *, settings: Settings | None = None,
              llm: LLMClient | None = None) -> RunSummary:
    summary = RunSummary()
    cases = read_cases(input_path, summary)
    traces_dir = output_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    results_path.write_text("", encoding="utf-8")

    def emit(case_id: str, result: dict[str, Any], trace: Trace, budget: Budget | None) -> None:
        validate_result(result)
        trace.write(traces_dir / trace_filename(case_id))
        with open(results_path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        summary.results.append(result)
        summary.llm_requests[case_id] = budget.used if budget else 0

    def abstain_all(reason: str) -> None:
        for case_id, _case in cases:
            trace = Trace()
            trace.add("orchestrator", "error", args={"reason": reason}, status="failed")
            result = abstained_result(case_id, reason)
            trace.add("orchestrator", "final", args={"status": "abstained", "reason": reason, "result": result,
                                                     "llm_requests_used": 0}, status="abstained")
            emit(case_id, result, trace, None)
        summary.exit_code = 2

    try:
        settings = settings or load_settings()
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        abstain_all("the language model is not configured")
        return summary
    llm = llm or LLMClient(settings.llm_base_url, settings.llm_api_key, settings.llm_model,
                           timeout_s=settings.llm_timeout_s, max_tokens=settings.llm_max_tokens,
                           fallback_model=settings.llm_fallback_model)
    graph = build_graph()
    try:
        async with McpClientManager(settings.data_db, settings.docs_dir, call_timeout=settings.tool_timeout_s) as mcp:
            for case_id, case in cases:
                trace, budget = Trace(), Budget(settings.max_llm_calls)
                if isinstance(case, str):
                    trace.add("orchestrator", "error", args={"reason": f"invalid input: {case}"}, status="invalid_input")
                    result = abstained_result(case_id, "the request could not be read")
                    trace.add("orchestrator", "final", args={"status": "abstained", "reason": case, "result": result,
                                                             "llm_requests_used": 0}, status="abstained")
                    emit(case_id, result, trace, budget)
                    continue
                result = await _run_case(graph, case, mcp, llm, trace, budget)
                emit(case_id, result, trace, budget)
        if llm.credit_problem:
            print(f"model account problem: {llm.credit_problem}. Later cases were not sent to the model.",
                  file=sys.stderr)
    except McpClientError as exc:
        print(f"MCP startup failed: {exc}", file=sys.stderr)
        done = {r["case_id"] for r in summary.results}
        cases[:] = [(cid, c) for cid, c in cases if cid not in done]
        abstain_all("support tools are unavailable")
    return summary


async def _run_case(graph: Any, case: CaseInput, mcp: McpClientManager, llm: LLMClient, trace: Trace,
                    budget: Budget) -> dict[str, Any]:
    as_of = case.as_of.isoformat(timespec="seconds")
    rt = CaseRuntime(case.case_id, as_of, llm, budget, mcp, trace)
    state = {"case_id": case.case_id, "message": case.text, "as_of": as_of, "pending": [], "completed": [],
             "notes": [], "findings": {}, "context": {}, "evidence": [], "errors": [], "extra_rounds": 0,
             "review": None, "fatal": None, "result": None, "plan": None}
    try:
        final = await graph.ainvoke(state, config={"configurable": {"runtime": rt}, "recursion_limit": RECURSION_LIMIT})
        return final["result"]
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # isolate the case: record the defect, abstain, continue with the next case
        print(f"case {case.case_id!r} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        trace.add("orchestrator", "error", args={"reason": f"{type(exc).__name__}: {str(exc)[:300]}"}, status="failed")
        result = abstained_result(case.case_id, "an internal error occurred")
        trace.add("orchestrator", "final", args={"status": "abstained", "reason": "internal error", "result": result,
                                                 "llm_requests_used": budget.used,
                                                 "llm_requests": [vars(r) for r in budget.records]},
                  status="abstained")
        return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.run", description="Saathi Mart multi-agent support")
    parser.add_argument("--input", required=True, type=Path, help="cases.jsonl")
    parser.add_argument("--output", required=True, type=Path, help="output folder")
    args = parser.parse_args(argv)
    if not args.input.is_file():
        print(f"input file not found: {args.input}", file=sys.stderr)
        return 2
    summary = asyncio.run(run(args.input, args.output))
    for problem in summary.skipped:
        print(f"skipped {problem}", file=sys.stderr)
    counts: dict[str, int] = {}
    for result in summary.results:
        counts[result["status"]] = counts.get(result["status"], 0) + 1
    print(f"{len(summary.results)} cases: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
          + f"; LLM requests per case: {summary.llm_requests}", file=sys.stderr)
    return summary.exit_code


if __name__ == "__main__":
    sys.exit(main())
