# Saathi Mart support agents (Section A)

A multi-agent system that reads a grocery customer's complaint (English or
Hinglish), checks orders and refunds over MCP, applies the refund rules and
drafts a short reply, asks a question, or abstains.

> **Status: Phases 0-3 implemented.** The multi-agent application runs end to end:
> orchestrator and three sub-agents on a LangGraph graph, the three MCP servers (nine
> tools), deterministic refund rules, per-case traces, and the evaluation scorer (`eval/`).
> **Not run yet:** the paid 20-case evaluation, so there is no `eval/results.json` yet.
> See [phase.md](phase.md) for verified results.

Documents: [ARCHITECTURE.md](ARCHITECTURE.md) (diagrams and invariants),
[DESIGN.md](DESIGN.md) (decisions, tool contracts, assumptions, compliance map),
[phase.md](phase.md) (verified progress).

## Responsibilities

| Component | Role | Tools |
| --- | --- | --- |
| orchestrator | Plans, delegates, reviews findings, writes the reply | none |
| triage_agent | Category and urgency of the complaint | `kb_search`, `kb_get_article` |
| account_agent | Identifies customer and order; reads refunds | `customer_get`, `orders_list`, `order_get`, `refunds_list` |
| policy_agent | Eligibility, amount, escalation, supporting article | `check_refund_eligibility`, `compute_refund_amount`, `escalation_check`, `kb_search`, `kb_get_article` |

## Setup

Python 3.11.

```bash
python3.11 -m venv .venv311 && source .venv311/bin/activate   # Windows: .venv311\Scripts\activate
make install              # inside the venv; never the Anaconda base interpreter
cp .env.example .env      # then fill in the values
```

| Variable | Meaning |
| --- | --- |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | Any OpenAI-compatible service, including Ollama |
| `LLM_MAX_TOKENS` | Optional. Output-token limit per model request, 256 to 16384; empty means 2048. Invalid values stop the run with a configuration error. Keep it low on pay-per-token providers: OpenRouter reserves credit for the full limit and answers HTTP 402 if the account cannot cover it |
| `DATA_DB` | SQLite file; empty means `data/saathi_mart.db` |
| `DOCS_DIR` | Folder of `KB-*.md` files; empty means `data/docs` |

The model must support native function calling. Check it with `make smoke-llm`.
The LLM key is never forwarded to the MCP server processes.

## Run it

```bash
python -m app.run --input data/cases.jsonl --output out/
```

Input lines: `{"case_id": "...", "input": {"text": "...", "as_of": "2026-12-01T10:00:00+05:30"}}`.
Output: `out/results.jsonl` (one line per case: `case_id`, `status`, `final_answer`, `citations`)
and `out/traces/<case_id>.jsonl` (`step`, `agent`, `event`, `tool`, `args`, `status`, `latency_ms`).

* `as_of` is resolved once per case; only a missing `as_of` means "now". An invalid one is not
  replaced: that case is abstained.
* A line that is not JSON or has no `case_id` is reported on stderr and skipped; a repeated
  `case_id` is answered once; unsafe IDs get a sanitized trace file name inside `out/traces/`.
* Each case may use at most 10 model requests. One failing case never stops the run. If the model
  settings are missing or an MCP server cannot start, every case is written as abstained (exit code 2).
* Settings come from the environment, then `.env` (never overriding the environment).
  `LLM_TIMEOUT_S` (default 60) bounds each model request.
* A reply cut off by `LLM_MAX_TOKENS` is never used (even if its JSON happens to parse); it gets one counted retry with a request to be shorter. HTTP 402 is not retried: that case abstains, and the remaining cases are written as abstained without sending more requests (stderr says why).

Example: a real result from the development model (`openai/gpt-4o-mini` via OpenRouter),
case G01 of `data/cases.jsonl`:

```json
{"case_id": "G01", "status": "answered", "final_answer": {"category": "damaged_item", "priority": "P2",
 "refund_eligible": true, "refund_amount_inr": 77.5, "kb_article_ids": ["KB-007", "KB-001"],
 "reply_draft": "Your refund request for the leaking paneer from order O1201 is approved for 77.50 INR. The refund will be processed using the standard method. Thank you for your understanding!"},
 "citations": ["orders:O1201", "KB-007", "KB-001"]}
```

Excerpt of its trace (`args` shortened here; 26 lines, 9 model requests). Every tool below was
chosen by the model; `as_of` was added by the runtime:

```json
{"step": 1, "agent": "orchestrator", "event": "plan", "tool": null, "args": {"language": "english", "delegations": ["..."], "llm_requests_used": 1}, "status": "ok", "latency_ms": 3868.6}
{"step": 2, "agent": "orchestrator", "event": "delegate", "tool": null, "args": {"from": "orchestrator", "to": "triage_agent", "goal": "Categorize the request and find a relevant help article.", "inputs": {}}, "status": "ok", "latency_ms": 0.0}
{"step": 3, "agent": "triage_agent", "event": "tool_call", "tool": "kb_search", "args": {"query": "leaking sour paneer refund"}, "status": "sent", "latency_ms": 0.0}
{"step": 4, "agent": "triage_agent", "event": "tool_result", "tool": "kb_search", "args": {"attempt": 1, "result_status": "ok", "error": null}, "status": "ok", "latency_ms": 43.4}
{"step": 13, "agent": "account_agent", "event": "tool_call", "tool": "order_get", "args": {"order_id": "O1201"}, "status": "sent", "latency_ms": 0.0}
{"step": 15, "agent": "account_agent", "event": "tool_call", "tool": "customer_get", "args": {"name": "Meera Kulkarni", "as_of": "2026-12-01T10:00:00+05:30"}, "status": "sent", "latency_ms": 0.0}
{"step": 21, "agent": "policy_agent", "event": "tool_call", "tool": "compute_refund_amount", "args": {"order_id": "O1201", "items": [{"sku": "PANEER-200", "qty": null}], "as_of": "2026-12-01T10:00:00+05:30"}, "status": "sent", "latency_ms": 0.0}
{"step": 25, "agent": "policy_agent", "event": "delegate", "tool": null, "args": {"from": "policy_agent", "to": "orchestrator", "goal": "report findings", "inputs": {"decision": "eligible", "...": "..."}}, "status": "ok", "latency_ms": 4334.6}
{"step": 26, "agent": "orchestrator", "event": "final", "tool": null, "args": {"status": "answered", "llm_requests_used": 9, "llm_requests": ["..."]}, "status": "answered", "latency_ms": 0.0}
```

To try unfamiliar data end to end:

```bash
python scripts/alt_demo.py alt_demo
DATA_DB=alt_demo/evaluator.sqlite DOCS_DIR=alt_demo/docs python -m app.run --input alt_demo/cases.jsonl --output alt_demo/out
```

## Evaluate

```bash
make eval                                  # same as the next line
python -m eval.evaluate                    # Windows or anywhere without make
```

This **calls the configured model** for all 20 golden cases (about 9-10 requests each), writes the
application output to `eval/run/` and the scores to `eval/results.json`. Scoring uses `data/expected.jsonl`
only after the run. Without any model call you can score an existing run:

```bash
python -m eval.evaluate --score-only eval/run --results scored.json
```

`results.json` has the five assignment metrics (`answer_accuracy`, `correct_abstained`, `sub_agent_accuracy`,
`tool_choice_accuracy`, `citation_accuracy`) as `{value, numerator, denominator}`, plus `clarification_accuracy`,
per-case outcomes with failure reasons, LLM request counts, latency, schema violations and a separate
`infrastructure` section. Infrastructure failures (for example HTTP 402) count as failures, are never credited as
correct abstentions, and make the run `evaluation_complete: false`. Exact definitions: [DESIGN.md](DESIGN.md).

## Data and rules (Phase 1)

```bash
make data    # python scripts/generate_data.py: rebuilds the database and golden case files
make test    # python -m pytest tests/ -q
```

| Path | Content |
| --- | --- |
| `data/saathi_mart.db` | SQLite file in the assignment's exact schema (committed; seed 20261201) |
| `data/docs/KB-001.md` .. `KB-037.md` | 37 help articles: 25 English, 12 Hinglish |
| `data/cases.jsonl` | 20 golden inputs, in the assignment's input format |
| `data/expected.jsonl` | Hand-derived expected answers, with a derivation for each. Never read by the application |
| `services/policy.py` | Deterministic refund engine (Decimal, no I/O) |
| `services/db.py` | Schema and parameterized read-only access; honours `DATA_DB` and `DOCS_DIR` |
| `services/retrieval.py` | BM25 index and English/Hinglish normalization |
| `mcp_servers/` | The three MCP servers |
| `core/mcp_client.py` | MCP client manager: startup, discovery, calls, retry, shutdown |
| `core/llm.py`, `core/trace.py` | Model client with the per-case budget; JSONL traces |
| `agents/` | `graph.py` (LangGraph), `worker.py` (shared worker loop), `roles.py` (prompts, tool allowlists), `evidence.py` and `finalize.py` (deterministic validation), `replies.py` (templates) |
| `app/` | `run.py` (CLI), `config.py`, `schemas.py` (input checks, exact output schema) |
| `eval/` | `evaluate.py` (the command), `metrics.py` (deterministic scoring), `reply_rules.json` (reply checks per golden case) |
| `scripts/golden_scenarios.py` | Fixtures and expected answers, written by hand |
| `scripts/generate_data.py` | Seeded generator for the database and case files |
| `tests/` | `test_policy.py`, `test_data.py`, `test_golden.py`, `test_alternate_data.py`, `test_retrieval.py`, `test_mcp_integration.py` (real stdio), `test_runtime.py` (scripted model + real MCP), `test_cli.py` (the CLI as a subprocess), `test_llm_limits.py`, `test_eval.py` (metrics on controlled fixtures); helpers `alt_data.py`, `golden_support.py`, `fake_servers.py`, `llm_script.py` |

The same schema is expected from evaluator-supplied databases: point
`DATA_DB` and `DOCS_DIR` at them.

## Using your own data

The application reads only the files you point it at:

```bash
export DATA_DB=/path/to/your.sqlite     # assignment schema: customers, orders, order_items, refunds
export DOCS_DIR=/path/to/your/articles  # KB-001.md, KB-002.md, ... (no metadata needed)
```

* Each run builds a fresh BM25 index from `DOCS_DIR`; nothing is cached or shipped.
* If either variable is set to a path that does not exist (or `DOCS_DIR` holds no
  `KB-*.md` file), startup fails with a clear message. It never falls back to the
  bundled data. Leave them empty to use `data/saathi_mart.db` and `data/docs`.
* The database is opened read-only and is never created or modified.

## MCP servers (Phase 2)

Three stdio servers, started by `core/mcp_client.py` with the current interpreter
(you do not run them by hand):

| Module | Tools |
| --- | --- |
| `mcp_servers.helpdesk_kb` | `kb_search`, `kb_get_article` |
| `mcp_servers.crm_db` | `customer_get`, `orders_list`, `order_get`, `refunds_list` |
| `mcp_servers.refund_policy` | `check_refund_eligibility`, `compute_refund_amount`, `escalation_check` |

```bash
make test-mcp    # real stdio integration tests (about a minute)
make test        # the whole suite
```

Contracts, error statuses and retry rules are in [DESIGN.md](DESIGN.md).

## Compatibility checks

```bash
make smoke-mcp    # MCP stdio, offline
make smoke-llm    # tool-calling round trip on your model (2 requests)
```
