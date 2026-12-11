# Saathi Mart support agents (Section A)

A multi-agent system that reads a grocery customer's complaint (English or
Hinglish), checks orders and refunds over MCP, applies the refund rules and
drafts a short reply, asks a question, or abstains.

> **Status: Phase 0 and Phase 1 complete.**
> Implemented: SQLite data, knowledge base, 20 golden cases, deterministic
> refund engine, tests. **Not implemented yet:** MCP servers, agents, LLM
> runtime, `app.run` CLI, `make eval`. See [phase.md](phase.md).

Documents: [ARCHITECTURE.md](ARCHITECTURE.md) (diagrams and invariants),
[DESIGN.md](DESIGN.md) (decisions, tool contracts, assumptions, compliance map),
[phase.md](phase.md) (verified progress).

## Responsibilities (planned)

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
| `DATA_DB` | SQLite file; empty means `data/saathi_mart.db` |
| `DOCS_DIR` | Folder of `KB-*.md` files; empty means `data/docs` |

The model must support native function calling. Check it with `make smoke-llm`.
The LLM key is never forwarded to the MCP server processes.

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
| `services/db.py` | Schema and parameterized read access; honours `DATA_DB` and `DOCS_DIR` |
| `scripts/golden_scenarios.py` | Fixtures and expected answers, written by hand |
| `scripts/generate_data.py` | Seeded generator for the database and case files |
| `tests/` | `test_policy.py` (rules and boundaries), `test_data.py` (integrity), `test_golden.py` (three-way golden check), `test_alternate_data.py` (evaluator-style data) |

The same schema is expected from evaluator-supplied databases: point
`DATA_DB` and `DOCS_DIR` at them.

## Compatibility checks

```bash
make smoke-mcp    # MCP stdio, offline
make smoke-llm    # tool-calling round trip on your model (2 requests)
```
