# Saathi Mart support agents (Section A)

A multi-agent system that reads a grocery customer's complaint (English or
Hinglish), checks orders and refunds over MCP, applies the refund rules and
drafts a short reply, asks a question, or abstains.

> **Status: Phases 0, 1 and 2 complete.**
> Implemented: SQLite data, knowledge base, 20 golden cases, deterministic refund
> engine, BM25 retrieval, the three MCP servers (nine tools) and the MCP client
> manager, all tested over real stdio. **Not implemented yet:** the agents, the
> LangGraph runtime, the `app.run` CLI and `make eval`. See [phase.md](phase.md).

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
| `services/db.py` | Schema and parameterized read-only access; honours `DATA_DB` and `DOCS_DIR` |
| `services/retrieval.py` | BM25 index and English/Hinglish normalization |
| `mcp_servers/` | The three MCP servers |
| `core/mcp_client.py` | MCP client manager: startup, discovery, calls, retry, shutdown |
| `scripts/golden_scenarios.py` | Fixtures and expected answers, written by hand |
| `scripts/generate_data.py` | Seeded generator for the database and case files |
| `tests/` | `test_policy.py`, `test_data.py`, `test_golden.py`, `test_alternate_data.py`, `test_retrieval.py`, `test_mcp_integration.py` (real stdio); helpers `alt_data.py`, `golden_support.py`, `fake_servers.py` |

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
