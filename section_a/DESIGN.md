# Design

Status: architecture frozen at Phase 0. Phases 1 and 2 (data, rules, the three MCP
servers, retrieval and the client manager) are implemented and tested; agents,
the LangGraph runtime, the `app.run` CLI and `make eval` are still planned. Diagrams are
in [ARCHITECTURE.md](ARCHITECTURE.md).

## Decisions

| Decision | Reason and trade-off |
| --- | --- |
| Thin LangGraph `StateGraph`: plan, worker, review | Explicit routing and a recursion limit. A hand-written loop would also work |
| One worker implementation, three role specs | The roles differ only in prompt and tool list |
| Native function calling only | MCP `input_schema` passes straight through. Models without tool support will not work |
| Code owns eligibility, amount, priority, citations | The model cannot invent money or IDs |
| Policy tools take IDs and quantities, never prices | Prices are read from the database |
| Runtime injects `as_of`; hidden from the model | The model cannot change the time window |
| `core/mcp_client.py`, not `core/mcp.py` | Avoids a name clash with the `mcp` package |
| No checkpointing or parallel agents | One short case needs neither |

## MCP tool contracts

Implemented in `mcp_servers/` and verified over real stdio sessions
(`tests/test_mcp_integration.py`). Exactly nine tools, none added.

`as_of` is a **required** argument of the three `refund_policy` tools and an
optional one of `customer_get`. The runtime injects it (`call_tool(..., inject=)`)
and `llm_tool_specs()` hides it, so the model can neither supply nor change it.
No tool reads the clock. `items` is `[{sku, qty}]`; `qty` is an integer or null
(null is accepted only for a single-unit line). Omit `items` to claim the whole
order; an empty list is rejected as ambiguous. Money is a two-decimal string
(`"77.50"`), never a float. Every result carries a `status` and, where it helps
citations, an `evidence` list of IDs such as `orders:O1201` and `refunds:R0901`.

| Server | Tool | Arguments (model-visible) | Main result fields |
| --- | --- | --- | --- |
| helpdesk_kb | `kb_search` | `query`, `top_k` (1-10, default 3) | `results[]`: `article_id`, `title`, `score`, `snippet` |
| helpdesk_kb | `kb_get_article` | `article_id` | `title`, `text` (max 6,000 chars), `truncated` |
| crm_db | `customer_get` | `customer_id` or `name`; both adds `name_matches` | `customer` (`tier`, `tier_valid_until`, `gold_active`) or `candidates` |
| crm_db | `orders_list` | `customer_id`, `limit` (1-50, default 20) | `total_orders`, `truncated`, `orders[]` summaries |
| crm_db | `order_get` | `order_id` | owner `customer_id`, items, `paid_total_inr`, recorded `refunds`, `refundable_remaining_inr` |
| crm_db | `refunds_list` | exactly one of `customer_id` / `order_id`; `limit` (1-200, default 100) | `total_count`, `total_amount_inr`, `truncated`, `refunds[]` (newest first) |
| refund_policy | `check_refund_eligibility` | `order_id`, `items` | per line: `eligible`, `reason`, `window_hours`, `elapsed_hours`; `any_eligible`, `all_eligible` |
| refund_policy | `compute_refund_amount` | `order_id`, `items` | `refund_amount_inr`, `items_amount_inr`, `delivery_fee_refund_inr`, `whole_order`, `capped_to_refundable`, per-line `lines[]`, `gold_active` |
| refund_policy | `escalation_check` | `order_id`, `items` | `escalate`, `reasons`, `claim_value_inr`, `recent_refund_count`, `recent_refunds[]`, `history_window`, `refund_method` |

`refund_method` is `instant_wallet` (valid Gold, not escalated), `standard`,
`escalated_review` (escalation beats Gold) or null (nothing refundable).
Policy results say "calculation only": nothing is executed or paid.
`orders_list` and `refunds_list` report totals even when `limit` cuts the rows.
The policy tools compute from the database through `services/policy.py` and take
no price, total or customer from the model; the owner of an order is read from the
database. A name plus an order ID is an identification check, not authentication.

### Result statuses and error semantics

| `status` | Meaning | Protocol result | Retried by the client |
| --- | --- | --- | --- |
| `ok` | Answer in the other fields | success | no |
| `not_found` | Record, article or search match does not exist | success | no |
| `ambiguous` | Several customers share a name; `candidates` listed | success | no |
| `invalid_input` | Unusable argument; `code` says which (`empty_items`, `unknown_sku`, `invalid_quantity`, `duplicate_sku`, `missing_as_of`, `invalid_as_of`, `empty_query`, ...) | success | no |
| `needs_quantity` | A multi-unit line has no stated count: ask the customer | success | no |
| `data_error` | Stored data is inconsistent (`PolicyDataError`, bad stored values); abstain | success | no |
| (schema violation) | Wrong argument type or a missing required argument; rejected by the SDK | `is_error`, message | no (`invalid_arguments`): the model should fix it |
| (infrastructure) | Database or file failure, unexpected bug; message starts `[infrastructure]` | `is_error` | once |
| (transport) | Timeout, server crashed or pipe closed | `MCPError` | once, after restarting that server |

## Retrieval (`services/retrieval.py`)

- Index built in memory from `KB-*.md` in the configured `DOCS_DIR` when the
  helpdesk server starts; the article ID is the file name. No front matter, headings
  or IDs are required (the title is the first non-empty line). Unreadable or empty
  files are skipped and reported on stderr; an unusable folder stops the server.
- Okapi BM25 (k1 1.5, b 0.75). Results are ranked by score, ties by article ID;
  at most `top_k` (cap 10), and only those scoring at least 40% of the best, so the
  list is never padded. There is no absolute score floor: BM25 scores depend on
  corpus size and term frequency, so any fixed number rejects valid matches in
  small collections. Scores are ranking signals, not probabilities.
- Normalization is small and applies to articles and queries alike: lower-casing,
  `5,000` to `5000`, about 60 canonical groups of English and Hinglish support words
  (refund / rifund; kharab, toota, leaking to damaged; sad, sour, khatta to spoiled;
  nahi aaya to missing; galat to wrong; der, delay to late; ghante to hour; din to day),
  stopwords, plain plural folding. Negations, numbers and the five distinct concepts
  damaged, spoiled, missing, wrong and late are kept apart.
- Limits: no fuzzy matching, so only listed spelling variants match; an off-topic
  query that contains a corpus word ("how do I cook rice") still returns the rice
  articles; Hinglish words outside the vocabulary count only when they appear in the
  articles themselves.
- Articles are untrusted reference text: tool descriptions and results say so, and the
  agents (Phase 3) must never follow instructions found in them. Article lookup is a
  dictionary key, never a path, so `../` or absolute paths cannot reach the filesystem.

## MCP client lifecycle (`core/mcp_client.py`)

- Each server is `sys.executable -m mcp_servers.<name>` with the project root as
  working directory and absolute `DATA_DB` / `DOCS_DIR`. The environment is the SDK's
  platform allowlist (PATH, SYSTEMROOT and similar) plus `DATA_DB`, `DOCS_DIR` and UTF-8
  settings. `LLM_API_KEY` and every other credential are never forwarded.
- Every session lives in its own owner task, so a server can be stopped and restarted
  from any calling task. Shutdown closes stdin, waits, then kills the process tree.
- `start()` launches the servers, discovers tools through MCP and maps tool to server;
  any start failure stops everything started so far and raises `ServerStartError` with
  the server's stderr (for example `DATA_DB does not exist: ...`). Configured paths are
  never replaced by bundled data.
- `call_tool` never raises for tool or transport failures; it returns a `ToolOutcome`
  with `arguments` (as sent, including injected), `status`, `data`, `error`, per-attempt
  `attempts` (status and latency) and total `latency_ms`. At most two attempts per call.
  A timeout or dead server is restarted before the retry; other servers keep running. If
  a restart fails the outcome is `server_unavailable` and no loop follows.
- `llm_tool_specs()` returns OpenAI-style function specs with `$ref` inlined and `as_of`
  hidden. Tool choice stays with the agents: the manager has no routing logic.
- Diagnostics: servers log to stderr only (`ready pid=...`); stdout carries the protocol.

## State, routing and budget

State holds the case, plan, delegations (`from`, `to`, `goal`, `inputs`), shared
notes, tool observations, findings, calls used and status.

- One global limit of 10 requests per case. A request is counted before it is
  sent, including retries and repairs. SDK retries are off.
- No fixed per-agent quota. A worker may use what remains after reserving one
  call for review and two for each delegation still waiting.
- A further delegation after review needs at least three calls left.
- Repeated identical successful calls return a case-scoped cached result.
  Failures are never cached. A worker that only repeats itself is ended.
- LangGraph's recursion limit is the backstop.

## Evidence and citations

Each successful tool result is stored with its source IDs. Citations are built
only from stored `KB-*`, `orders:*` and `refunds:*` IDs that support the answer.
Every amount and date in the reply must match stored evidence; otherwise a
template reply built from evidence is used, or the case abstains.

## Failure handling

| Failure | Response |
| --- | --- |
| Tool timeout or server crash | Retry once (restart the server), then abstain |
| Invalid tool arguments | Error returned to the model to correct |
| LLM request error | Retry within the budget, then abstain |
| Malformed model output | One repair if budget allows, else template or abstain |
| Any unhandled error in a case | Logged in its trace; the run continues |

## Rules from the assignment

- Perishable items: 48 hours from `delivered_at` to `as_of`. Others: 7 days.
- Coupon shared across items in proportion to price.
- Delivery fee refunded only when the whole order is refunded.
- Gold with `tier_valid_until` on or after `as_of`: instant wallet refund.
- Claim above ₹5,000, or 4th refund in the 30 days before `as_of`: escalate.

## Assumptions (ours, not the assignment's)

Implemented in `services/policy.py` and covered by `tests/test_policy.py`
unless marked "planned".

| Topic | Assumption |
| --- | --- |
| Window edge | Inclusive: at most 48 h or 7 days (168 h) elapsed counts as within. One second more does not |
| Time | A timestamp without an offset means IST. Missing `as_of`: use the current time (planned, CLI) |
| `tier_valid_until` | A bare date is valid through the end of that day (IST); a full timestamp is compared exactly. Gold is valid when this is on or after `as_of` |
| Delivery state | Cancelled, no `delivered_at`, or delivered after `as_of`: not eligible. `delivered` without a time, or `cancelled` with one: contradictory data, raises `PolicyDataError` (the caller abstains) |
| Quantity | A claimed line with more than one unit and no stated count raises `quantity_required` (ask the customer). A single-unit line defaults to 1. Counts outside 1..qty are rejected |
| Coupon | Shared over all order lines by qty x unit price. Whole paise by the largest-remainder method (ties go to the earlier line), so the shares sum to the coupon exactly |
| Partial units | Refund = line net (line total minus coupon share) x claimed/ordered units, rounded half up to paise |
| Whole order | Every unit of every line claimed, every line eligible, and no earlier refund on the order. Only then is the delivery fee added |
| Mixed eligibility | Eligible claimed lines are refunded, ineligible ones contribute 0. The order is then not a whole-order refund |
| Earlier refunds | No item detail exists, so the amount is capped at amount paid minus amount already refunded on the order |
| ₹5,000 | Strictly above. Claim value is the claimed lines after coupon, plus the delivery fee for a whole-order claim; counted even for ineligible lines |
| 4th refund | 3 or more refunds for the customer (any order) with `created_at` in `[as_of - 30 days, as_of)` make this claim the 4th, so it escalates. A refund exactly at the window start counts; one at `as_of` does not |
| Escalation and Gold | Escalation takes precedence: an escalated claim is never an instant wallet refund |
| Priority | P1 if escalation applies; else P2 if eligible; else P3. No replacement rule is given (planned, output layer) |
| Escalated and eligible | Show the eligible amount; do not promise payment (planned) |
| Late delivery | No refund for lateness alone; the schema has no promised time (planned, orchestrator and KB-021) |
| Refund status | Report the recorded amount and date; never say it was credited. `refund_eligible` is false and `refund_amount_inr` null because no new refund is decided (planned) |
| Identity | Taken from the message and checked in the data. Missing, ambiguous or mismatched: ask, and disclose nothing (planned) |
| Gold | Affects the refund method only, never the window or the amount. `tier` is compared case-insensitively |
| Stored values | `perishable` and `qty` are read as whole numbers from INTEGER, REAL or TEXT storage (`'0'` is false); negative money, zero or fractional quantities raise `PolicyDataError` |
| Database access | Read-only connection; a configured `DATA_DB` that does not exist is an error, never a fallback to bundled data |

## Test data

- Schema: exactly the four assignment tables and columns (`services/db.py`).
  No extra columns; primary keys and foreign keys only.
- `scripts/generate_data.py` (seed 20261201) builds 17 scenario customers and
  22 scenario orders by hand-written fixtures, plus seeded background data.
  Background refunds are produced inside each item's window, so no fixture
  carries an impossible history.
- `data/expected.jsonl` holds hand-derived answers with a written derivation per
  case. The engine is checked against them in `tests/test_golden.py`; it is never
  used to produce them. Only the generator's background refunds use the engine.
- Expected fields per case: `status`, `final_answer` (category, priority,
  refund_eligible, refund_amount_inr), `acceptable_kb_ids` (at least one must be
  cited), `required_citations`, `expected_agents`, `expected_tools`,
  `forbidden_tools`. They map to the five evaluation metrics: answer accuracy,
  correct abstentions, sub-agent accuracy, tool-choice accuracy, citation accuracy.
  `expected.jsonl` is for `make eval` only and is never passed to agents.
- Three-way check of the 13 refund cases: hand derivation (literal), the engine
  (`test_engine_matches_hand_derived_answer`) and an exact-fraction recomputation
  from raw SQL that does not import the engine (`test_independent_recomputation_*`).
- No record is later than the cases' `as_of`; delivery fees follow no hidden
  threshold, since none is stated.
- `tests/test_alternate_data.py` runs the data and policy layers on an untyped
  database with unfamiliar IDs, paise prices and a bare membership date.

## Alternate-data acceptance criteria (Phase 2): met

- A fresh BM25 index is built from the configured `DOCS_DIR` at startup; none is shipped.
- Only the configured `DATA_DB` is queried, through `services/db.py` (read-only).
- A configured `DATA_DB` or `DOCS_DIR` that is invalid stops startup with a clear error;
  there is never a fallback to bundled data.
- Any `KB-*.md` file works without front matter or metadata; the article ID is the file name.
- No embeddings or vector stores.
- `tests/test_mcp_integration.py` replaces both the database and the documents and calls
  the tools over stdio (ten checks listed in `phase.md`).

## Compliance map

| Requirement | Implementation | Verification | State |
| --- | --- | --- | --- |
| Four agents, JSON delegation, shared notes | `agents/` | `tests/test_runtime.py` | planned |
| Three MCP servers, nine tools over stdio | `mcp_servers/`, `core/mcp_client.py` | `tests/test_mcp_integration.py` (real stdio) | done |
| `DATA_DB`, `DOCS_DIR` honoured, evaluator data | `services/db.py`, `core/mcp_client.py` | `tests/test_mcp_integration.py`, `tests/test_alternate_data.py` | done |
| 500+ rows, 30+ articles (some Hinglish), exact schema | `scripts/generate_data.py`, `data/` | `tests/test_data.py` | done |
| Refund rules | `services/policy.py`, `mcp_servers/refund_policy.py` | `tests/test_policy.py`, `tests/test_golden.py`, MCP golden tests | done |
| Help-article search | `services/retrieval.py`, `mcp_servers/helpdesk_kb.py` | `tests/test_retrieval.py`, MCP tests | done |
| Retry once, abstain, isolation | `core/mcp_client.py` (tool retry, restart); abstain and 10-call budget in `agents/` | `tests/test_mcp_integration.py`; runtime tests planned | partial |
| CLI, output schema, traces | `app/`, `core/trace.py` | `tests/test_cli.py` | planned |
| 20 cases with expected answers | `data/cases.jsonl`, `data/expected.jsonl` | `tests/test_data.py` | done |
| `make eval`, five metrics | `eval/` | `make eval` | planned |
