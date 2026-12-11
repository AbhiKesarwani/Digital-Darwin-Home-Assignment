# Design

Status: architecture frozen at Phase 0. Phase 1 (data and rules) is implemented
and tested; everything under MCP, agents and CLI is still planned. Diagrams are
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

`as_of` is added by the runtime. `items` is `[{sku, qty}]`; `qty` may be null.

| Server | Tool | Model-supplied arguments | Returns |
| --- | --- | --- | --- |
| helpdesk_kb | `kb_search` | `query`, `top_k` | article IDs, scores, snippets |
| helpdesk_kb | `kb_get_article` | `article_id` | article text |
| crm_db | `customer_get` | `customer_id` or `name` | matching customers |
| crm_db | `orders_list` | `customer_id` | orders |
| crm_db | `order_get` | `order_id` | order and items |
| crm_db | `refunds_list` | `customer_id` or `order_id` | refund records |
| refund_policy | `check_refund_eligibility` | `order_id`, `items` | per-item eligibility and reason; whether quantity is needed |
| refund_policy | `compute_refund_amount` | `order_id`, `items` | amount and breakdown; gold wallet flag |
| refund_policy | `escalation_check` | `order_id`, `items` | escalate flag and reasons |

"Not found" is a normal result. Failures raise `ToolError` or time out.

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

## Phase 2 acceptance criteria (alternate data)

- Build a fresh BM25 index from the configured `DOCS_DIR` at startup; no index is shipped.
- Query only the configured `DATA_DB`, through `services/db.py` (read-only).
- If `DATA_DB` or `DOCS_DIR` is set but invalid, fail clearly; never fall back to bundled data.
- Accept any `KB-*.md` file without front matter or custom metadata; the article ID is the file name.
- No embeddings or vector stores.
- Integration tests replace both the database and the documents and call the MCP tools over stdio.

## Compliance map

| Requirement | Implementation | Verification | State |
| --- | --- | --- | --- |
| Four agents, JSON delegation, shared notes | `agents/` | `tests/test_runtime.py` | planned |
| Nine tools over MCP stdio | `mcp_servers/`, `core/mcp_client.py` | `tests/test_mcp.py` | planned |
| `DATA_DB`, `DOCS_DIR` | `services/db.py` (read); `app/config.py` (planned) | `tests/test_data.py` | partial |
| 500+ rows, 30+ articles (some Hinglish), exact schema | `scripts/generate_data.py`, `data/` | `tests/test_data.py` | done |
| Refund rules | `services/policy.py` | `tests/test_policy.py`, `tests/test_golden.py` | done |
| Retry, abstain, isolation, 10 calls | `core/`, `agents/` | `tests/test_runtime.py` | planned |
| CLI, output schema, traces | `app/`, `core/trace.py` | `tests/test_cli.py` | planned |
| 20 cases with expected answers | `data/cases.jsonl`, `data/expected.jsonl` | `tests/test_data.py` | done |
| `make eval`, five metrics | `eval/` | `make eval` | planned |
