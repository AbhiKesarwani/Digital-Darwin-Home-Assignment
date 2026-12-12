# Progress tracker

Deadline: 12 Dec 2026, 22:00 IST. Target submission: 18:00 IST.
Status values: NOT STARTED, IN PROGRESS, BLOCKED, COMPLETE.
Do not start the next phase without approval.

## Phase 0: Foundation. COMPLETE

- [x] Re-read Section A and record assumptions (DESIGN.md)
- [x] Documentation skeleton and phase.md (README, ARCHITECTURE, DESIGN, phase)
- [x] Mermaid diagrams parse (both diagrams in ARCHITECTURE.md, checked with the mermaid 11 parser)
- [x] Python 3.11 and pinned dependencies install cleanly
- [x] MCP stdio smoke test
- [x] OpenRouter native tool-calling smoke test
- [ ] Place `section_a/` in the Git repository beside `section_b/` (directory is in the working tree; still untracked, nothing committed. Not an acceptance criterion; commit when approved)

Acceptance: both smoke tests pass; pins install on 3.11; diagrams parse. All met.
Verify: `make install && make smoke-mcp && make smoke-llm`

Environment (11 Dec, local Windows). The shell's default `python` is Anaconda base 3.12.7 and
must not be used. The project environment is `.venv311`:
- Interpreter: `section_a\.venv311\Scripts\python.exe`, Python 3.11.15 (uv-managed 3.11 base).
- Created with `python -m venv`, then `.venv311\Scripts\python -m pip install -r requirements.txt`
  using the explicit interpreter. `requirements.txt` unchanged. Global Anaconda untouched.
- VS Code: `.vscode/settings.json` points the interpreter at `.venv311`. `.gitignore` excludes
  `.venv311/` and `.env`.
- The earlier `.venv` (also 3.11.15) was removed to leave one environment.

Results, all run with `.venv311\Scripts\python`:
- `python -m pip check`: "No broken requirements found."
- `python -m pytest tests -q`: 84 passed (at Phase 0 close; 114 after Phase 1A).
- `python scripts/smoke_test.py mcp`: PASS (child process receives only `DATA_DB` and `DOCS_DIR`).
- `python scripts/smoke_test.py llm`: PASS, `openai/gpt-4o-mini` via OpenRouter made a native tool
  call and used its result (2 requests). The key was not printed.
- Smoke-test corrections: rejects any reply that is not exactly one tool call; SDK retries are off.

## Phase 1: Data and rules. COMPLETE

- [x] Exact SQLite schema and seeded generator
- [x] 30+ articles, some Hinglish
- [x] 20 cases with expected answers derived by hand from the rules
- [x] Refund engine and boundary tests

Acceptance: 500+ rows; integrity checks and policy tests pass; same seed gives same data.
Verify: `python scripts/generate_data.py && python -m pytest tests/ -q`

Results (11 Dec, Python 3.11.15, `.venv311`):
- `python scripts/generate_data.py` (as first built): `customers=100 orders=250 order_items=754 refunds=107 total=1211`.
  Superseded by the Phase 1A regeneration below.
  Running it twice (to a second folder) gave a byte-identical `saathi_mart.db`.
- Knowledge base: 37 articles `KB-001.md`..`KB-037.md`; 25 English (001-025) and 12 Hinglish (026-037).
- Golden cases: 20 in `data/cases.jsonl` and `data/expected.jsonl`: 17 answered, 1 abstained
  (G15, unknown order), 2 needs_clarification (G18 no identity [changed in Phase 1A to an identity mismatch], G19 unstated quantity). Refund
  method: 7 standard, 2 instant wallet, 2 escalated, 9 no refund decision or none due.
- `python -m pytest tests/ -q`: 84 passed (`test_policy.py` 45, `test_data.py` 19, `test_golden.py` 20, parametrised cases counted). At Phase 1 close; see Phase 1A for current counts.
- Mutation check (temporary, reverted): changing the 48 h/7 d edge to exclusive, `>` to `>=` on the
  ₹5,000 limit, `>=` to `>` on the 3-refund limit, the history window start to exclusive, and Gold
  expiry to exclusive each made tests fail.

Files created: `services/{__init__,policy,db}.py`, `scripts/{generate_data,golden_scenarios}.py`,
`tests/test_{policy,data,golden}.py`, `data/saathi_mart.db`, `data/cases.jsonl`, `data/expected.jsonl`,
`data/docs/KB-001..037.md`, `pytest.ini`. Modified: `README.md`, `DESIGN.md`, `ARCHITECTURE.md`,
`Makefile`, `scripts/smoke_test.py`, `phase.md`.

Assumptions and corrections: see DESIGN.md "Assumptions". Notable: coupon rounding uses the
largest-remainder method (so shares sum to the coupon), a bare-date `tier_valid_until` is valid
through the end of that day, and a refund exactly at the 30-day window start counts. The earlier
DESIGN text "paise rounded half up" for the coupon was replaced by this.

Remaining blockers for Phase 1: none. Not covered here: the MCP tools that will call the engine,
agent behaviour, and `make eval`.

## Phase 1A: Quality gate. COMPLETE

Baseline: commit `24e2404` (Phase 0 and Phase 1), made before the audit. No secrets in it
(`git grep` for key patterns: none); `.env`, `.venv311/` and caches are ignored.

Defects found and fixed:
- [x] `.env.example` was missing from disk and from the baseline commit, while README says to copy it. Restored (empty values).
- [x] One background refund was dated 2026-12-02, after the cases' `as_of`. Refunds now stop 1 h before `as_of`; `test_history_is_chronological` added.
- [x] Background delivery fees implied an unstated free-delivery threshold (fee 0 iff subtotal >= 499) that four scenario orders contradicted. Fees no longer follow a threshold; `test_no_hidden_free_delivery_threshold` added.
- [x] Engine: a partial-line breakdown could break `gross - coupon_share = net` by 1 paisa. The share is now derived from net; regression test added.
- [x] Engine: coupon truncated to paise instead of rounded; negative money and zero or non-integer quantities were not rejected; a naive `delivered_at` raised `TypeError`; `tier` was compared case-sensitively. All fixed, with regression tests.
- [x] DB layer: `bool('0')` read a TEXT `'0'` perishable flag as True, and a REAL quantity broke Decimal arithmetic. Both matter for evaluator databases. Strict whole-number conversion added; the connection is now read-only.
- [x] KB-023 stated an unsupported rule ("not processed" for cancelled orders); rewritten. KB-026 title had "(Hinglish)" meta-text; fixed.
- [x] Golden coverage gap: no ambiguous-identity case. G18 (no identifiers) became a mismatch: a sender who is not in the data quotes another customer's order, so needs_clarification and nothing disclosed. Still exactly 20 cases.

Golden audit: all 20 cases re-checked against the regenerated database. Scenario fixtures are
seed-independent and unchanged, and no expected answer was changed apart from the G18 rewrite.
The 13 refund cases agree three ways (hand derivation, engine, exact-fraction SQL recomputation
without the engine). G14-G20 are checked by reference tests (record exists or not, owner mismatch,
quantity required).

Verification (`.venv311\Scripts\python`, Python 3.11.15):
- `python scripts/generate_data.py`: `seed=20261201 customers=100 orders=250 order_items=749 refunds=107 total=1206 cases=20`.
  `order_items` moved from 754 to 749 because the fee change shifts the seeded sequence.
- Two builds with the same seed are identical and match the committed database (`test_same_seed_*`).
- Articles: 37 (25 English, 12 Hinglish). Cases: 20 (17 answered, 1 abstained, 2 needs_clarification).
- `python -m pytest tests -q`: 114 passed (`test_policy.py` 54, `test_data.py` 21, `test_golden.py` 33, `test_alternate_data.py` 6).
- `python -m pip check`: no broken requirements.

Alternate data: `tests/test_alternate_data.py` points `DATA_DB` and `DOCS_DIR` at a temporary
untyped database (IDs `U-42`, `ZX-9001`, `RF-1`, paise prices, TEXT flags, REAL quantity, a timestamp
without offset, a bare membership date) and a one-file docs folder. Reads, eligibility, coupon split,
cap after an earlier refund, Gold method and cancelled status all match hand values. A missing
configured database raises and is not created. No source change is needed to swap data.

Remaining assumptions (documented in DESIGN.md, not settled by the assignment): inclusive window
edges; bare-date `tier_valid_until` valid through that day; refund-status answers carry a null
`refund_amount_inr`; lateness alone is not refundable; identity mismatch asks rather than answers.

Blockers: none.

## Phase 2: MCP and retrieval. COMPLETE (committed by you as `9b25dbf`)

Phase 1A baseline: your commit `c47dddd` (on top of `24e2404`) already contained the audit changes, so no
extra commit was made.

- [x] Three servers, nine tools (`mcp_servers/helpdesk_kb.py`, `crm_db.py`, `refund_policy.py`, shared `_common.py`)
- [x] Client lifecycle, discovery, timeout and retry (`core/mcp_client.py`)
- [x] Alternate `DATA_DB` / `DOCS_DIR` honoured
- [x] Fresh BM25 index built from the configured `DOCS_DIR` at startup; no embeddings or vector stores (`services/retrieval.py`)
- [x] Only the configured `DATA_DB` is queried (read-only); invalid configured paths fail clearly, never fall back to bundled data
- [x] Documents without front matter or metadata are supported (ID = file name)
- [x] Integration tests replace both the database and the documents, over real stdio

Acceptance: all nine tools called over real stdio; error, timeout and alternate-data tests pass.
Verify: `.venv311\Scripts\python -m pytest tests -q` (or `make test-mcp` for the MCP and retrieval parts)

Discovered tools (exactly nine, by real `tools/list` on each server):
`helpdesk_kb`: kb_search, kb_get_article. `crm_db`: customer_get, orders_list, order_get, refunds_list.
`refund_policy`: check_refund_eligibility, compute_refund_amount, escalation_check. Argument contracts: DESIGN.md.

Results (11 Dec, `.venv311`, Python 3.11.15, Windows):
- `python -m pytest tests -q`: **244 passed, 0 failed** in about 50 s
  (`test_policy` 54, `test_data` 21, `test_golden` 33, `test_alternate_data` 6, `test_retrieval` 54,
  `test_mcp_integration` 76). The previous 114 tests are unchanged and still pass. `pip check`: clean.
- MCP integration (76 tests, no mocks; every call crosses a stdio subprocess): discovery and schemas; every tool on the
  bundled data; all 13 golden refund cases reproduced through the three policy tools (amount, eligibility, escalation,
  method); exact 48 h / 5000 / 4th-refund boundaries; 21 expected-failure statuses; schema violations; unknown tool;
  hostile article IDs (`../`, absolute, NUL); stdout reserved for the protocol.
- Alternate-data evidence (`tests/alt_data.py`: IDs `U-42`, `ZX-9001`, `RF-1`, SKUs `veg-77`, articles `KB-901`, `KB-A07`;
  untyped columns; hand-calculated values): customer, orders, order and refund reads; eligibility from its own timestamps
  (17.50 h); amounts from its own prices and coupon (59.99 for 2 of 3 units; whole order capped to 494.50 after an earlier
  refund); escalation by its own claim amount (5200.00) and its own history (3 refunds counted, the 4th a minute outside the
  window excluded); inconsistent rows return `data_error`; bundled-only IDs (`C001`, `O1201`, `KB-007`, bundled search terms)
  are never returned; restarting with a second document folder rebuilds the index (`quasar` found, then gone; `nebula` appears);
  no file is written into the folders; bundled database SHA-256 unchanged after the run.
- Invalid configured paths: missing database, and missing / empty / article-free / not-a-folder `DOCS_DIR`, raise
  `ServerStartError` naming the server and the cause; the same through `DATA_DB` / `DOCS_DIR` environment variables. A missing
  database file is not created.
- Failure handling (real misbehaving servers, `tests/fake_servers.py`): infrastructure error retried once then succeeds;
  persistent failure stops at exactly 2 server-side calls; `max_attempts=1` disables retry; normal results and schema errors
  are not retried; a hung call times out, the server is restarted and the retry succeeds (process id changes); two timeouts
  in a row stop at two attempts; a killed server is restarted and succeeds on the retry while the other server keeps the
  same process id; a server whose restart fails gives `server_unavailable` for that server only.
- Cleanup: all server process ids are dead after normal exit, after an exception inside the `async with`, after a failed
  startup (the server that did start is stopped) and after restarts; closing twice is harmless; a scan of running processes
  afterwards found no `mcp_servers` or fake-server python processes.
- Credentials: with `LLM_API_KEY`, `OPENROUTER_API_KEY` and a `*_TOKEN` set in the parent, a server's environment contains none
  of them; paths it receives are absolute.
- Mutation checks (temporary, reverted): forwarding the whole environment, retrying schema errors, and skipping the restart
  after a timeout each made a test fail. (One mutation initially survived because it changed a backstop branch rather than
  the real `MCPError` timeout path; re-run on the right line it was caught.)

Retrieval (`tests/test_retrieval.py`, 34 independently written queries: 15 English, 12 Hinglish, 7 spelling and case
variants; any legitimately relevant article counts): relevant article in the top 3 for **34/34**, at rank 1 for **33/34**.
The one query not at rank 1: "how long do I have to return fresh vegetables" returned the overview KB-001 first, then
KB-025 (storing perishables) and KB-004 (which items are perishable, an accepted answer) at rank 3. The window articles
KB-002 and KB-027 were not in its top 3, so this query passes on the weakest accepted match. Off-topic queries without corpus words ("weather forecast for pune tomorrow", "who won the cricket match", "best laptop
under fifty thousand") return nothing; empty and filler-only queries are rejected. Known limitation, tested and documented:
an off-topic query containing a corpus word ("how do I cook rice") still matches the rice articles; there is no fuzzy
matching, so only the listed spelling variants match. The vocabulary was written from general grocery-support language, not
from the 20 golden messages.

Defects found while building, and corrections:
- Retrieval: an absolute score floor returned nothing for the one-word query "refund" (in 36 of 37 articles) and could not
  match a unique word in a one-article folder. Removed; the relative cutoff alone decides. A stray common word ("under")
  matched two articles for an off-topic query; added a few function words to the stopwords.
- Policy engine: `recent_refunds()` split out of `count_recent_refunds()` so the escalation tool can list the refunds it counted.
- Tool descriptions mentioned the hidden `as_of`; reworded to "the time of the request". The schema argument is hidden by
  `llm_tool_specs()`, verified.
- My own test mistakes, fixed: a helper that overrode the alternate `as_of`; line order assumed instead of SKU order; one query
  that legitimately matched an alternate article; weak boolean precedence in one assertion.
- No defect was found in the frozen dataset, golden answers or policy engine; none was changed.

Important decisions: expected outcomes (not found, ambiguous, invalid input, needs quantity, data error) are successful
responses with a `status`, never retried; only infrastructure failures and transport failures are retried, once.
`as_of` is a required schema argument injected by the runtime. Money is a string. A server whose configuration is invalid
refuses to start rather than start empty.

Limitations and blockers: none blocking. Windows is the only platform exercised; POSIX paths are written but not run here.
Servers load articles once at startup (no file watching, as specified). Names match exactly (case and spacing folded); no fuzzy
name search. The LLM has not yet been given the tool specs: that is Phase 3.

## Phase 3: Agents and CLI. COMPLETE (live verification finished in Phase 4B; pending your review)

Baseline: Phase 2 was already committed by you as `9b25dbf`; no extra commit was made. Phase 3 is uncommitted.

- [x] Typed LangGraph state and graph: plan -> worker (repeat) -> review -> [one extra round] -> finalize (`agents/graph.py`)
- [x] One worker runtime for triage_agent, account_agent, policy_agent; role specs with tool allowlists from live MCP schemas (`agents/worker.py`, `agents/roles.py`)
- [x] Model-driven plan, delegations and tool selection; native function calling, several calls per response
- [x] Delegations as JSON {from, to, goal, inputs}; findings returned the same way; shared notes
- [x] 10-request budget counted before sending, failures/repairs/retries included, SDK retries off (`core/llm.py`)
- [x] Evidence registry, identity verification from evidence, deterministic money/priority/citation fields, reply validation and templates (`agents/evidence.py`, `agents/finalize.py`, `agents/replies.py`)
- [x] Clarification and abstention; tool failure after retry abstains; model failure after retry abstains
- [x] CLI `python -m app.run --input ... --output ...`, input validation, safe trace names, exact output schema (`app/`)
- [x] Per-case JSONL traces with the assignment's fields and six events only (`core/trace.py`)
- [x] Tests: runtime (scripted model + real MCP) and CLI (real subprocess, real MCP, local fake model server)
- [x] Live run with the development model on a representative subset and on alternate data (results below)
- [x] Live re-run on the final code: G07, G09, G16-G20, both alternate-data cases and the injection cases (Phase 4B, all passed)

Acceptance: exact CLI runs; agents and delegation model-driven; no case over 10 requests; money deterministic;
citations validated; clarification and abstention; failures isolated; schema-exact results and traces; English and
Hinglish live; alternate data live; existing tests pass; docs match.
Verify: `.venv311\Scripts\python -m pytest tests -q` and `python -m app.run --input data/cases.jsonl --output out/`

### Tests (`.venv311`, Python 3.11.15)
`python -m pytest tests -q`: **296 passed, 0 failed** (about 100 s): previous 244 unchanged, plus `test_runtime.py` 25,
`test_cli.py` 7 and `test_llm_limits.py` 20 (see the 402 fix below). Scripted-model tests check the runtime only; they are not evidence of model quality.

### Live runs (development model `openai/gpt-4o-mini` via OpenRouter; real model responses, real MCP)
Final code (no expected answers read; checked afterwards against `data/expected.jsonl` by hand):

| Case | What it covers | Live result | Requests |
| --- | --- | --- | --- |
| G01 | English, partial refund, coupon share | answered, P2, 77.50, cites orders:O1201, KB-007 | 9 |
| G02 | Hinglish, exactly 48 h, Gold valid | answered, P2, 80, instant wallet | 10 |
| G03 | refused, 48 h + 1 min | answered, P3, not eligible | 9 |
| G06 | Hinglish, whole order incl. delivery fee | answered, P2, 233 | 9 |
| G11 | claim above 5,000, Gold valid | answered, P1, 5400, escalated (no instant promise) | 9 |
| G12 | 4th refund in 30 days | answered, P1, 180, cites R0901-R0903 | 9 |
| G14 | refund status | answered, P3, recorded 120 on 2026-11-29, cites R0907 (*) | 6 |
| G15 | unknown order | abstained | 9 |
| ALT1 | alternate DB + docs, 2 of 3 units, Gold | answered, P2, 59.99, instant wallet, cites KB-A07 (alternate article) | 9 |
| ALT2 | alternate DB, ambiguous name resolved by ID, 4th refund | answered, P1, 800, cites RF-21..RF-23 (RF-20 outside window) | 10 |

(*) The model's G14 draft said the refund was "in process"; that claim is unsupported, so the reply check was
tightened afterwards (regression test added). With the new check the template reply is used.
All 10 match the hand-derived expectations on status, priority, eligibility and amount. Maximum requests in any
case: 10; no case exceeded 10 in any run (including the failed runs below).

Verified live on earlier prompt revisions during development, not re-run on the final code: G07 (mixed
eligibility, 162), G09 (Gold valid at exactly as_of, missing item, 399), G16 (English information, category other),
G17 (Hinglish information), G18 (identity mismatch: needs_clarification, nothing disclosed), G19 (unstated quantity:
needs_clarification), G20 (late delivery, no refund, P3).

Representative model-chosen tool sequence (G01): triage kb_search x2, kb_get_article x2; account order_get +
customer_get(name) in one response; policy check_refund_eligibility + compute_refund_amount + escalation_check in one
response; as_of injected by the runtime. Alternate case ALT2: account chose customer_get(customer_id=U-77, name=Sunil
Rao) because two customers share the name.

### Defects found in Phase 3 and corrected (each from a real trace or test)
1. LangGraph did not pass `config` to nodes typed `dict` -> nodes annotated `RunnableConfig` (every case had abstained; isolation worked).
2. account_agent mislabelled verified owners as "mismatch" -> identity is decided from evidence (owner record, `name_matches`); agent labels can be corrected either way.
3. Identity gate applied only to refund request types (G18 abstained) -> applied to any unresolved identity.
4. triage_agent spent 4-6 requests; later agents were starved -> economy guidance, fair-share allowance, forced last-turn submit, reserve 1 per pending delegation.
5. Repeated identical calls ended the worker and lost its findings -> two repeats force a submit turn.
6. OpenRouter HTTP 402 from reserving the model's full output limit -> `max_tokens` 800 per request.
7. Safety: policy_agent turned a late-delivery fee request into a whole-order claim (would have refunded 205) -> prompt rule and request-type definitions; no item claim, no policy tools.
8. Planner omitted policy_agent for refund claims; review did not ask for it -> plan rule and `open_items` in FACTS (review then delegates).
9. `LLMClient` converted only some exception types; others crashed the case -> any Exception becomes a counted `LLMError`.
10. A worker whose model failed twice left a gap that became a clarification -> the case abstains.
11. Earlier refunds were cited even when they did not affect the decision -> cited only if they capped the amount or blocked a whole-order refund.
12. Refund-status drafts claimed progress ("in process") -> such claims are rejected, the template is used.
13. Information answers using a verified order did not cite it -> `orders:<id>` added.

### OpenRouter 402 and output-token limit fix
Cause: `scripts/smoke_test.py` sent no `max_tokens`, so OpenRouter reserved credit for the model's 16,384-token output
limit and answered 402 when the balance could not cover it. The application already sent a fixed `max_tokens` of 800, but
it was not configurable.
- `LLM_MAX_TOKENS` (optional; empty = 2048; valid range 256-16384). Invalid values are a configuration error: the CLI
  reports it and writes every case as abstained (exit 2); the smoke test stops with BLOCKED. Added to `.env.example` and README.
- Sent as `max_tokens` on every request by `core/llm.py` and by the smoke test; other request fields unchanged
  (native tool calling, temperature 0, `max_retries=0`, `LLM_TIMEOUT_S`, the ten-request budget).
- A reply with `finish_reason == "length"` raises `LLMTruncated` and is never used, even if its JSON parses. It counts
  against the budget and gets one counted retry that asks the model to be shorter (the identical request would be cut off again).
- HTTP 402 raises `LLMCreditError`: no retry, the case abstains with a clear reason. The client then refuses to send
  further requests for the rest of the run (nothing is sent or counted), so later cases abstain at once and stderr says why.
- Tests (`tests/test_llm_limits.py`, two in `test_cli.py`): setting parsing; the limit on every request and through the CLI;
  truncated reply rejected with valid-looking tool arguments; 402 not retried and blocking later requests; 402 while planning
  and inside a worker abstain after 1 and 2 requests; truncated plan retried once with the shorter-reply nudge.
- Live smoke test (`python scripts/smoke_test.py llm`, default 2048): PASS, `openai/gpt-4o-mini`, 2 requests.

### Known limitations
- Requests per case are often 9-10 with gpt-4o-mini (it tends to read articles one per turn); the cap holds but leaves
  little room for a second review round. Fewer than 10 requests would need a model that batches tool calls more.
- Identity: an order ID alone identifies the order; a name or customer ID in the message must match. Not authentication.
- Prompt-injection measures are practical (delimiting, code-enforced permissions and money), not a guarantee.
- Clarification and abstention use P3 and a null amount by convention, even if an escalation might later apply.
- The deterministic review fallback (no budget left) writes template replies.

### Blockers
None remaining. The earlier OpenRouter HTTP 402 blocker (previous account) is resolved by the new key; all live checks that were pending here
(G07, G09, G16-G20, the alternate-data cases and the injection cases) were completed in Phase 4B on the final revision.

## Phase 4: Evaluation and robustness. 4A COMPLETE (`e860747`); 4B COMPLETE (committed by you as `c1afeac`)

Baseline: Phase 3 and the token-limit fix are committed locally as `871750a` (not pushed). No secrets in the commit
(`.env`, venv, caches ignored; key-pattern scan clean).

### 4A: evaluation framework (no paid run)
- [x] `eval/metrics.py`: deterministic scoring of expected answers vs results and traces; five assignment metrics plus `clarification_accuracy`
- [x] `eval/evaluate.py`: `python -m eval.evaluate` (live run then score) and `--score-only RUN_DIR --results FILE` (no model calls); `make eval` runs the first
- [x] Metric formulas, numerators, denominators and acceptable alternatives defined (DESIGN.md "Evaluation"; module docstring)
- [x] `eval/reply_rules.json`: hand-written product/amount rules for reply checks; `data/expected.jsonl` and the dataset unchanged
- [x] Infrastructure failures (HTTP 402, model/tool failure after retry, startup) reported separately, never credited, never dropped from denominators
- [x] Trace now records the IDs each tool result returned (`tool_result.args.ids`) so citation provenance is checked from the trace alone
- [x] Controlled-fixture tests (`tests/test_eval.py`, 53): wrong amounts, statuses, priorities; missing agents (planned-only and skipped do not count); missing and forbidden tools; alternative evidence; fabricated, unretrieved, foreign-customer and nonexistent citations; valid alternative articles; zero denominators (null); infrastructure and all-402 runs; schema and trace violations; more than 10 requests; reply with the correct amount but the wrong product or payment method; clarification leaks; results-file structure; production code never reads expected answers
- [x] 4B: `make eval` run on all 20 cases with the paid model; real scores recorded (see below)

Verification (`.venv311`, Python 3.11.15):
- `python -m pytest tests -q`: **351 passed, 0 failed** (about 115 s): the existing 296 unchanged, plus 53 in `test_eval.py` and 2 in `test_cli.py`
  (the live path of `python -m eval.evaluate` against the local fake model, and its configuration-error exit). `pip check`: clean.
- Mutation checks (temporary, reverted): counting planned delegations as executed, dropping the citation provenance check,
  treating infrastructure abstentions as normal, and disabling the product-association check each made tests fail.
- No `eval/results.json` exists: tests write only to temporary folders, and `--score-only` refuses to overwrite it.

Defects found while building 4A:
- An empty or failed run could earn tool-choice credit for a case whose only constraint is "do not call tool X" (G18), which
  inflates scores. Fixed: a case that failed, produced no result, or ran no agent or tool earns no sub-agent, tool or citation credit.
- `score_run` was called with the database path in the `rules_path` slot in the live path; the offline end-to-end test caught it.
- An earlier phase.md edit damaged two headings (`## Phase ## Phase 3`, a truncated Phase 4 heading); repaired here.

Limitations: reply checks are lexical, so unusual product names or payment wording can be misjudged either way; the expected
agents and tools are the minimum sets I defined per case, not the only valid way to solve it; `refunds_list` is the only tool
with accepted alternatives; the 20 golden cases are the only cases scored (no held-out set).

### 4B: live benchmark (real model, real MCP servers)

New OpenRouter key checked: loaded from `.env` only (no process or Windows `LLM_*` / `OPENROUTER_*` overrides; a fingerprint compare confirmed the
application used the `.env` key; `Settings.__repr__` does not leak it; a scan of 193 files found the key nowhere). `/credits` still reports
`total_credits: 0` and `is_free_tier: true` for this account, but requests were served and no HTTP 402 occurred in any run.

Runs, in order (outputs preserved):
1. (local archive `infra_failure_402_run1_e860747/`): previous account, HTTP 402 after G01. Infrastructure diagnostic only.
2. (local archive `initial_benchmark_e860747/`): **initial complete benchmark**, 0 infrastructure failures.
3. (local archive `network_outage_run_final_revision/`): an interrupted run (one 716 s hang, then connection errors for 13 cases, the host most likely slept). Invalid as a benchmark; it did expose the G07 fallback-template defect.
4. `eval/results.json` + `eval/run/`: **final benchmark** on the corrected revision, 0 infrastructure failures. (Two tool-environment accidents lost partial runs before it: a killed background shell, and a 25-second wrapper test; both discarded, neither used.)

| Metric | Initial run (`e860747` prompts) | Final run (this revision) |
| --- | --- | --- |
| `answer_accuracy` | 17/20 | **20/20** |
| `correct_abstained` | 1/1 | **1/1** |
| `sub_agent_accuracy` | 20/20 | **20/20** |
| `tool_choice_accuracy` | 19/20 | **20/20** |
| `citation_accuracy` | 16/20 | **20/20** |
| `clarification_accuracy` (extra) | 0/2 | **2/2** |
| Infrastructure failures | 0 | 0 |
| Model requests (total / mean / max) | 171 / 8.55 / 10 | 165 / 8.25 / 10 (min 5) |
| Cases over the 10-request limit | 0 | 0 |
| Schema or trace violations | 0 | 0 |
| Mean latency per case (model + tools) | 18.0 s | 14.4 s |

Failure analysis of the initial run, fixes, manual review of all 20 replies, alternate-data and prompt-injection results, and limitations:
see README "Benchmark results (verified)". Classes of the initial failures: policy evidence (G08, G10), planning (G19), reply generation
(G18, G19), retrieval/citation (G12, G13); plus reply generation (G07 fallback template) and evaluation logic (`refunds_list` equivalence)
found along the way. No infrastructure failures in either complete run. Changes were prompts and templates only; architecture, model, dataset
and golden answers are unchanged.

Final code verification: `python -m pytest tests -q`: **359 passed, 0 failed** (354 baseline + 5 regression tests); `pip check` clean.
Maximum 10 model requests in any case in every run; no budget violations.
`eval/results.json` records `git_commit: e860747` and `working_tree_dirty: true` because the Phase 4B changes were not committed
when it ran. This metadata is left as recorded. Provenance of the benchmarked source is established in Phase 5A below.

Honest scope: this is an internal regression benchmark. The prompts were corrected using failures on these 20 cases, so 20/20 is optimistic for
unseen messages (not measured). One run per revision. See README for limitations.

### Evaluation-logic correction found during 4B (no model call needed)
Metric definition fixed, justified, and tested: the `refunds_list` equivalence was too generous. `order_get` returns only the claimed
order's refunds, which supports a refund-status answer (G14) but not a repeat-refund decision (G12), whose evidence is three refunds on
other orders. Now `order_get` is accepted for `refunds_list` only when the required refund records are on the case's own order, and
`escalation_check` (which lists the customer's counted refunds) only when they are on other orders. This makes the metric stricter,
not looser; scores on the incomplete run are unchanged. Tests: +3 in `tests/test_eval.py`. Full suite after the change: 354 passed, 0 failed (`pip check` clean); one CLI test was also fixed so it asserts the real `eval/results.json` is left untouched instead of absent.

Phase 4B acceptance: `eval/results.json` comes from a real run on all 20 cases, `evaluation_complete: true`, then failure analysis. MET.
Verify: `make eval` (or `python -m eval.evaluate`); about 165 model requests, about 6 minutes, needs OpenRouter credit.

## Post-freeze correctness fix: point-in-time refund history (committed locally, not pushed; offline-verified only, NOT live-validated)

Found by independent manual acceptance testing (Nemotron through OpenRouter; manual outputs are untracked `manual_*` files, not part of the release).

Root cause (reproduced without a model, through the real MCP tools): `mcp_servers/refund_policy.py::_context` loaded the order's refunds with
`services/db.py::refunds_for_order(conn, oid)` and no time filter, so refunds created AFTER `as_of` entered `assess_claim`/`compute_refund`
(`not order_refunds` whole-order test, delivery-fee eligibility, `refundable = paid - earlier refunds` cap), `already_refunded_inr` and `evidence`.
The customer-level history was already filtered by `policy.recent_refunds` (`[as_of-30d, as_of)`), which is why `escalation_check` looked right.
`crm_db.order_get` / `refunds_list` had no `as_of` at all, so agents were shown the future refunds too.

| Case | Before (real tools, `data/saathi_mart.db`) | After |
| --- | --- | --- |
| FIN_06 (O1004, whole order, as_of 2026-08-03T13:10+05:30, R0001 71.45 created 16:16) | 249.55, fee 0.00, whole_order false, evidence includes `refunds:R0001` | **321.00**, fee 25.00, whole_order true, evidence `orders:O1004` |
| FIN_07 (O1005, APPLE-1KG x1, as_of 2026-08-04T14:00+05:30, R0003 120.00 created 2026-08-05) | 48.00, already_refunded 120.00, evidence includes `refunds:R0003` | **120.00**, already_refunded 0.00, evidence `orders:O1005` |

Fix (smallest generalizable): one rule, "a refund counts only if created strictly before `as_of`, compared as instants (no offset = IST)", in
`services/db.py` (`_known_at`; `refunds_for_order` and `refunds_for_customer` gained an optional `before`). `refund_policy._context` passes `as_of` to both.
`crm_db.order_get` and `refunds_list` gained an optional `as_of` (the runtime injects it for every call and hides it from the model; absent = unfiltered, so direct
MCP use is unchanged). `mcp_servers/_common.REFUND_RECORDS_NOTE` is returned with refund data: records are order-level and do not say which item was refunded.
The 30-day escalation window and all prices, dates and amounts are untouched; nothing is hard-coded to an ID, date or amount.

Also fixed: `agents/graph.py::validate_plan` turned a string `missing_info` into a list of single characters (it iterated the string); now `_missing_info` keeps a
bare string as one note and returns a list of at most 5 non-empty strings.

Tests: `tests/test_point_in_time.py` (28), unfamiliar IDs (`PX-5xx`, `Q-7`, `FUT-1`), an evaluator-style untyped database, real MCP servers: future refund vs whole-order
amount, delivery fee, partial item; earlier refund still reduces the balance; mixed history; as_of equality and offset equivalence (UTC offset, naive IST, an
offset that sorts earlier as text but is later); future refunds absent from `order_get`, `refunds_list`, evidence and citations; direct MCP use unchanged; the
30-day window edges and the 4th-refund escalation unchanged; the model cannot set `as_of`; end-to-end through the graph and finalizer (amount 255.00, no `refunds:FUT-1`
citation; an earlier refund still gives 215.00); `missing_info` handling. Mutation: reverting the `refund_policy` filter fails 11 of them.

Verification (`.venv311`): `python -m pytest tests -q` **392 passed** (364 + 28); `pip check` clean; `scripts/smoke_test.py mcp` PASS; the FIN_06/FIN_07 reproduction
above run again against the fixed code.

Impact on earlier evidence: none of the 20 benchmark cases mentions an order with a refund at or after its `as_of`, so their expected answers and the recorded results are
unaffected by this change. But `eval/results.json`, `eval/run/` and `eval/robustness/` were produced on earlier source and the packaged release `5099f9d` (and the staging
copy) do not contain this fix. No model call was made for this fix; it is NOT live-validated, and the FIN_05-FIN_08 manual outputs were produced before it.
Limitation: a timestamp exactly equal to `as_of` is treated as not yet existing (same half-open rule as the 30-day window).

## Optional model fallback (`LLM_FALLBACK_MODEL`): committed locally, not pushed, offline-verified only

Starting point: commit `d8c3adb`, 392 tests. No live model call was made for this change.

Behaviour (`core/llm.py::LLMClient`; agents and prompts are untouched, no model identifier appears in runtime code):
- No `LLM_FALLBACK_MODEL`: exactly the previous behaviour (one model, a 402 stops the run, nothing is skipped).
- With it: a recoverable provider failure of the primary (429 without account-quota wording, 5xx, connection error, the per-request deadline, HTTP 402, or an
  error carried in an HTTP 200 body) sends the same messages, tools and history once to the fallback. At most two attempts per `chat()` call, each counted in the
  10-request budget (no second attempt if the budget is spent). A failing model is skipped for 120 s (circuit breaker; a 402 keeps it closed for the run) so the
  primary is not called repeatedly and calls cannot bounce between models. Both cooling down: exactly one is probed (counted), so a brief outage of both does not
  fail later cases untried; the worker's single counted retry then the abstention rules apply.
- Never switches: an account-wide quota (429 saying `free-models-per-day`, `insufficient_quota`/exceeded current quota, or a daily limit that names the
  account and is not relayed from an upstream provider; any other 429 is a model rate limit; with a fallback configured it raises `LLMQuotaError`, a
  `LLMCreditError`, so the run stops sending and cases abstain), a shared `free-models` per-minute limit (ordinary failed request), invalid credentials (401/403), invalid requests (400/404/405/413/422), truncated replies, unclassified errors.
- Trace: `llm_requests` on the final event now carries `model`, `actual_model` (as reported by the provider), `fallback`, `failure_kind`; a switch is also an
  `error`-event line with status `llm_fallback` (not an infrastructure status for the evaluator).

Files changed: `core/llm.py`, `agents/worker.py` (trace helper, empty-record guard), `agents/graph.py` (trace calls), `app/config.py` (`LLM_FALLBACK_MODEL`;
equal to the primary is a configuration error), `app/run.py`, `.env.example`, `README.md`, `DESIGN.md`, `ARCHITECTURE.md`; tests: `tests/test_llm_fallback.py` (new, 52),
`tests/llm_script.py` (custom client hook), `tests/test_cli.py` (the CLI harness pins `LLM_FALLBACK_MODEL=` empty so tests never inherit a developer's `.env`).

Offline tests cover: primary success untouched; eight recoverable failures activate the fallback; timeout; history, tools and limits identical on both attempts; seven
non-recoverable failures and truncation never switch; a daily quota stops the run (primary or fallback side) while a per-minute one does not; both failing; circuit breaker, cooldown, probe and no
bouncing; a 402 closing the primary for the run and 402 on both stopping it; the strict 10 requests (every attempt counted, the 11th never sent, no fallback attempt
with an empty budget); no-fallback behaviour unchanged; whole cases through the graph (outage survived, trace fields, both failing then a later case answered, quota
ends the case); configuration. Mutation checks (repeated on the final code): allowing auth/invalid errors to switch fails 5 tests; removing the circuit breaker fails 12.

Final review fixes: an upstream per-model daily limit was reported as account exhaustion (stopped the run); OpenAI's `insufficient_quota` switched
models; a 402 sent as a string inside a 200 body was treated as a temporary outage and retried. All three reproduced first, then fixed and tested.
Automatic live fallback remains UNVERIFIED (model configuration updated below).

Verification (`.venv311`): `python -m pytest tests -q` **444 passed** (392 + 52); `pip check` clean; `scripts/smoke_test.py mcp` PASS; Mermaid 3/3 parse.

Limits: free OpenRouter models share an account-level daily request quota; switching models does not reset or raise it, and availability of both example models is
not guaranteed. The quota detector reads the provider's error text, so a provider that words an account limit differently would be treated as a model-specific rate limit
(it then fails over, and fails again, costing one extra counted request). The GPT-4o-mini benchmark and robustness evidence is historical and unchanged; it does not
validate this fallback or the current model configuration.

## Final model configuration and release freeze

Configured models: primary `nvidia/nemotron-3.5-super-vl:free`, fallback `meta/muse-ember-1.1:free`. Gemma returned HTTP 429 and was replaced.

Live verification (run by the project owner, not repeated here):
- `meta/muse-ember-1.1:free`: tool-calling smoke test PASS, "made a native tool call and used its result (2 requests)" (as reported).
- `nvidia/nemotron-3.5-super-vl:free`: native tool calling and the FIN_06 end-to-end acceptance case. The saved local output (untracked
  `manual_final_acceptance_out/`) shows: answered, ₹321.00, citations `orders:O1004` and three articles (no future refund), 10 of 10 requests,
  no failed request, fallback not used.
- NOT verified: a full multi-agent run on Meta Muse Ember; automatic fallback activation between live models (offline tests only).

No runtime, financial, prompt, dataset or golden-answer change in this step: only model examples and status text.

### Final release staging (frozen)
- [x] `D:\DD_B_staging\section_a` rebuilt with `git archive` of the committed tree: 133 files, 990.2 KiB raw, 304.7 KiB compressed (measured in memory;
      no ZIP written). The previous release copy of `5099f9d` is kept at `D:\DD_B_staging_5099f9d\`.
- [x] Verified in that directory with a new Python 3.11.15 venv: `pip check` clean, **444 passed**, MCP smoke PASS, `python -m app.run --input data/cases.jsonl
      --output ...` with no model configured writes 20 result lines and 20 traces.
- [x] API key and key-shaped strings: 0 hits. No `.env`, venv, cache, IDE file, `.docx`, diagnostics, `.git` or manual-test file. `.env.example` assigns no values.
- Known: the retained `eval/results.json` still holds the absolute path of the machine that produced it (`run_dir`); left unchanged as evidence.

## Phase 5: Documentation, audit, packaging. 5A COMPLETE; 5B COMPLETE except a full benchmark on `b4d2622` (API credit exhausted)

### 5A: independent audit (offline, no model calls)

Provenance of the final benchmark. `eval/results.json` truthfully records `e860747` + dirty tree. The benchmarked source equals
commit `c1afeac`:
- Every file under `app/ core/ agents/ mcp_servers/ services/ data/` and `eval/metrics.py`, `eval/evaluate.py`,
  `eval/reply_rules.json` was last written by 06:55 IST (latest: `agents/replies.py`). The benchmark ran 07:00:47 to 07:05:18 and
  the robustness runs 07:06 to 07:07. `c1afeac` was committed at 09:49. Tests and docs changed after the run; production code did not.
- Working tree vs `c1afeac` for those paths: no difference. Tree hashes at `c1afeac`: `agents` 06ac2ef4da0c (changed from
  e860747's ab6b7b671dac), `app` f7ecd9f6432b, `core` abb22f837422, `mcp_servers` 6782dfcc8c75, `services` b6fc4c116953,
  `data` cf8faac16bea (all four unchanged since e860747); `eval/metrics.py` 63988f6b7695, `eval/evaluate.py` 59bc232c5704.
- This is file-timestamp evidence, not a cryptographic record taken at run time.

Checks done:
- [x] Secret scan: the `.env` key (length 73) is in no file at HEAD and in no commit in history; `.env` ignored; key-pattern grep clean
- [x] Requirement matrix against the assignment text (reported in the audit; no FAIL, items marked PARTIAL are listed below)
- [x] Independent re-score (scratch script that imports no project code): fields 20/20, agents 20/20, citations 20/20,
      requests 165 (max 10, min 5), replies at most 44 words. Tool choice is **18/20 by literal tool name**; G12 and G14 pass
      only through the case-aware `refunds_list` alternatives (G12 via `escalation_check`, G14 via `order_get`)
- [x] Traces: 20 files, every line has all 7 fields; 108 delegations, each with `from, to, goal, inputs`
- [x] `python -m pytest tests -q`: **359 passed**; `pip check` clean; Mermaid 3/3 parse and match `agents/graph.py`
- [x] Robustness evidence preserved: `eval/robustness/*/out/` un-ignored; the INJ3 hostile article (previously only in a temp folder)
      copied to `eval/robustness/injection_article/KB-A99.md`

Findings (no production code changed in 5A; fixes proposed, awaiting approval):
- MAJOR: `LLM_TIMEOUT_S` is not a total deadline. It is the HTTP client's per-read timeout, so a provider that keeps the connection
  alive (as in the 716 s hang in the archived `network_outage_run_final_revision` run) can hold a request open indefinitely. README
  says it "bounds each model request". Proposed fix: wrap `LLMClient._send` in `asyncio.timeout(timeout_s)`, plus one test.
- MINOR: the production reply check verifies amounts, payment method and no "already paid" claims, but not which product an amount
  is attached to (only the eval checks that). Not observed in the 25 live final-revision replies.
- MINOR: citations can include an irrelevant article alongside a relevant one (G13 KB-037 late delivery; INJ3 hostile KB-A99); the
  citation metric checks existence, provenance and that at least one acceptable article is present, not the relevance of every article.
- MINOR: `requirements.txt` pins direct dependencies only; transitive versions are not locked.
- MINOR: G04 reply "no action needed" is not supported by KB-009 (not contradicted either).


### 5B: reliability correction and release checks

Done and verified (commit `b4d2622`, clean tree, not pushed):
- [x] `core/llm.py`: each model request is wrapped in `asyncio.timeout(LLM_TIMEOUT_S)`; expiry cancels the request, raises a counted `LLMError`
      (one counted retry, then abstain); outside `CancelledError` is not swallowed; SDK retries still disabled.
- [x] 5 regression tests (`tests/test_llm_limits.py`): normal response unchanged; stalled request ends at the deadline and counts; timeout then
      retry accounting; outside cancellation propagates; a stalled case abstains within budget and the next case answers.
      Not mutation-tested (removing the fix makes the stall tests wait on a one-hour sleep, so no run was done).
- [x] `eval/results.json` now records a project-relative `run_dir` (was an absolute Windows path).
- [x] README/DESIGN: real timeout behaviour, provider-neutral wording, Ollama not live-verified, G15 as the single expected abstention, literal vs
      evidence-equivalent tool-choice, provenance is not relevance, model-written reply limits, injection shown only on three examples.
- [x] `pytest`: **364 passed** (359 + 5); `pip check` clean; Mermaid 3/3 parse; live smoke test PASS (2 requests, `openai/gpt-4o-mini`).
- [x] Clean install: `git archive` copy outside the repo, new Python 3.11.15 venv, `pip install -r requirements.txt`, `pip check` clean, 364 passed
      with no `LLM_*` variables set, `smoke_test.py mcp` PASS, `python -m app.run --input data/cases.jsonl --output out/` with no LLM configured
      writes 20 abstained results and 20 traces (configuration error shown, every case still answered with a valid line).
- [x] Secret scan: key (length 73) in no file at HEAD, no commit, and not in the local archive.

BLOCKED: the final 20-case benchmark on `b4d2622`.
- The run (10:10:55 to about 10:14 IST, `eval/run` at `b4d2622`, clean tree) completed G01-G12, then HTTP 402 during G13 (3 requests); the client stopped
  sending, G14-G20 were not sent. Scored result: 12/20 with 8 infrastructure failures, `evaluation_complete: false`. This is an infrastructure
  failure, not an application result. `/credits` reports `total_credits: 0`; total usage on the key is about 0.16 USD.
- G01-G12 on `b4d2622`: all 12 reached an answer with 8-10 requests, none over the limit (not a substitute for the full benchmark).
- Preserved outside the repo at `D:\DD_B_local_archive\section_a_phase5b\infra_failure_402_b4d2622\`. The tracked `eval/results.json` and `eval/run`
  were restored to the Phase 4B benchmark (run on the same source as `c1afeac`, metadata `e860747` dirty). Its provenance is stated in 5A.
- The alternate-data and three adversarial re-runs were not done (they need paid requests).
- To resume: add credit (or another key), `python -m eval.evaluate`, then the four robustness runs, manual reply check, doc numbers, diagnostics cleanup.

### 5C: release preparation (no model calls; application code frozen at `b4d2622`)
- [x] Local archive verified against the committed files (69 diagnostic files: 66 byte-identical, 3 `results.json` identical except line endings), then
      `eval/diagnostics/`, `.vscode/` and the assignment `.docx` were untracked (`git rm --cached`) and added to `.gitignore`. Archive:
      `D:\DD_B_local_archive\section_a_phase5b\` (outside the repository, not deleted).
- [x] Evidence provenance documented (README "Verification status..."): the packaged 20/20 benchmark and the four robustness runs come from source identical to
      `c1afeac`; `b4d2622` is not benchmarked completely (G01-G12 correct, then HTTP 402). The 20/20 is not presented as a benchmark of the current revision.
- [x] ARCHITECTURE diagram 3 shows the request deadline; Mermaid 3/3 parse.
- [x] Credits re-checked once (free account endpoint, not a model request): still `total_credits: 0`, so no benchmark or robustness re-run was attempted.
- [x] Staging directory `D:\DD_B_staging\section_a\` built with `git archive` of the committed tree (131 files, 920.1 KiB raw, 283.1 KiB compressed in memory; no ZIP written).
      Verified in place with a clean Python 3.11.15 venv: `pip check` clean, **364 passed**, MCP smoke PASS, `python -m app.run --input data/cases.jsonl --output ...`
      writes 20 valid abstained lines and traces when no model is configured. No `.env`, venv, cache, IDE file, `.docx` or diagnostics; key and key-pattern scans: 0 hits.
- Known remaining: `eval/results.json` (the retained Phase 4B file) still contains the absolute path of the machine it ran on (`run_dir`); left unmodified as evidence.
- Resume when credit is available: `python -m eval.evaluate`, the four runs in `eval/robustness/`, read the replies, replace `eval/results.json`, `eval/run/`
  and `eval/robustness/*/out/`, then update the provenance table in README and the verdict here.

- [ ] Diagrams and docs match the code; real example input, output, trace
- [ ] Clean install from the unzipped package
- [ ] `YourName_code.zip` (`section_a/` and `section_b/`), GitHub link, email items

Acceptance: unzipped copy installs and runs; no secrets; repository opens when signed out.
Verify: `pytest && make eval`
