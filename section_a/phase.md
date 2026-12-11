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

## Phase 2: MCP and retrieval. COMPLETE (pending your review; nothing committed)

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

## Phase 3: Agents and CLI. NOT STARTED (4 h)

- [ ] Worker runtime, role specs, LangGraph supervisor
- [ ] Budget, evidence, traces
- [ ] CLI, output validation, clarification, abstention, isolation

Acceptance: exact assignment command works; no case exceeds 10 requests; one failing case leaves others intact.
Verify: `pytest tests/test_runtime.py tests/test_cli.py`

## Phase 4: Evaluation and robustness. NOT STARTED (3 h)

- [ ] `make eval` with five metrics and model name
- [ ] Alternate dataset and failure scenarios
- [ ] Failure analysis

Acceptance: `eval/results.json` comes from a real run on all 20 cases.
Verify: `make eval`

## Phase 5: Documentation, audit, packaging. NOT STARTED (2 h)

- [ ] Diagrams and docs match the code; real example input, output, trace
- [ ] Requirement audit, clean install, full tests, secret scan
- [ ] `YourName_code.zip` (`section_a/` and `section_b/`), GitHub link, email items

Acceptance: unzipped copy installs and runs; no secrets; repository opens when signed out.
Verify: `pytest && make eval`
