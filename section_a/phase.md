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
- `python -m pytest tests -q`: 84 passed.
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
- `python scripts/generate_data.py`: `seed=20261201 customers=100 orders=250 order_items=754 refunds=107 total=1211 cases=20`.
  Running it twice (to a second folder) gave a byte-identical `saathi_mart.db`.
- Knowledge base: 37 articles `KB-001.md`..`KB-037.md`; 25 English (001-025) and 12 Hinglish (026-037).
- Golden cases: 20 in `data/cases.jsonl` and `data/expected.jsonl`: 17 answered, 1 abstained
  (G15, unknown order), 2 needs_clarification (G18 no identity, G19 unstated quantity). Refund
  method: 7 standard, 2 instant wallet, 2 escalated, 9 no refund decision or none due.
- `python -m pytest tests/ -q`: 84 passed (`test_policy.py` 45, `test_data.py` 19, `test_golden.py` 20, parametrised cases counted).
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

## Phase 2: MCP. NOT STARTED (2 h)

- [ ] Three servers, nine tools
- [ ] Client lifecycle, discovery, timeout and retry
- [ ] Alternate `DATA_DB` / `DOCS_DIR` honoured

Acceptance: all nine tools called over real stdio; error and timeout tests pass.
Verify: `pytest tests/test_mcp.py`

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
