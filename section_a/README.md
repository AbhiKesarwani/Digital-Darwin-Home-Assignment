# Saathi Mart support agents (Section A)

A multi-agent system that reads customer complaints to Saathi Mart, a fictional grocery delivery company in Pune, in English
or Hinglish. For each case it checks the customer's orders and refunds through MCP tools, applies the refund rules, finds a help
article and drafts a short reply, asks a clarifying question, or abstains. It produces **support decisions and reply drafts
only**: it never issues a refund or makes a payment, and every policy result is a calculation.

## What is in it

- An orchestrator and three sub-agents (`triage_agent`, `account_agent`, `policy_agent`) on a LangGraph graph. The orchestrator
  model plans which agents to use, in which order and with what goal; each agent's model chooses its own MCP tools.
- Three MCP servers built with the Python `mcp` package (2.3.0) over stdio, each started as its own subprocess, offering the nine
  required tools.
- A SQLite database in the assignment's exact schema (1,206 rows: 100 customers, 250 orders, 749 order items, 107 refunds) and
  37 help articles, 12 of them in Hinglish. Another database and article folder can be used through `DATA_DB` and `DOCS_DIR`.
- Deterministic refund rules: refund eligibility, amount, escalation, priority and citations are computed by code from tool
  results, never taken from model text.
- At most 10 model requests per case, counted before they are sent, including failures, retries and the optional fallback model.
- A tool failure is retried once, then the case abstains; one failing case never stops the run. Every case writes a JSONL trace.

## Quickstart

Python 3.11. Windows PowerShell:

```powershell
py -3.11 -m venv .venv311; .\.venv311\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env        # then set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
python -m app.run --input data/cases.jsonl --output out/
```

Linux or macOS:

```bash
python3.11 -m venv .venv311 && source .venv311/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env               # then set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
python -m app.run --input data/cases.jsonl --output out/
```

Input lines are `{"case_id": "...", "input": {"text": "...", "as_of": "2026-12-01T10:00:00+05:30"}}`. The command writes
`out/results.jsonl` (one line per case: `case_id`, `status`, `final_answer`, `citations`) and `out/traces/<case_id>.jsonl`
(`step`, `agent`, `event`, `tool`, `args`, `status`, `latency_ms`). Refund windows are counted to `as_of`; the current time is
used only when it is missing.

| Variable | Meaning |
| --- | --- |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | Any OpenAI-compatible chat-completions service whose model supports native tool calling |
| `LLM_FALLBACK_MODEL` | Optional second model on the same service; empty means none |
| `LLM_MAX_TOKENS`, `LLM_TIMEOUT_S` | Optional output-token limit (256-16384, default 2048) and per-request deadline in seconds (positive, default 60). Invalid values are a configuration error |
| `DATA_DB`, `DOCS_DIR` | Optional SQLite file and article folder; empty means `data/saathi_mart.db` and `data/docs` |

Settings come from the environment, then `.env`. [USER_MANUAL.md](USER_MANUAL.md) covers setup in detail, single cases, reading
results, other data, the recommended free models and troubleshooting.

## Architecture

```mermaid
flowchart TD
    IN[/"cases.jsonl<br/>English or Hinglish complaint + as_of"/] --> CLI["python -m app.run<br/>validates each line; per case: budget of 10, notes, trace"]

    subgraph AGENTS["1 · Agentic reasoning and orchestration"]
        PLAN["Orchestrator plans<br/>which agents, order, goals, inputs"]
        DEL{{"JSON delegation<br/>from · to · goal · inputs"}}
        TRI["triage_agent<br/>category, request type, articles"]
        ACC["account_agent<br/>customer, order, refunds, claimed items"]
        POL["policy_agent<br/>refund rules on the verified order"]
        NOTES[("Per-case shared notes,<br/>findings and tool evidence")]
        REV["Orchestrator reviews<br/>status, category, reply draft"]
    end

    subgraph MODEL["Model requests"]
        LLM["OpenAI-compatible model"]
        FB["Optional fallback model"]
    end

    subgraph TOOLS["2 · MCP tools and data (stdio subprocesses)"]
        MCPC["MCP client<br/>injects as_of; one retry"]
        KB["helpdesk_kb<br/>kb_search · kb_get_article"]
        CRM["crm_db<br/>customer_get · orders_list<br/>order_get · refunds_list"]
        RP["refund_policy<br/>check_refund_eligibility<br/>compute_refund_amount · escalation_check"]
        DOCS[("KB-*.md<br/>DOCS_DIR")]
        DB[("SQLite<br/>DATA_DB")]
        ENG["Deterministic policy engine<br/>calculation only"]
    end

    subgraph OUTPUT["3 · Deterministic validation and output"]
        FIN["Finalize from evidence<br/>amount, eligibility, P1/P2/P3, citations;<br/>draft kept only if consistent"]
        ANS(["answered"])
        CLAR(["needs_clarification"])
        ABS(["abstained"])
        RES[/"results.jsonl and traces/case_id.jsonl"/]
    end

    CLI --> PLAN --> DEL
    DEL -->|"only the planned agents,<br/>in the planned order"| TRI & ACC & POL
    TRI & ACC & POL -->|"tools chosen by each agent,<br/>within its own tool list"| MCPC
    MCPC --> KB & CRM & RP
    KB --> DOCS
    CRM --> DB
    RP --> ENG --> DB
    MCPC -->|"results or failures"| NOTES
    TRI & ACC & POL -->|"findings"| NOTES
    NOTES -->|"read by later agents"| DEL
    NOTES --> REV
    REV -->|"one more round, at most once"| DEL
    REV --> FIN
    FIN --> ANS & CLAR & ABS --> RES

    AGENTS -.->|"every request counted"| LLM
    LLM -.->|"recoverable failure:<br/>same request, same budget"| FB

    classDef agent fill:#e8f0fe,stroke:#4a6fa5,color:#000
    classDef tool fill:#eef7ee,stroke:#4f8a4f,color:#000
    classDef out fill:#fdf3e6,stroke:#b07a2a,color:#000
    class PLAN,DEL,TRI,ACC,POL,NOTES,REV agent
    class MCPC,KB,CRM,RP,DOCS,DB,ENG tool
    class FIN,ANS,CLAR,ABS,RES out
```

- **Model decisions:** the plan, the goals and inputs of each delegation, every tool call and its arguments, and the proposed
  status, category and reply. A plan may use one, two or three agents; review may ask for one more round of up to two.
- **Code decisions:** which plans are valid (known agents, no repeats, `account_agent` before `policy_agent`), whether the
  order is verified, `as_of`, and every field derived from evidence: eligibility, amount, escalation, priority and citations.
  `triage_agent` reports the category; the P1/P2/P3 priority is set during finalization from the policy results.
- **Failures:** a tool that still fails after its retry, or a model that fails twice in planning or in a worker, makes the
  case abstain with the reason in the reply. If the final review cannot be made, the answer is built from the evidence already
  collected.

The case lifecycle and worker loop are drawn in [DESIGN.md](DESIGN.md#case-lifecycle).

| Agent | Role | MCP tools it may choose |
| --- | --- | --- |
| orchestrator | Plans, delegates, reviews findings, proposes the reply | none |
| triage_agent | Category, request type, language, supporting articles | `kb_search`, `kb_get_article` |
| account_agent | Finds the customer and order, checks ownership, reads refunds, maps complained-about products to SKUs | `customer_get`, `orders_list`, `order_get`, `refunds_list` |
| policy_agent | Applies the refund rules to the verified order and items | `check_refund_eligibility`, `compute_refund_amount`, `escalation_check`, `kb_search`, `kb_get_article` |

## Evaluation results

**Historical internal benchmark.** On 12 December 2026 the 20 hand-written cases in [data/cases.jsonl](data/cases.jsonl) were
run once with `openai/gpt-4o-mini` through OpenRouter, with real MCP servers, and scored against
[data/expected.jsonl](data/expected.jsonl). Results: [eval/results.json](eval/results.json); outputs and traces:
[eval/run/](eval/run/).

| Metric | Result |
| --- | --- |
| Answer accuracy | 20/20 |
| Correct abstention | 1/1 |
| Sub-agent accuracy | 20/20 |
| Tool-choice accuracy | 20/20 |
| Citation accuracy | 20/20 |
| Clarification accuracy (additional) | 2/2 |
| Model requests | 165 in total, mean 8.25, maximum 10; no case over the limit |

How to read it:

- It predates the current code. `results.json` records commit `e860747` with uncommitted changes; that the source equals commit
  `c1afeac` rests on file timestamps, not on a clean recorded checkout. Since then the application gained a per-request
  deadline, point-in-time refund history and the optional fallback model.
- The prompts were refined on these same 20 cases, so it is an internal regression benchmark, not an estimate of accuracy on
  unseen messages. Abstention rests on one case and clarification on two.
- The metric definitions are this project's own ([DESIGN.md](DESIGN.md#evaluation-eval)). Agent and tool checks require the
  expected items and do not penalize extras; `refunds_list` may be satisfied by an evidence-equivalent tool in two cases; extra
  cited articles pass if one acceptable article is cited.
- Stricter diagnostics on the same outputs (not replacements for the metrics above): exact agent set 17/20, literal tool names
  18/20, every cited article in the acceptable list 16/20.

**Evidence for the current code**, by kind:

| Kind | What it shows |
| --- | --- |
| Deterministic policy checks | Offline tests of the rules at their boundaries (window edges to the second, coupon split, delivery fee, Gold expiry, the INR 5,000 limit, the 4th refund in 30 days, `as_of`), through real MCP servers, plus an independent recalculation of the 13 refund expectations |
| Scripted-model integration tests | The runtime with real MCP servers and scripted model replies: budget, tool permissions, failures, fallback, CLI, traces and reply validation. They test the code's handling of model output, not a model's judgement |
| Live spot checks | Two single cases on `nvidia/nemotron-3.5-super-vl:free` ([eval/acceptance/](eval/acceptance/README.md)); a tool-calling smoke test of `meta/muse-ember-1.1:free` |
| Not yet measured | Accuracy of the current model on the 20 cases; live fallback between models; Ollama |

## Reproduce and test

```bash
python -m pytest tests/ -q                       # offline; scripted models and real MCP servers (make test)
python scripts/smoke_test.py mcp                 # MCP stdio check, no model (make smoke-mcp)
python scripts/smoke_test.py llm                 # one tool-calling round trip on your model, 2 requests (make smoke-llm)
python -m eval.evaluate --score-only eval/run --results out/rescore.json   # rescore the saved run, no model requests
```

The rescore recomputes the historical metrics from the saved outputs; it does not measure a model. It refuses to write
`eval/results.json`.

`make eval` (the same as `python -m eval.evaluate`) runs all 20 cases through your configured model, up to 200 requests, and
**overwrites** `eval/run/` and `eval/results.json`. To keep the shipped evidence, write elsewhere:

```bash
python -m eval.evaluate --run-dir out/benchmark --results out/benchmark/results.json
```

To try unfamiliar data end to end, `python scripts/alt_demo.py out/alt` writes a small database, articles and two cases; see
[USER_MANUAL.md](USER_MANUAL.md#15-use-another-database-and-articles). `make data` rebuilds the bundled data from its seed and
is not needed for evaluation.

## Assumptions and limitations

The rule interpretations (inclusive window edges, a bare `tier_valid_until` date valid through that day, the delivery fee
counted in a whole-order claim value, escalation overriding the Gold instant refund) are listed in
[DESIGN.md](DESIGN.md#assumptions-ours-not-the-assignments).

- **Request type is the model's judgement.** If the review labels a refund claim as a general question or a refund-status
  query, the answer carries no refund even when the policy tools found one due (reproduced with a scripted model).
- **Product mapping is the model's judgement.** If `account_agent` maps a complaint to the wrong item, the refund is computed
  correctly for the wrong item (reproduced with a scripted model).
- **Citations** are checked for existence, retrieval in the case and ownership, not for relevance: in the benchmark, G13 also
  cited KB-037 (late delivery) beside the right article.
- **Priority** is assigned during finalization from the policy results; `triage_agent` reports the category and urgency.
- **Reply privacy check** covers one path only: a draft naming another customer whose record was read in the same case is
  replaced by a template. It is not general personal-data protection, and a name plus order ID is not authentication.
- **Refund records** hold an order-level amount, so an item refunded before can be claimed again up to the remaining balance.
- **Prompt injection:** money, tools, `as_of` and citations are enforced in code; resistance to injected text was shown live on
  three examples only ([eval/robustness/](eval/robustness/)).

Examples of failures found and handled:

- **FIN_06:** a whole-order claim on O1004 first answered INR 249.55 because a refund created after `as_of` was counted. Refund
  history is now point-in-time, and the same case answers INR 321 ([eval/acceptance/](eval/acceptance/README.md)).
- **G13:** an irrelevant late-delivery article was cited next to the right one; the citation metric does not catch this.
- **Daily quota during review:** in a live G01 run, the tenth request (the final review) failed with HTTP 429; the case still
  answered INR 77.50 from the evidence already collected ([eval/acceptance/](eval/acceptance/README.md)).

## Repository paths

| Path | Content |
| --- | --- |
| [app/](app/) | CLI (`run.py`), settings (`config.py`), input and output schema (`schemas.py`) |
| [agents/](agents/) | Graph, shared worker, role prompts, evidence checks, finalization, reply templates |
| [core/](core/) | Model client and budget (`llm.py`), MCP client (`mcp_client.py`), traces (`trace.py`) |
| [mcp_servers/](mcp_servers/) | `helpdesk_kb`, `crm_db`, `refund_policy` |
| [services/](services/) | Refund engine (`policy.py`), read-only database access (`db.py`), BM25 retrieval (`retrieval.py`) |
| [data/](data/) | `saathi_mart.db`, `docs/KB-001.md`-`KB-037.md`, the 20 benchmark cases and expected answers |
| [data/manual_cases.jsonl](data/manual_cases.jsonl), [data/expected_ans.md](data/expected_ans.md) | 20 further manual cases with expected answers; not part of the benchmark and not run live |
| [eval/](eval/) | Scorer, saved benchmark, robustness runs ([eval/robustness/](eval/robustness/)), live acceptance runs ([eval/acceptance/](eval/acceptance/README.md)) |
| [tests/](tests/) | Offline tests |
| [scripts/](scripts/) | Data generator, smoke tests, alternate-data demo |
| [DESIGN.md](DESIGN.md) | Design decisions, diagrams of the case flow, tool contracts, rule assumptions, metric definitions, verification record |
| [USER_MANUAL.md](USER_MANUAL.md) | Operating instructions and troubleshooting |
| [requirements.txt](requirements.txt), [.env.example](.env.example), [Makefile](Makefile) | Pinned dependencies, setting names, shortcuts |
