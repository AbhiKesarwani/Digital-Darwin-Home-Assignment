# Saathi Mart — System Architecture

> **Green nodes are implemented and tested (Phases 1-4A).** The scoring code exists; the paid 20-case run is Phase 4B.
> The diagrams describe the code as it is: `agents/graph.py`, `agents/worker.py`, `agents/finalize.py`,
> `core/llm.py`, `core/mcp_client.py`, `app/run.py`.

## 1. System architecture

```mermaid
flowchart TD
    IN[/"cases.jsonl: complaint + as_of"/] --> CLI["CLI runner<br/>python -m app.run"]
    CLI --> SUP["orchestrator<br/>LangGraph StateGraph"]

    subgraph RT["One shared worker runtime, three role specs"]
        TRI["triage_agent"]
        ACC["account_agent"]
        POL["policy_agent"]
    end

    SUP <-->|"JSON delegation and findings"| TRI
    SUP <-->|"JSON delegation and findings"| ACC
    SUP <-->|"JSON delegation and findings"| POL

    SUP --> LLM["LLM client<br/>10-request budget per case"]
    RT --> LLM
    RT --> MC["MCP client manager (stdio)"]

    MC --> KB["helpdesk_kb"]
    MC --> CRM["crm_db"]
    MC --> RP["refund_policy"]

    KB --> DOCS[("Markdown articles<br/>DOCS_DIR")]
    CRM --> DB[("SQLite<br/>DATA_DB")]
    RP --> ENG["Deterministic refund engine"]
    ENG --> DB

    SUP --> VAL["Final validation<br/>money, priority, citations, reply"]
    VAL --> OUT[/"results.jsonl and traces"/]
    OUT --> EVAL["make eval: score against expected.jsonl<br/>eval/results.json"]

    classDef done fill:#d4edda,stroke:#2e7d32,color:#000
    class CLI,SUP,TRI,ACC,POL,LLM,MC,KB,CRM,RP,DB,DOCS,ENG,VAL,OUT,EVAL done
```

## 2. Case lifecycle (the LangGraph graph)

Nodes are `plan`, `worker`, `review` and `finalize`; the conditional edges are drawn as
decisions. The budget is one counter per case that no node resets. The LangGraph
recursion limit (40) is only a backstop.

```mermaid
flowchart TD
    START(["Case: text + as_of<br/>(as_of resolved once)"]) --> PLAN["plan: orchestrator model calls submit_plan"]
    PLAN --> PV{"Plan valid?<br/>names, goals,<br/>account before policy"}
    PV -->|"no: one counted repair"| PLAN
    PV -->|"still no, or model failed twice"| ABST
    PV -->|yes| W["worker: next delegation<br/>{from, to, goal, inputs}"]
    W --> GATE{"policy_agent and<br/>order not verified?"}
    GATE -->|yes| SKIP["skip, note it,<br/>no budget used"]
    GATE -->|no| LOOP["worker loop (diagram 3)"]
    LOOP --> FIND["findings back as JSON;<br/>identity re-checked against evidence"]
    FIND --> FAT{"terminal tool failure,<br/>or model failed twice?"}
    FAT -->|yes| FINAL
    FAT -->|no| MORE{"more delegations?"}
    SKIP --> MORE
    MORE -->|yes| W
    MORE -->|no| REV["review: orchestrator model reads findings<br/>and FACTS computed from evidence"]
    REV -->|"request_more_work<br/>(once, 4+ requests left)"| W
    REV -->|"submit_final, or no budget"| FINAL["finalize: deterministic validation"]
    FINAL --> RES{"gates"}
    RES --> ANS["answered"]
    RES --> CLAR["needs_clarification"]
    RES --> ABST["abstained, reason in reply"]
    ANS --> WRITE[/"result line and per-case trace"/]
    CLAR --> WRITE
    ABST --> WRITE

    classDef done fill:#d4edda,stroke:#2e7d32,color:#000
    class START,PLAN,PV,W,GATE,SKIP,LOOP,FIND,FAT,MORE,REV,FINAL,RES,ANS,CLAR,ABST,WRITE done
```

## 3. Worker loop and budget

One implementation for the three roles (`agents/worker.py`). Before each model request the
worker checks its allowance: the case budget minus a reserve (one request for the review and
one per delegation still waiting), capped at a fair share of what is left. On the last
affordable turn only `submit_findings` is offered, so work is reported instead of lost.

```mermaid
flowchart TD
    S(["delegation + case message + shared notes"]) --> A{"allowance left?"}
    A -->|no| X["stop: incomplete"]
    A -->|"1 (last turn)"| L["offer submit_findings only"]
    A -->|">1"| T["offer the role's MCP tools + submit_findings"]
    L --> REQ
    T --> REQ["model request<br/>(counted before sending,<br/>wall-clock deadline LLM_TIMEOUT_S,<br/>optional fallback model, one extra attempt,<br/>also counted)"]
    REQ -->|"provider error or timeout<br/>(after any fallback attempt)"| R{"second failure?"}
    R -->|no| A
    R -->|yes| F["case abstains"]
    REQ -->|"one or more tool calls"| V{"each call"}
    V -->|"not in role allowlist,<br/>bad JSON"| E["error returned to the model"]
    V -->|"policy tool on unverified order"| E
    V -->|"identical successful call"| C["cached result, no execution"]
    V -->|valid| M["MCP call, as_of injected<br/>(one retry inside the manager)"]
    M -->|"ok, not_found, ambiguous,<br/>invalid_input, needs_quantity"| EV["evidence + trace"]
    M -->|"failed after retry"| F
    E --> A
    C --> A
    EV --> A
    REQ -->|submit_findings| D(["findings to the orchestrator"])

    classDef done fill:#d4edda,stroke:#2e7d32,color:#000
    class S,A,X,L,T,REQ,R,F,V,E,C,M,EV,D done
```

## 4. Engineering invariants

- Four logical agents; one reusable worker runtime; three role specs (prompt, tool allowlist, findings fields).
- The models choose every MCP tool and its arguments. The runtime validates, blocks unsafe calls
  and injects `as_of`, but never calls a tool on the model's behalf.
- All business tool calls go over MCP stdio; the nine tool schemas come from the servers.
- At most ten attempted model requests per case, counted before sending, including failures,
  repairs and retries. The SDK's own retries are off.
- Eligibility, amounts, Gold validity, escalation, priority and citations come from tool
  evidence through deterministic code; the model's draft reply is kept only if it agrees.
- A tool failure is retried once (the server is restarted first if it died or hung). If the
  retry fails, the case abstains. Not found, ambiguous and invalid input are normal results.
- Cases are isolated: their own budget, cache, evidence and trace. One failure never stops the run.
- Expected answers (`data/expected.jsonl`) are never read by the application or its prompts; `eval/` reads them only after the run, and an infrastructure failure is never credited.

See [DESIGN.md](DESIGN.md) for contracts, rules and assumptions, and [phase.md](phase.md) for verification status.
