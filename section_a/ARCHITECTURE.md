# Saathi Mart — System Architecture

> Frozen design baseline. **Green nodes are implemented and tested (Phases 1 and 2); all other nodes are planned.**
> Not built yet: the orchestrator and worker agents, the LangGraph runtime, the `app.run` CLI, traces and `make eval`.
> Update diagrams when the implementation changes.

## 1. System architecture

```mermaid
flowchart TD
    IN[/"cases.jsonl: complaint + as_of"/] --> CLI["CLI runner<br/>app.run"]
    CLI --> SUP["orchestrator<br/>LangGraph StateGraph"]

    subgraph RT["Shared worker runtime and case state"]
        TRI["triage_agent"]
        ACC["account_agent"]
        POL["policy_agent"]
    end

    SUP <-->|"JSON delegation and findings"| TRI
    SUP <-->|"JSON delegation and findings"| ACC
    SUP <-->|"JSON delegation and findings"| POL

    SUP --> LLM["LLM gateway<br/>10-call budget"]
    RT --> LLM
    RT --> MC["MCP client (stdio)"]

    MC --> KB["helpdesk_kb"]
    MC --> CRM["crm_db"]
    MC --> RP["refund_policy"]

    KB --> DOCS[("Markdown articles<br/>DOCS_DIR")]
    CRM --> DB[("SQLite<br/>DATA_DB")]
    RP --> ENG["Deterministic refund engine"]
    ENG --> DB

    SUP --> VAL["Output validation"]
    VAL --> OUT[/"results.jsonl and traces"/]
    OUT --> EVAL["make eval<br/>eval/results.json"]

    classDef done fill:#d4edda,stroke:#2e7d32,color:#000
    class MC,KB,CRM,RP,DB,DOCS,ENG done
```

## 2. Case execution lifecycle

Planned (Phase 3). Implemented so far: the "MCP execution" step with its single retry and server restart (`core/mcp_client.py`), and the deterministic policy step inside "Code derives money..." (`services/policy.py`).

```mermaid
flowchart TD
    START(["Case: text + as_of"]) --> PLAN["orchestrator plans<br/>and picks workers"]
    PLAN --> NEXT["Next JSON delegation"]
    NEXT --> BUD{"Budget left beyond<br/>the final reserve?"}
    BUD -->|no| FINAL
    BUD -->|yes| TURN["Worker LLM turn"]
    TURN -->|"tool calls chosen by the model"| MCP["MCP execution"]
    MCP -->|success| EVID["Record evidence"]
    MCP -->|"infrastructure failure"| RETRY["Retry once"]
    RETRY -->|success| EVID
    RETRY -->|"fails again"| ABST["abstained, with reason"]
    EVID --> BUD
    TURN -->|submit_findings| MORE{"More delegations?"}
    MORE -->|yes| NEXT
    MORE -->|no| FINAL["orchestrator reviews findings"]
    FINAL -->|"gap, and budget for it"| NEXT
    FINAL --> CHECK["Code derives money, priority,<br/>citations and checks the reply"]
    CHECK --> RES{"Outcome"}
    RES --> ANS["answered"]
    RES --> CLAR["needs_clarification"]
    RES --> ABST
    ANS --> WRITE[/"results.jsonl and trace"/]
    CLAR --> WRITE
    ABST --> WRITE
```

## 3. Engineering invariants

- Four logical agents; one reusable worker runtime.
- All agent business tool calls traverse MCP stdio.
- One global budget of ten LLM request attempts per case.
- Deterministic policy calculations use authoritative database values.
- Final financial fields and citations derive from verified evidence.
- Infrastructure tool failures are retried once (the server is restarted first if it died or hung), then the case abstains. Normal results (not found, ambiguous, invalid input) are never retried. (Retry implemented; abstention is Phase 3.)
- Cases are isolated; one failure must not terminate the batch.
- Eligibility, amounts, Gold validity and escalation come only from `services/policy.py`; no LLM decides them. (Implemented.)
- Expected answers (`data/expected.jsonl`) are never visible to the application or its prompts.

See [DESIGN.md](DESIGN.md) for contracts and assumptions, and [phase.md](phase.md) for verification status.
