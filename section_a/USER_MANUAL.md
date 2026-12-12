# User manual: Saathi Mart support agents

All commands are run from the `section_a` folder.

## 1. What it does

The program reads customer support messages for Saathi Mart, a fictional grocery delivery company, in English or Hinglish. For
each message it checks the order records, applies the refund rules, finds a help article and writes a short reply. When the
message is unclear it asks a question, and when it cannot answer reliably it abstains.

It handles refund claims for damaged, spoiled, missing or wrong items, refund status questions, late delivery complaints and
general policy questions. It only reads data and calculates: it never issues a refund, sends a message or changes the database.
It is a batch command-line tool, not a chat service; each case is handled on its own, with no follow-up turn.

## 2. Prerequisites

- Python 3.11 (developed and tested on 3.11.15 on Windows; the Linux and macOS commands below have not been run by us)
- Internet access to install packages
- For live runs, an OpenAI-compatible chat completions service whose model supports native tool (function) calling
- `make` is optional. Windows does not include it, and every `make` target has a plain Python equivalent below

## 3. Create the environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python --version
```

If PowerShell refuses to run the activation script, use `.\.venv311\Scripts\python.exe` in place of `python`.

Linux or macOS:

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
python --version
```

`python --version` must report 3.11.

## 4. Install dependencies

```bash
python -m pip install -r requirements.txt
python -m pip check
python scripts/smoke_test.py mcp
```

The last command checks the MCP stdio connection and needs no model.

## 5. Configure

```powershell
Copy-Item .env.example .env      # PowerShell
```

```bash
cp .env.example .env             # Linux or macOS
```

Edit `.env`. Do not commit it or share it.

| Variable | Required | Meaning |
| --- | --- | --- |
| `LLM_BASE_URL` | yes | Base URL of the service, for example `https://openrouter.ai/api/v1` or `http://localhost:11434/v1` for Ollama |
| `LLM_API_KEY` | for hosted services | API key. It is not logged or passed to the MCP servers |
| `LLM_MODEL` | yes | Model ID, as the service names it |
| `LLM_FALLBACK_MODEL` | no | Second model on the same URL and key. Empty means no fallback. It must differ from `LLM_MODEL` |
| `DATA_DB` | no | SQLite database. Empty means `data/saathi_mart.db` |
| `DOCS_DIR` | no | Folder of `KB-*.md` articles. Empty means `data/docs` |
| `LLM_MAX_TOKENS` | no | Output tokens per request, 256 to 16384. Empty means 2048 |
| `LLM_TIMEOUT_S` | no | Seconds allowed for each model request, a positive number. Empty means 60 |

A variable already set in the shell takes priority over `.env`. To set one for the current session only:

```powershell
$env:LLM_MODEL = "your-model-id"     # PowerShell
Remove-Item Env:LLM_MODEL            # undo
```

```bash
export LLM_MODEL=your-model-id       # Linux or macOS
unset LLM_MODEL                      # undo
```

Check that the model can make a tool call (sends 2 requests):

```bash
python scripts/smoke_test.py llm
```

This tests `LLM_MODEL` only and requires all of `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` to be non-empty (for Ollama, use any
placeholder key). To test the fallback model, set `LLM_MODEL` to it for one run.

## 6. Recommended free models

Through OpenRouter:

```
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=nvidia/nemotron-3.5-super-vl:free
LLM_FALLBACK_MODEL=meta/muse-ember-1.1:free
```

| Model | Verified live | Not verified |
| --- | --- | --- |
| `nvidia/nemotron-3.5-super-vl:free` | Tool calling; one full case (FIN_06: answered, INR 321, all 10 requests used) | The 20-case benchmark |
| `meta/muse-ember-1.1:free` | A tool call and use of its result | A full multi-agent case; takeover as fallback |

Free models can be withdrawn or rate limited at any time, and they share one daily request quota per account, so the fallback does
not give you more requests.

## 7. Run one case

Save one JSON object on one line, for example as `out/one.jsonl`. PowerShell:

```powershell
New-Item -ItemType Directory -Force out | Out-Null
'{"case_id": "T1", "input": {"text": "I am Rutuja Apte. The pomegranates in order O1108 were rotten.", "as_of": "2026-09-28T09:00:00+05:30"}}' | Set-Content -Encoding utf8 out/one.jsonl
python -m app.run --input out/one.jsonl --output out/one
Get-Content out/one/results.jsonl
```

Linux or macOS:

```bash
mkdir -p out
echo '{"case_id": "T1", "input": {"text": "I am Rutuja Apte. The pomegranates in order O1108 were rotten.", "as_of": "2026-09-28T09:00:00+05:30"}}' > out/one.jsonl
python -m app.run --input out/one.jsonl --output out/one
cat out/one/results.jsonl
```

The program takes only two options, `--input` and `--output`.

## 8. Run a file of cases

```bash
python -m app.run --input data/cases.jsonl --output out/run1
```

Cases run one after another. `results.jsonl` in the output folder is overwritten at the start of each run, so use a new folder
for results you want to keep. A summary with the number of model requests per case is printed at the end. A line that is not
valid JSON or has no `case_id` is reported and skipped, and a repeated `case_id` is processed once. The exit code is 2 if the
input file is missing, the model is not configured or an MCP server cannot start; otherwise it is 0, even if some cases abstain.

## 9. Write your own messages

```json
{"case_id": "T2", "input": {"text": "Main Varun Jadhav. Order O1127 ke kele sade hue the.", "as_of": "2026-10-14T09:00:00+05:30"}}
```

- `case_id` must be unique in the file.
- `text` is the customer's message, in English or Hinglish written in Latin script.
- `as_of` is the time of the request in ISO 8601. All refund windows are counted to this time. If it is missing, the current time
  is used; on the bundled data (delivered August to November 2026) that may put claims outside their window.
- Give an order ID and the customer's full name as stored. A name that does not match the order leads to a question. An order ID
  alone is accepted; this is an identification check, not authentication.
- State how many units are affected when an item has more than one, otherwise the program asks.

Order IDs, names and items can be looked up in the database with any SQLite browser.

## 10. Read the output

`results.jsonl` has one line per case:

```json
{"case_id": "...", "status": "...", "final_answer": {"category": "...", "priority": "...", "refund_eligible": true,
 "refund_amount_inr": 0, "kb_article_ids": [], "reply_draft": "..."}, "citations": []}
```

`traces/<case_id>.jsonl` records each step with `step`, `agent`, `event`, `tool`, `args`, `status` and `latency_ms`. Events are
`plan`, `delegate`, `tool_call`, `tool_result`, `final` and `error`. To find out why a case ended as it did, read the `reason`
in the last (`final`) line, then any `error` lines. The `final` line also lists every model request with its model and, for
failures, the `failure_kind`.

Traces contain the customer message and order data. Treat them as you would the database.

## 11. Statuses

| Status | Meaning | What to do |
| --- | --- | --- |
| `answered` | Resolved from the records. A refused refund is also `answered` | Review the reply draft |
| `needs_clarification` | Something is needed from the customer: which order, who they are or how many units | Send the question; submit the complete message as a new case |
| `abstained` | No reliable answer: unknown order, no supporting article, or a tool or model failure | Check the trace; handle manually |

## 12. Fields

- **category**: `late_delivery`, `damaged_item`, `missing_item`, `wrong_item`, `refund_status` or `other`.
- **priority**: `P1` must be escalated, `P2` a refund or replacement is due, `P3` information only. Clarifications and abstentions
  are `P3` by convention.
- **refund_eligible**: whether the claim qualifies under the refund rules.
- **refund_amount_inr**: the calculated amount, or `null`. Escalated claims show the amount but still need review.
- **kb_article_ids**: help articles supporting the answer.
- **reply_draft**: at most 100 words. It is a draft for a person to check.
- **citations**: the records and articles used, such as `orders:O1023`, `refunds:R0456` and `KB-007`.

The rules: perishable items within 48 hours of delivery and others within 7 days; a coupon is shared across items by price; the
delivery fee is returned only for a whole-order refund; valid Gold members get an instant wallet refund; a claim above INR 5,000,
or a 4th refund within 30 days, is escalated.

## 13. Benchmark and tests

Offline tests (no model calls):

```bash
python -m pytest tests/ -q         # or: make test
```

**Live evaluation** runs the 20 official cases through the configured model and scores them. It sends real requests (up to 200).

```bash
python -m eval.evaluate --run-dir out/benchmark --results out/benchmark/results.json
```

`make eval`, or `python -m eval.evaluate` with no options, does the same but **overwrites** the shipped evidence in
`eval/results.json` and `eval/run/`. Leave `DATA_DB` and `DOCS_DIR` empty for the benchmark: the expected answers apply only to
the bundled data. The exit code is 1 if any case failed for an infrastructure reason (the run is then incomplete) and 2 if the
model is not configured.

**Offline rescoring** recalculates the scores of a stored run without calling any model. It shows what that historical run
achieved, not how the current code or your model performs:

```bash
python -m eval.evaluate --score-only eval/run --results out/rescore.json
```

The shipped 20/20 result was produced with `openai/gpt-4o-mini` on an earlier revision. It does not validate the current code or
the free models. `README.md` gives the details.

## 14. Additional manual cases

`data/manual_cases.jsonl` holds 20 more cases (M01-M20), and `data/expected_ans.md` gives their expected answers and the commands
for running all of them or one of them. They are not part of the benchmark and have not been run against a live model. Compare the
results by eye; the scorer does not read the Markdown file.

## 15. Use another database and articles

The database needs these tables: `customers(customer_id, name, tier, tier_valid_until)`,
`orders(order_id, customer_id, delivered_at, status, coupon_inr, delivery_fee_inr)`,
`order_items(order_id, sku, name, perishable, qty, unit_price_inr)` and `refunds(refund_id, order_id, amount_inr, created_at)`.
`tier` is `gold`, `silver` or `standard`; `perishable` is 0 or 1; dates are ISO 8601 and read as IST when they have no offset.
Articles are files named `KB-001.md`, `KB-002.md` and so on.

```powershell
$env:DATA_DB = "C:\data\other.sqlite"; $env:DOCS_DIR = "C:\data\articles"
python -m app.run --input C:\data\cases.jsonl --output out/other
```

```bash
DATA_DB=/data/other.sqlite DOCS_DIR=/data/articles python -m app.run --input /data/cases.jsonl --output out/other
```

The database is opened read-only. A path that does not exist stops the run; the bundled data is never used instead.

To try this with a small generated dataset:

```powershell
python scripts/alt_demo.py out/alt
$env:DATA_DB = "out/alt/evaluator.sqlite"; $env:DOCS_DIR = "out/alt/docs"
python -m app.run --input out/alt/cases.jsonl --output out/alt/out
Remove-Item Env:DATA_DB, Env:DOCS_DIR
```

```bash
python scripts/alt_demo.py out/alt
DATA_DB=out/alt/evaluator.sqlite DOCS_DIR=out/alt/docs python -m app.run --input out/alt/cases.jsonl --output out/alt/out
```

## 16. Troubleshooting

| Symptom | Cause and action |
| --- | --- |
| `configuration error: missing settings: ...` and every case abstained | `LLM_BASE_URL` or `LLM_MODEL` is empty. Check that `.env` is in `section_a` |
| `configuration error: LLM_FALLBACK_MODEL must differ ...` | Both variables name the same model. Change or empty the fallback |
| `configuration error: LLM_TIMEOUT_S ...` or `LLM_MAX_TOKENS ...` | Use a positive number of seconds, or 256 to 16384 tokens, or leave the variable empty |
| HTTP 401 or 403 in the trace | Wrong, expired or unauthorised key. The fallback is not used |
| HTTP 402, `model account problem` | No credit, or the token limit is too high for the balance. Add credit or lower `LLM_MAX_TOKENS`. With a fallback, it is tried first |
| HTTP 429 | A rate limit. A limit on one model switches to the fallback. A shared per-minute limit: wait and rerun. A daily account quota: wait for the reset; changing model does not help |
| HTTP 404 or 400, "model not found" or unavailable model | Check the model ID. These errors do **not** activate the fallback, so change `LLM_MODEL` |
| HTTP 5xx or connection error | Provider or network fault. Retried once or sent to the fallback; rerun later |
| `no complete response within ...s` | Raise `LLM_TIMEOUT_S` or use a faster model |
| `reply was cut off by the output-token limit` | Raise `LLM_MAX_TOKENS` |
| `MCP startup failed: ... DATA_DB does not exist` or a `DOCS_DIR` message | Fix or unset the variable. `DOCS_DIR` must contain `KB-*.md` files |
| Many claims refused as outside the window | Check `as_of` |
| `ModuleNotFoundError` | Activate the environment and run from `section_a` |

## 17. Limits and known limitations

**Request limit and fallback.** Each case may send at most 10 model requests, counting planning, tool turns, retries, fallback
attempts and the final review. A failed planning or specialist request is retried once; a failed final review is not, and the
answer is then built from the records with a template reply. With a fallback configured, a rate limit on the model, a server
or connection error, a timeout or HTTP 402 sends the same conversation once to the second model, and the failed model is skipped
for 120 seconds (after a 402, for the rest of the run). Authentication errors, invalid requests, cut-off replies and account
quota limits do not switch. When retries are exhausted the case abstains; when the request limit is reached, the answer is
built from whatever evidence was collected, or the case abstains.

**Limitations.**

- The historical 20/20 is an internal regression result on cases used during development. Accuracy on unseen messages has not
  been measured.
- The current code and free models have not been benchmarked. Live fallback between models has not been observed.
- Models without tool calling do not work, and other models may follow the prompts less well. Ollama has not been run live.
- Refund records hold only an order-level amount, so the program cannot tell which item an earlier refund was for. It only caps
  new refunds at what is left of the amount paid.
- Retrieval is keyword based, with a limited Hinglish vocabulary. An irrelevant article can occasionally be cited.
- Protection against instructions hidden in messages or articles has been shown on a few examples only. It is not complete.
- A name plus order ID is not authentication. The reply check removes another customer's name only when that customer's
  record was read during the same case.
