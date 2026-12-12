# Diagnostic: incomplete run stopped by HTTP 402 (not a benchmark)

Revision e860747, model openai/gpt-4o-mini, previous OpenRouter account (free tier, total_credits 0).
G01 completed and passed; G02 hit HTTP 402 at its 4th request; G03-G20 were never sent.
`results.json` has `evaluation_complete: false` and 19 infrastructure failures. Its scores measure the outage,
not the system. Kept only to document the infrastructure failure. Never combine with the final benchmark.
