# Live acceptance runs on the current application code

Two single-case runs made by the project owner on 12 December 2026 with `nvidia/nemotron-3.5-super-vl:free` through
OpenRouter. The application code was that of commit `9d0cef1`; later commits change no runtime behaviour. They are spot
checks, not a benchmark. Each folder holds the input (`cases.jsonl`) and the unchanged output (`out/`).

| Folder | Case | Outcome | Model requests |
| --- | --- | --- | --- |
| `fin_06/` (16:15 IST) | Whole-order damage claim on O1004 with `as_of` before a later refund on that order | `answered`, P2, INR 321 including the delivery fee; cites `orders:O1004`, `KB-006`, `KB-029`, `KB-013`. Before the point-in-time fix the same case answered INR 249.55, because a refund created after `as_of` was counted | 10 of 10, none failed |
| `g01_quota_review/` (18:30 IST) | Official case G01 | Requests 1-9 succeeded. Request 10, the final review, failed with HTTP 429 `free-models-per-day` (an account quota, which does not switch models). The answer was built from the evidence already collected: `answered`, P2, INR 77.50, the expected G01 result, with a template reply | 10 of 10, the last failed |

Provenance is established from file times and the commit log; the output files do not record a commit.
