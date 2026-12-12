# FIN_06 live acceptance case

One end-to-end run on the current application code, kept as evidence. It is a single case, not a benchmark.

| Item | Value |
| --- | --- |
| Run by | The project owner, 12 December 2026; output files written 16:15 IST |
| Code | Commit `9d0cef1` (16:11 IST). Later commits change no runtime code. Established from file times, not recorded in the output |
| Model | `nvidia/nemotron-3.5-super-vl:free` for all 10 requests (as reported by the provider); fallback not used |
| Result | `answered`, `P2`, eligible, INR 321 (whole order including the delivery fee), 10 of 10 requests, no failed request |
| Citations | `orders:O1004`, `KB-006`, `KB-029`, `KB-013`. No refund record created after `as_of` is used |

`cases.jsonl` is the input; `out/` holds the unchanged result and trace files. An earlier run of this case, before the
point-in-time fix, answered INR 249.55.
