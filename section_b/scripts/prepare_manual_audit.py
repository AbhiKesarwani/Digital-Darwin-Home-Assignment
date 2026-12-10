#!/usr/bin/env python
"""Human audit support (the developer performs the review; this tool never fills in decisions).

  python scripts/prepare_manual_audit.py sample --profile final --n 120      # -> data/audit/manual_audit_sheet.csv
  python scripts/prepare_manual_audit.py summarize --profile final --sheet data/audit/manual_audit_sheet.csv

sample: reproducible stratified sample covering every split x intent, both languages, hard-boundary subtypes and
edge cases. Sheet columns: audit_id, record_id, split, language, edge_cases, hard_boundary, message,
expected_<6 fields>, reviewed_<6 fields>, decision (accept|correct|reject), error_category, reviewer, review_date, notes.
summarize: checks the sheet is genuinely filled (blank rows are NOT counted as reviewed), reports agreement and
error categories, and writes overrides.jsonl (for 'correct') and rejected_ids.txt (for 'reject') for build_splits.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset_io import load_profile  # noqa: E402
from src.schema import INTENTS, OUTPUT_FIELDS, SPLITS, read_jsonl, validate_record  # noqa: E402

DECISIONS = ("accept", "correct", "reject")
ERROR_CATEGORIES = ("none", "intent_wrong", "sentiment_wrong", "order_id_wrong", "product_wrong", "city_wrong",
                    "amount_wrong", "entity_hallucinated", "entity_missed", "language_mismatch", "unnatural_text",
                    "ambiguous_message", "duplicate_or_template", "other")
COLUMNS = (["audit_id", "record_id", "split", "language", "edge_cases", "hard_boundary", "message"]
           + [f"expected_{f}" for f in OUTPUT_FIELDS] + [f"reviewed_{f}" for f in OUTPUT_FIELDS]
           + ["decision", "error_category", "reviewer", "review_date", "notes"])


def _cell(v) -> str:
    return "null" if v is None else str(v)


def _parse(field: str, s: str):
    s = s.strip()
    if s.lower() in ("null", "none", ""):
        return None
    if field == "amount_inr":
        f = float(s.replace(",", ""))
        return int(f) if f == int(f) else f
    return s


def load_all(layout) -> list[dict]:
    recs = []
    for split in SPLITS:
        if not layout.split_file(split).exists():
            continue
        meta = {}
        if layout.meta_file(split).exists():
            meta = {m["id"]: m for _, m, e in read_jsonl(layout.meta_file(split)) if not e}
        for _, o, e in read_jsonl(layout.split_file(split)):
            if not e:
                recs.append({**o, "split": split, "meta": meta.get(o["id"], {})})
    return recs


def stratified_sample(recs: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in recs:
        strata[(r["split"], r["output"]["intent"])].append(r)
    for v in strata.values():
        rng.shuffle(v)
        v.sort(key=lambda r: r["meta"].get("language") == "english")  # alternate languages: hinglish first...
    keys = sorted(strata)
    chosen: list[dict] = []
    seen: set[str] = set()

    def take(r):
        if r["id"] not in seen:
            seen.add(r["id"])
            chosen.append(r)

    # 1) round-robin over split x intent strata, alternating language within each stratum
    per = max(1, n // max(len(keys), 1))
    for k in keys:
        pool = strata[k]
        hi = [r for r in pool if r["meta"].get("language") == "hinglish"]
        en = [r for r in pool if r["meta"].get("language") != "hinglish"]
        for i in range(per):
            src = (hi if i % 2 == 0 else en) or (en or hi)
            if src:
                take(src.pop(0))
    # 2) make sure every edge-case type and hard-boundary subtype is represented at least twice
    rest = [r for r in recs if r["id"] not in seen]
    rng.shuffle(rest)
    for et in sorted({e for r in recs for e in r["meta"].get("edge", [])} | {"hard_boundary"}):
        have = sum(1 for r in chosen if (r["meta"].get("hard_boundary") if et == "hard_boundary" else et in r["meta"].get("edge", [])))
        for r in rest:
            if have >= 2:
                break
            if (r["meta"].get("hard_boundary") if et == "hard_boundary" else et in r["meta"].get("edge", [])) and r["id"] not in seen:
                take(r)
                have += 1
    # 3) top up randomly to n
    for r in rest:
        if len(chosen) >= n:
            break
        take(r)
    rng.shuffle(chosen)  # review order must not reveal strata
    return chosen


def cmd_sample(a) -> int:
    cfg, _, prof, layout = load_profile(a.profile, a.data_root)
    recs = load_all(layout)
    if not recs:
        print("no built split files; run build_splits.py first", file=sys.stderr)
        return 2
    sample = stratified_sample(recs, a.n, prof["seed"] + 77)
    out = Path(a.out) if a.out else layout.audit_dir / "manual_audit_sheet.csv"
    if out.exists() and not a.force:
        print(f"{out} exists (it may contain review work); refusing to overwrite. Use --out or --force.", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:  # BOM so Excel shows Hinglish/₹ correctly
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for i, r in enumerate(sample, 1):
            row = {"audit_id": f"A{i:03d}", "record_id": r["id"], "split": r["split"],
                   "language": r["meta"].get("language", "?"), "edge_cases": ";".join(r["meta"].get("edge", [])),
                   "hard_boundary": r["meta"].get("hard_boundary", ""), "message": r["input"]}
            row.update({f"expected_{k}": _cell(r["output"][k]) for k in OUTPUT_FIELDS})
            row.update({f"reviewed_{k}": "" for k in OUTPUT_FIELDS})
            row.update({"decision": "", "error_category": "", "reviewer": "", "review_date": "", "notes": ""})
            w.writerow(row)
    cov = Counter((r["split"], r["output"]["intent"]) for r in sample)
    print(json.dumps({"written": str(out), "n": len(sample), "splits": dict(Counter(r["split"] for r in sample)),
                      "languages": dict(Counter(r["meta"].get("language") for r in sample)),
                      "min_per_split_x_intent": min(cov[(s, i)] for s in SPLITS for i in INTENTS) if sample else 0}))
    return 0


def cmd_summarize(a) -> int:
    _, _, _, layout = load_profile(a.profile, a.data_root)
    with open(a.sheet, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    reviewed, problems = [], []
    for r in rows:
        dec = r.get("decision", "").strip().lower()
        if not dec:
            continue  # NOT reviewed; never counted
        if dec not in DECISIONS:
            problems.append(f"{r['audit_id']}: decision {dec!r} not in {DECISIONS}")
            continue
        if not r.get("reviewer", "").strip() or not r.get("review_date", "").strip():
            problems.append(f"{r['audit_id']}: reviewer and review_date are required for a reviewed row")
            continue
        if r.get("error_category", "").strip() and r["error_category"].strip() not in ERROR_CATEGORIES:
            problems.append(f"{r['audit_id']}: unknown error_category {r['error_category']!r}")
        reviewed.append(r)
    overrides, rejected, agree = [], [], Counter()
    for r in reviewed:
        exp = {k: _parse(k, r[f"expected_{k}"]) for k in OUTPUT_FIELDS}
        rev_raw = {k: r[f"reviewed_{k}"].strip() for k in OUTPUT_FIELDS}
        if r["decision"].strip().lower() == "correct":
            if any(v == "" for v in rev_raw.values()):
                problems.append(f"{r['audit_id']}: 'correct' needs all six reviewed_ fields filled (write null for absent)")
                continue
            new = {k: _parse(k, rev_raw[k]) for k in OUTPUT_FIELDS}
            errs = validate_record({"id": r["record_id"], "input": r["message"], "output": new})
            if errs:
                problems.append(f"{r['audit_id']}: corrected output invalid: {errs}")
                continue
            overrides.append({"id": r["record_id"], "output": new, "reason": f"manual audit {r['audit_id']} by {r['reviewer']}"})
        elif r["decision"].strip().lower() == "reject":
            rejected.append(r["record_id"])
        for k in OUTPUT_FIELDS:  # agreement only where the reviewer wrote an independent value
            if rev_raw[k] != "":
                agree[(k, _parse(k, rev_raw[k]) == exp[k])] += 1
    layout.audit_dir.mkdir(parents=True, exist_ok=True)
    with open(layout.audit_dir / "overrides.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for o in overrides:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    (layout.audit_dir / "rejected_ids.txt").write_text("\n".join(rejected) + ("\n" if rejected else ""), encoding="utf-8")
    summ = {"rows_in_sheet": len(rows), "rows_reviewed": len(reviewed),
            "rows_blank_not_reviewed": sum(1 for r in rows if not r.get("decision", "").strip()),
            "decisions": dict(Counter(r["decision"].strip().lower() for r in reviewed)),
            "error_categories": dict(Counter(r["error_category"].strip() or "none" for r in reviewed)),
            "field_agreement": {k: {"agree": agree[(k, True)], "disagree": agree[(k, False)]} for k in OUTPUT_FIELDS},
            "meets_assignment_100_rows": len(reviewed) >= 100 and not problems,
            "problems": problems}
    (layout.audit_dir / "manual_audit_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summ, indent=1, ensure_ascii=False))
    return 1 if problems else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--profile", default="final")
    s.add_argument("--data-root", default=None)
    s.add_argument("--n", type=int, default=120)
    s.add_argument("--out", default=None)
    s.add_argument("--force", action="store_true")
    m = sub.add_parser("summarize")
    m.add_argument("--profile", default="final")
    m.add_argument("--data-root", default=None)
    m.add_argument("--sheet", required=True)
    a = p.parse_args(argv)
    return cmd_sample(a) if a.cmd == "sample" else cmd_summarize(a)


if __name__ == "__main__":
    sys.exit(main())
