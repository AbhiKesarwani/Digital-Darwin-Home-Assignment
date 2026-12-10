#!/usr/bin/env python
"""Freeze the final dataset: SHA-256 of every split and evidence file + a manifest; `--verify` re-checks later.

  python scripts/freeze_dataset.py --profile final            # writes data/DATASET_MANIFEST.json
  python scripts/freeze_dataset.py --profile final --verify   # exit 0 only if every hash still matches

The manifest states how the labels were produced (AI-assisted human verification of a 121-record sample, NOT
independent human annotation) and that audit agreement is not model accuracy.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset_io import load_profile, sha256_file  # noqa: E402

SPLITS = ("train", "validation", "test")
EVIDENCE = ["audit/manual_audit_sheet.csv", "audit/overrides.jsonl", "audit/rejected_ids.txt", "audit/manual_audit_summary.json",
            "audit/human_corrections_log.json", "audit/ai_suggestions.json", "audit/validation_report.json",
            "audit/dedup_report.json", "audit/analysis.json", "audit/semantic_audit_automated.json",
            "raw/generated.jsonl", "batches/generation_manifest.json"]


def collect(root: Path) -> dict:
    files = {f"{s}.jsonl": sha256_file(root / f"{s}.jsonl") for s in SPLITS}
    files.update({f"metadata/{s}.meta.jsonl": sha256_file(root / "metadata" / f"{s}.meta.jsonl") for s in SPLITS})
    for e in EVIDENCE:
        if (root / e).exists():
            files[e] = sha256_file(root / e)
    return files


def stats(root: Path) -> dict:
    out = {}
    for s in SPLITS:
        rows = [json.loads(x) for x in (root / f"{s}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        out[s] = {"records": len(rows), "intent": dict(Counter(r["output"]["intent"] for r in rows)),
                  "sentiment": dict(Counter(r["output"]["sentiment"] for r in rows)),
                  "null_rate": {f: round(sum(r["output"][f] is None for r in rows) / len(rows), 3)
                                for f in ("order_id", "product_name", "city", "amount_inr")}}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="final")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args(argv)
    _, _, _, layout = load_profile(a.profile, a.data_root)
    root = layout.root
    mp = root / "DATASET_MANIFEST.json"
    if a.verify:
        m = json.loads(mp.read_text(encoding="utf-8"))
        bad = [k for k, h in m["sha256"].items() if not (root / k).exists() or sha256_file(root / k) != h]
        print(json.dumps({"checked": len(m["sha256"]), "mismatch": bad}))
        return 1 if bad else 0
    sheet = list(csv.DictReader(open(root / "audit" / "manual_audit_sheet.csv", encoding="utf-8-sig")))
    dec = Counter(r["decision"] for r in sheet)
    if "" in dec or set(dec) - {"accept", "correct", "reject"}:
        print("refusing to freeze: audit sheet has undecided rows", file=sys.stderr)
        return 2
    s = stats(root)
    if [s[x]["records"] for x in SPLITS] != [1600, 240, 240]:
        print("refusing to freeze: split sizes are not 1600/240/240", file=sys.stderr)
        return 2
    manifest = {
        "dataset": "Digital Darwin Section B — Hinglish/English order-complaint extraction",
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "profile": a.profile, "splits": s,
        "sha256": collect(root),
        "generation": "messages written directly by Claude Code (claude-sonnet-5-5); labels from seeded scenarios; see raw/generated.jsonl and batches/generation_manifest.json",
        "human_audit": {
            "kind": "AI-assisted human verification of a stratified 121-record sample (AI-suggested annotations shown beside the original expected labels; reviewer confirmed or edited). NOT independent human annotation from scratch, and NOT a review of all 2,080 records.",
            "reviewer": sorted({r["reviewer"] for r in sheet}), "review_dates": sorted({r["review_date"] for r in sheet}),
            "decisions": dict(dec), "original_label_acceptance": round(dec["accept"] / len(sheet), 4),
            "correction_rate": round(dec["correct"] / len(sheet), 4),
            "caveat": "The audit acceptance rate describes label agreement on a sample; it is not model accuracy and not an estimate of correctness for the unaudited 1,959 records."},
        "rebuild_command": "python scripts/build_splits.py --profile final --overrides data/audit/overrides.jsonl --exclude data/audit/rejected_ids.txt",
        "verify_command": "python scripts/freeze_dataset.py --profile final --verify",
        "known_residual_risks": ["sentiment boundary ambiguity in unaudited records (see docs/HUMAN_AUDIT_REPORT.md)",
                                 "two unaudited records may carry a transit-hub city: ddb-train-00872, ddb-train-01430",
                                 "lexical (not semantic) deduplication", "single reviewer"]}
    mp.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(mp), "files_hashed": len(manifest["sha256"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
