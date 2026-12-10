#!/usr/bin/env python
"""Exact and lexical near-duplicate detection within and across splits, plus a blocklist of texts that must never
enter the dataset (Phase 01 diagnostic examples, prompt/example texts).

  python scripts/deduplicate_dataset.py --profile final            # writes <data>/audit/dedup_report.json + .csv

Method (documented limitations):
- exact: identical text after normalization (NFKC, lowercase, punctuation removed, whitespace collapsed). DETERMINISTIC.
- near: Jaccard similarity of word 3-shingle sets. LEXICAL HEURISTIC: catches copy/paste and light paraphrase;
  it cannot detect semantic paraphrases with different wording, and similar-but-legitimate messages can score
  high. Pairs >= review_threshold are listed for HUMAN review; nothing is auto-deleted.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset_io import load_profile  # noqa: E402
from src.schema import SPLITS, read_jsonl  # noqa: E402
from src.text_utils import jaccard, normalize_for_dup, word_shingles  # noqa: E402

ASSIGNMENT_PROMPT_EXAMPLE = (
    "Hello team, maine kal order O7821 place kiya tha Lucknow mein. Usme jo basmati rice ka packet tha woh damaged "
    "condition mein deliver hua. I paid Rs. 450 for that item and I am really disappointed with the service. "
    "Please resolve this issue.")


def blocklist_texts() -> list[tuple[str, str]]:
    out = [("assignment_prompt_example", ASSIGNMENT_PROMPT_EXAMPLE)]
    try:
        from scripts.gpu_smoke_test import DIAG_EXAMPLES
        out += [(f"phase01_diag_{i}", t) for i, (t, _) in enumerate(DIAG_EXAMPLES)]
    except Exception as e:  # noqa: BLE001 - a missing blocklist must be visible, not silent
        raise RuntimeError(f"could not load Phase 01 diagnostic examples for the blocklist: {e}") from e
    return out


def exact_duplicates(records: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[normalize_for_dup(r["input"])].append(r)
    pairs = []
    for rs in groups.values():
        for a, b in combinations(rs, 2):
            pairs.append({"a": a["id"], "b": b["id"], "split_a": a["split"], "split_b": b["split"],
                          "kind": "exact", "score": 1.0, "cross_split": a["split"] != b["split"]})
    return pairs


def near_duplicates(records: list[dict], n: int, threshold: float, max_df: int = 200) -> list[dict]:
    """Candidate pairs via an inverted index over shingles (very common shingles are skipped for candidate
    generation only), then exact Jaccard on full shingle sets."""
    sh = {r["id"]: word_shingles(r["input"], n) for r in records}
    by_id = {r["id"]: r for r in records}
    index: dict[tuple, list[str]] = defaultdict(list)
    for rid, s in sh.items():
        for g in s:
            index[g].append(rid)
    cand: set[tuple[str, str]] = set()
    for g, ids in index.items():
        if 1 < len(ids) <= max_df:
            for a, b in combinations(sorted(ids), 2):
                cand.add((a, b))
    out = []
    for a, b in sorted(cand):
        if normalize_for_dup(by_id[a]["input"]) == normalize_for_dup(by_id[b]["input"]):
            continue  # reported as exact
        j = jaccard(sh[a], sh[b])
        if j >= threshold:
            out.append({"a": a, "b": b, "split_a": by_id[a]["split"], "split_b": by_id[b]["split"], "kind": "near",
                        "score": round(j, 4), "cross_split": by_id[a]["split"] != by_id[b]["split"]})
    return sorted(out, key=lambda x: -x["score"])


def blocklist_hits(records: list[dict], n: int, threshold: float) -> list[dict]:
    hits = []
    for name, text in blocklist_texts():
        bs, bn = word_shingles(text, n), normalize_for_dup(text)
        for r in records:
            j = 1.0 if normalize_for_dup(r["input"]) == bn else jaccard(bs, word_shingles(r["input"], n))
            if j >= threshold:
                hits.append({"id": r["id"], "split": r["split"], "blocklist": name, "score": round(j, 4)})
    return hits


def load_split_records(layout) -> list[dict]:
    recs = []
    for split in SPLITS:
        p = layout.split_file(split)
        if p.exists():
            for _, obj, err in read_jsonl(p):
                if not err and isinstance(obj, dict) and isinstance(obj.get("input"), str):
                    recs.append({"id": obj.get("id"), "input": obj["input"], "split": split})
    return recs


def run(records: list[dict], cfg: dict) -> dict:
    d = cfg["dedup"]
    near = near_duplicates(records, d["shingle_n"], d["review_threshold"])
    return {
        "method": {"normalization": "NFKC+lower+strip punctuation", "near": f"Jaccard word {d['shingle_n']}-shingles",
                   "review_threshold": d["review_threshold"], "high_threshold": d["high_threshold"]},
        "n_records": len(records),
        "exact": exact_duplicates(records),
        "near_high": [p for p in near if p["score"] >= d["high_threshold"]],
        "near_review": [p for p in near if p["score"] < d["high_threshold"]],
        "blocklist_hits": blocklist_hits(records, d["shingle_n"], d["review_threshold"]),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", default="final")
    p.add_argument("--data-root", default=None)
    a = p.parse_args(argv)
    cfg, _, _, layout = load_profile(a.profile, a.data_root)
    recs = load_split_records(layout)
    rep = run(recs, cfg)
    layout.audit_dir.mkdir(parents=True, exist_ok=True)
    (layout.audit_dir / "dedup_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    text = {r["id"]: r["input"] for r in recs}
    with open(layout.audit_dir / "dedup_pairs_for_review.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "score", "cross_split", "id_a", "id_b", "text_a", "text_b", "reviewer_decision", "notes"])
        for pr in rep["exact"] + rep["near_high"] + rep["near_review"]:
            w.writerow([pr["kind"], pr["score"], pr["cross_split"], pr["a"], pr["b"], text[pr["a"]], text[pr["b"]], "", ""])
    summary = {k: len(v) for k, v in rep.items() if isinstance(v, list)}
    summary["cross_split_exact"] = sum(p["cross_split"] for p in rep["exact"])
    summary["cross_split_near_high"] = sum(p["cross_split"] for p in rep["near_high"])
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
