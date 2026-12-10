#!/usr/bin/env python
"""Validate the assignment dataset files (data/{train,validation,test}.jsonl).

  python scripts/validate_dataset.py --profile final [--accepted-pairs reviewed_ok_pairs.txt]

Report sections are kept separate on purpose:
  deterministic_errors   -> rule violations; exit code 1 if any (schema, ids, length, grounding, leakage, sizes,
                            exact duplicates, cross-split high-similarity pairs, family isolation, blocklist)
  heuristic_warnings     -> signals for human review only (language markers, intent/sentiment cue words,
                            near-duplicates within a split, distribution drift)
  human_judgment_required-> what no automated check can establish (label correctness, naturalness)
Passing validation does NOT prove the labels are semantically correct.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.deduplicate_dataset import run as run_dedup  # noqa: E402
from src.dataset_io import load_profile  # noqa: E402
from src.schema import INTENTS, SPLITS, read_jsonl, validate_record  # noqa: E402
from src.text_utils import DEVANAGARI, amount_grounded, find_span, guess_language, label_leaks, word_count  # noqa: E402

INTENT_CUES = {  # HEURISTIC: absence of every cue only flags a record for review
    "late_delivery": r"late|delay|not (yet )?(been )?(delivered|arrived|received|reached|come)|still (not|waiting)|abhi tak|"
                     r"nahi (aaya|aayi|mila|pahunch)|nhi aaya|stuck|pending|kab (tak|aayega)|where is|kahan hai|"
                     r"postpone|reschedul|out for delivery|never (came|arrived)|delivered.*(not|never)|"
                     r"(hasn'?t|has not|haven'?t|have not|not) (yet )?(reached|arrived|come|been delivered)",
    "missing_item": r"missing|not (in|inside)|only \d|didn'?t (get|receive)|did not (get|receive)|nahi (mila|tha|thi)|"
                    r"gayab|empty|short|less|kam|without|absent|not there|one (less|short)|except|but (no|not) |didn'?t come",
    "damaged_item": r"damag|broken|break|leak|crack|spoil|expired|rotten|torn|defect|not working|doesn'?t work|"
                    r"dead|toot|tuta|toota|tooti|kharab|phat|dent|crush|stain|spill|faulty|tamper|sad|ganda|switch on",
    "wrong_item": r"wrong|instead|different|galat|someone else|another|not what i ordered|not the one|dusra|"
                  r"size|colou?r|variant|flavou?r|model|mismatch",
    "refund_status": r"refund|money back|paisa wapas|paise wapas|credited|credit|reimburs|amount back",
    "payment_issue": r"pay|debit|deduct|charged|charge|upi|card|wallet|emi|cod|cash on delivery|transaction|kat gaya|"
                     r"kata|kat gaye|bank|declin|failed",
    "cancel_order": r"cancel",
}
NEG_CUES = r"worst|pathetic|terrible|horrible|disgust|useless|bakwas|ghatiya|bekaar|bekar|never again|fed up|" \
           r"frustrat|angry|disappoint|unacceptable|ridiculous|irritat|pareshan|very bad|cheat|fraud"
POS_CUES = r"thank|thanks|great|excellent|amazing|awesome|love|happy|appreciat|wonderful|shukriya|dhanyavaad|badhiya|mast"


def validate(profile: str, data_root: str | None, accepted_pairs: set[tuple[str, str]]) -> dict:
    cfg, _, prof, layout = load_profile(profile, data_root)
    errors: list[str] = []
    warns: list[str] = []
    records: list[dict] = []
    ids: dict[str, str] = {}
    for split in SPLITS:
        p = layout.split_file(split)
        if not p.exists():
            errors.append(f"{split}: file missing ({p})")
            continue
        for ln, obj, err in read_jsonl(p):
            where = f"{split}:{ln}"
            if err:
                errors.append(f"{where}: {err}")
                continue
            for e in validate_record(obj):
                errors.append(f"{where}: {e}")
            if not isinstance(obj, dict) or not isinstance(obj.get("input"), str) or not isinstance(obj.get("output"), dict):
                continue
            rid = obj.get("id")
            if rid in ids:
                errors.append(f"{where}: duplicate id {rid!r} (also in {ids[rid]})")
            ids[rid] = where
            text, out = obj["input"], obj["output"]
            n = word_count(text)
            if not 30 <= n <= 120:
                errors.append(f"{where} {rid}: word count {n} outside 30-120")
            if DEVANAGARI.search(text):
                errors.append(f"{where} {rid}: Devanagari script")
            if leaks := label_leaks(text):
                errors.append(f"{where} {rid}: label/metadata leakage {leaks}")
            for f in ("order_id", "product_name", "city"):
                v = out.get(f)
                if isinstance(v, str) and find_span(text, v) is None:
                    errors.append(f"{where} {rid}: {f}={v!r} not grounded in input")
            amt = out.get("amount_inr")
            if isinstance(amt, (int, float)) and not isinstance(amt, bool) and not amount_grounded(text, amt):
                errors.append(f"{where} {rid}: amount_inr={amt} not grounded in input")
            records.append({"id": rid, "split": split, "input": text, "output": out})
    # sizes and balance
    counts = Counter(r["split"] for r in records)
    for split in SPLITS:
        minimum = cfg["assignment_minimums"][split] if prof["name"] == "final" else 0
        if counts[split] < minimum:
            errors.append(f"{split}: {counts[split]} records < assignment minimum {minimum}")
        if counts[split] != prof["sizes"][split]:
            warns.append(f"{split}: {counts[split]} records != target {prof['sizes'][split]}")
        ic = Counter(r["output"].get("intent") for r in records if r["split"] == split)
        missing_int = [i for i in INTENTS if ic[i] == 0]
        if missing_int:
            errors.append(f"{split}: intents with zero records {missing_int}")
        if counts[split] and len(set(ic.values())) > 1:
            warns.append(f"{split}: intent counts not balanced {dict(ic)}")
    # duplicates / leakage
    dd = run_dedup(records, cfg)
    for pr in dd["exact"]:
        errors.append(f"exact duplicate {'ACROSS splits' if pr['cross_split'] else 'within split'}: {pr['a']} ~ {pr['b']}")
    for pr in dd["near_high"]:
        key = tuple(sorted((pr["a"], pr["b"])))
        msg = f"near-duplicate {pr['score']}: {pr['a']} ~ {pr['b']}"
        if pr["cross_split"] and key not in accepted_pairs:
            errors.append(f"{msg} ACROSS splits (blocking until reviewed; list in --accepted-pairs if distinct)")
        else:
            warns.append(msg + (" (reviewed: accepted)" if key in accepted_pairs else " (within split)"))
    for pr in dd["near_review"]:
        warns.append(f"similar pair for review {pr['score']}: {pr['a']} ~ {pr['b']}"
                     f"{' ACROSS splits' if pr['cross_split'] else ''}")
    for h in dd["blocklist_hits"]:
        errors.append(f"{h['id']}: matches blocklisted text {h['blocklist']} (score {h['score']})")
    # metadata-based checks (internal files; absent => explicitly reported as not checked)
    meta: dict[str, dict] = {}
    for split in SPLITS:
        mp = layout.meta_file(split)
        if mp.exists():
            for _, m, err in read_jsonl(mp):
                if not err:
                    meta[m["id"]] = m
    fam_splits: dict[str, set] = defaultdict(set)
    lang_disagree = []
    h = cfg["hinglish_heuristic"]
    if not meta:
        warns.append("metadata files absent: family isolation and language-target checks NOT performed")
    for r in records:
        m = meta.get(r["id"])
        if meta and m is None:
            errors.append(f"{r['id']}: no metadata row")
            continue
        if m:
            fam_splits[m["family_id"]].add(r["split"])
            g = guess_language(r["input"], h["hinglish_min_markers"], h["hinglish_min_ratio"], h["english_max_markers"])
            if g != m["language"]:
                lang_disagree.append(r["id"])
    for fam, sp in fam_splits.items():
        if len(sp) > 1:
            errors.append(f"scenario family {fam} appears in several splits {sorted(sp)}")
    if meta:
        for split in SPLITS:
            rs = [r for r in records if r["split"] == split and r["id"] in meta]
            if rs:
                frac = sum(meta[r["id"]]["language"] == "hinglish" for r in rs) / len(rs)
                if abs(frac - cfg["language"]["hinglish_fraction"]) > max(0.02, 1 / len(rs)):  # rounding on tiny splits
                    warns.append(f"{split}: Hinglish fraction {frac:.3f} deviates from target")
        if lang_disagree:
            warns.append(f"HEURISTIC language marker disagreement on {len(lang_disagree)} records "
                         f"(first: {lang_disagree[:10]})")
    # heuristic semantic cue checks
    cue_flags = []
    for r in records:
        t, o = r["input"].lower(), r["output"]
        pat = INTENT_CUES.get(o.get("intent"))
        if pat and not re.search(pat, t):
            cue_flags.append(f"{r['id']}: no {o['intent']} cue word")
        if o.get("sentiment") == "positive" and re.search(NEG_CUES, t) and not re.search(POS_CUES, t):
            cue_flags.append(f"{r['id']}: positive label but only negative cue words")
        if o.get("sentiment") == "neutral" and re.search(NEG_CUES, t):
            cue_flags.append(f"{r['id']}: neutral label but negative cue words present")
    warns += [f"HEURISTIC {c}" for c in cue_flags]
    return {
        "profile": prof["name"], "data_root": str(layout.root), "counts": dict(counts),
        "deterministic_errors": errors, "heuristic_warnings": warns,
        "human_judgment_required": [
            "intent/sentiment correctness and the primary-intent choice for multi-issue messages",
            "entity role correctness (delivery city vs other city, target amount vs fee/discount, ordered vs received product)",
            "naturalness, Hinglish authenticity, and absence of semantic paraphrases across splits",
            ">= 100 records must be inspected by the developer (assignment); see scripts/prepare_manual_audit.py"],
        "summary": {"errors": len(errors), "warnings": len(warns), "near_review_pairs": len(dd["near_review"]),
                    "language_disagreements": len(lang_disagree), "cue_flags": len(cue_flags)},
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", default="final")
    p.add_argument("--data-root", default=None)
    p.add_argument("--accepted-pairs", default=None, help="file: one 'id_a id_b' per line, reviewed as distinct")
    p.add_argument("--report", default=None, help="default: <data>/audit/validation_report.json")
    a = p.parse_args(argv)
    acc: set[tuple[str, str]] = set()
    if a.accepted_pairs:
        for line in Path(a.accepted_pairs).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                acc.add(tuple(sorted(parts[:2])))
    rep = validate(a.profile, a.data_root, acc)
    _, _, _, layout = load_profile(a.profile, a.data_root)
    out = Path(a.report) if a.report else layout.audit_dir / "validation_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"counts": rep["counts"], **rep["summary"]}))
    for e in rep["deterministic_errors"][:30]:
        print("ERROR  ", e)
    for w in rep["heuristic_warnings"][:15]:
        print("WARN   ", w)
    print(f"report: {out}")
    return 1 if rep["deterministic_errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
