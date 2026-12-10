#!/usr/bin/env python
"""Support for the Phase 03 semantic audit (AUTOMATED helper; semantic judgement itself is LLM-assisted, NOT human).

  python scripts/semantic_audit_support.py --profile final flagged   # print flagged records (label + text) for reading
  python scripts/semantic_audit_support.py --profile final checks    # family isolation, language-from-text, repetition, provenance

`checks` writes data/audit/semantic_audit_automated.json. Never modifies datasets.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.validate_dataset import INTENT_CUES, NEG_CUES, POS_CUES  # noqa: E402
from src.dataset_io import load_profile  # noqa: E402
from src.text_utils import guess_language, hindi_marker_stats  # noqa: E402

SPLITS = ("train", "validation", "test")


def load(profile):
    cfg, _, prof, layout = load_profile(profile, None)
    recs, meta = {}, {}
    for s in SPLITS:
        for l in layout.split_file(s).read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                r["split"] = s
                recs[r["id"]] = r
        mp = layout.root / "metadata" / f"{s}.meta.jsonl"
        for l in mp.read_text(encoding="utf-8").splitlines():
            if l.strip():
                m = json.loads(l)
                meta[m["id"]] = m
    return cfg, layout, recs, meta


def flags(cfg, recs, meta):
    h = cfg["hinglish_heuristic"]
    out = defaultdict(list)
    for rid, r in recs.items():
        t, o = r["input"].lower(), r["output"]
        g = guess_language(r["input"], h["hinglish_min_markers"], h["hinglish_min_ratio"], h["english_max_markers"])
        if g != meta[rid]["language"]:
            out[rid].append(f"lang: heuristic={g} target={meta[rid]['language']}")
        pat = INTENT_CUES.get(o["intent"])
        if pat and not re.search(pat, t):
            out[rid].append("no intent cue")
        if o["sentiment"] == "positive" and re.search(NEG_CUES, t) and not re.search(POS_CUES, t):
            out[rid].append("positive+neg cues")
        if o["sentiment"] == "neutral" and re.search(NEG_CUES, t):
            out[rid].append("neutral+neg cues")
    return out


def cmd_flagged(a):
    cfg, layout, recs, meta = load(a.profile)
    fl = flags(cfg, recs, meta)
    for rid in sorted(fl):
        r, m = recs[rid], meta[rid]
        o = r["output"]
        print(f"[{rid}] {'; '.join(fl[rid])} | {m['language']}/{m['codemix']} | {o['intent']}/{o['sentiment']} "
              f"id={o['order_id']} p={o['product_name']} c={o['city']} a={o['amount_inr']}\n   {r['input']}")


def cmd_checks(a):
    cfg, layout, recs, meta = load(a.profile)
    res = {}
    # 1. family isolation recomputed from assembled metadata AND from (intent, subtype, product) in outputs
    fam = defaultdict(set)
    key = defaultdict(set)
    for rid, m in meta.items():
        fam[m["family_id"]].add(recs[rid]["split"])
        so = m["scenario_output"]
        key[(so["intent"], m["subtype"], so["product_name"])].add(recs[rid]["split"])
    res["family_ids"] = len(fam)
    res["family_ids_in_multiple_splits"] = sum(len(v) > 1 for v in fam.values())
    res["intent_subtype_product_keys"] = len(key)
    res["keys_in_multiple_splits"] = sum(len(v) > 1 for v in key.values())
    res["records_without_meta"] = sum(1 for r in recs if r not in meta)
    # train never uses val/test-only products or cities
    prod = {s: {r["output"]["product_name"] for r in recs.values() if r["split"] == s and r["output"]["product_name"]} for s in SPLITS}
    city = {s: {r["output"]["city"] for r in recs.values() if r["split"] == s and r["output"]["city"]} for s in SPLITS}
    res["products_only_in_valtest"] = len((prod["validation"] | prod["test"]) - prod["train"])
    res["val_test_shared_unseen_products"] = len((prod["validation"] & prod["test"]) - prod["train"])
    res["cities_only_in_valtest"] = len((city["validation"] | city["test"]) - city["train"])
    # 2. language-from-text
    h = cfg["hinglish_heuristic"]
    lang = {}
    for s in SPLITS:
        c = Counter()
        for rid, r in recs.items():
            if r["split"] != s:
                continue
            g = guess_language(r["input"], h["hinglish_min_markers"], h["hinglish_min_ratio"], h["english_max_markers"])
            c[(meta[rid]["language"], g)] += 1
        lang[s] = {f"target={k[0]}|text={k[1]}": v for k, v in sorted(c.items())}
    res["language_target_vs_text_heuristic"] = lang
    en_markers = Counter(hindi_marker_stats(r["input"])["markers"] for r in recs.values() if meta[r["id"]]["language"] == "english")
    hi_markers = Counter(min(hindi_marker_stats(r["input"])["markers"], 12) for r in recs.values() if meta[r["id"]]["language"] == "hinglish")
    res["english_records_by_hindi_marker_count"] = dict(sorted(en_markers.items()))
    res["hinglish_records_by_hindi_marker_count(capped12)"] = dict(sorted(hi_markers.items()))
    res["devanagari_records"] = sum(bool(re.search(r"[\u0900-\u097F]", r["input"])) for r in recs.values())
    # 3. repetition
    for s in SPLITS:
        rs = [r["input"] for r in recs.values() if r["split"] == s]
        op3 = Counter(" ".join(re.findall(r"[a-z]+", t.lower())[:3]) for t in rs)
        res[f"{s}_top_openings"] = op3.most_common(6)
        sent = Counter()
        for t in rs:
            for x in re.split(r"(?<=[.!?])\s+", t):
                sent[" ".join(re.findall(r"[a-z]+", x.lower())[:5])] += 1
        res[f"{s}_top_sentence_starts"] = [(k, v) for k, v in sent.most_common(8) if k]
    # 4. provenance reconcile
    gen = [json.loads(l) for l in (layout.root / "raw" / "generated.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    st = Counter(g["status"] for g in gen)
    res["log_entries"] = len(gen)
    res["log_status"] = dict(st)
    latest = {}
    for g in gen:  # latest accepted attempt per scenario wins
        if g["status"] == "accepted":
            latest[g["scenario_id"]] = g
    res["scenarios_with_accepted"] = len(latest)
    res["accepted_scenarios_not_in_dataset"] = sorted(set(latest) - set(recs))[:10]
    res["dataset_records_without_accepted_log"] = sorted(set(recs) - set(latest))[:10]
    res["superseded_accepted_entries"] = st.get("accepted", 0) - len(latest)
    res["text_matches_log"] = sum(1 for k, g in latest.items() if k in recs and recs[k]["input"] == g["input"])
    res["generators"] = dict(Counter(g["generator"] for g in gen))
    res["batches_in_log"] = len({g["batch"] for g in gen})
    res["by_split_accepted"] = dict(Counter(recs[k]["split"] for k in latest if k in recs))
    rej_per_scn = Counter(g["scenario_id"] for g in gen if g["status"] != "accepted")
    res["scenarios_rejected_at_least_once"] = len(rej_per_scn)
    res["scenarios_rejected_more_than_once"] = sum(v > 1 for v in rej_per_scn.values())
    res["entities_missing_from_text"] = 0
    for r in recs.values():
        o = r["output"]
        for f in ("order_id", "product_name", "city"):
            if o[f] and o[f].lower() not in r["input"].lower():
                res["entities_missing_from_text"] += 1
    res["entities_missing_from_text_detail"] = "order_id/product/city checked case-insensitively; amount checked by schema validator"
    Path(layout.root / "audit" / "semantic_audit_automated.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="final")
    ap.add_argument("cmd", choices=["flagged", "checks"])
    a = ap.parse_args()
    (cmd_flagged if a.cmd == "flagged" else cmd_checks)(a)


if __name__ == "__main__":
    main()
