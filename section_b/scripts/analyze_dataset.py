#!/usr/bin/env python
"""Distribution analysis of the built dataset (actual counts only; nothing is estimated).

  python scripts/analyze_dataset.py --profile final     # -> <data>/audit/analysis.json and analysis.md
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset_io import load_profile  # noqa: E402
from src.schema import ENTITY_FIELDS, INTENTS, SENTIMENTS, SPLITS, read_jsonl  # noqa: E402
from src.text_utils import guess_language, normalize_for_dup, word_count  # noqa: E402

OID_PATTERNS = [("hash_digits", r"^\d{6,8}$"), ("O_digits", r"^O\d{4,5}$"), ("OD_long", r"^OD\d{12}$"),
                ("ORD_dash", r"^ORD-\d{6}$"), ("three_part", r"^\d{3}-\d{7}-\d{7}$"), ("plain_digits", r"^\d{8,10}$"),
                ("letters_digits", r"^[A-Z]{2}\d{6,7}$"), ("lower_ord", r"^ord\d{5}$"),
                ("alnum_dashed", r"^[A-Z]{2}\d-\d{4}-[A-Z]{2}$")]


def oid_format(v: str) -> str:
    for name, pat in OID_PATTERNS:
        if re.match(pat, v):
            return name
    return "other"


def pct(c: Counter, n: int) -> dict:
    return {k: f"{v} ({100 * v / n:.1f}%)" for k, v in sorted(c.items(), key=lambda x: str(x[0]))} if n else {}


def analyze(profile: str, data_root: str | None) -> dict:
    cfg, _, prof, layout = load_profile(profile, data_root)
    rep: dict = {"profile": prof["name"], "splits": {}}
    train_products, train_cities = set(), set()
    for split in SPLITS:
        p = layout.split_file(split)
        if not p.exists():
            continue
        recs = [o for _, o, e in read_jsonl(p) if not e]
        meta = {}
        if layout.meta_file(split).exists():
            meta = {m["id"]: m for _, m, e in read_jsonl(layout.meta_file(split)) if not e}
        n = len(recs)
        outs = [r["output"] for r in recs]
        wc = [word_count(r["input"]) for r in recs]
        h = cfg["hinglish_heuristic"]
        s: dict = {
            "n": n,
            "intent": pct(Counter(o["intent"] for o in outs), n),
            "sentiment": pct(Counter(o["sentiment"] for o in outs), n),
            "intent_x_sentiment": {i: dict(Counter(o["sentiment"] for o in outs if o["intent"] == i)) for i in INTENTS},
            "entity_presence": {f: f"{sum(o[f] is not None for o in outs)} ({100 * sum(o[f] is not None for o in outs) / max(n, 1):.1f}%)"
                                for f in ENTITY_FIELDS},
            "entity_presence_by_intent": {i: {f: sum(o[f] is not None for o in outs if o["intent"] == i) for f in ENTITY_FIELDS}
                                          for i in INTENTS},
            "all_entities_null": sum(all(o[f] is None for f in ENTITY_FIELDS) for o in outs),
            "amount_decimal_vs_integer": dict(Counter("decimal" if isinstance(o["amount_inr"], float) and o["amount_inr"] != int(o["amount_inr"])
                                                      else "integer" for o in outs if o["amount_inr"] is not None)),
            "amount_stats": (lambda v: {"min": min(v), "median": st.median(v), "max": max(v)} if v else {})(
                [o["amount_inr"] for o in outs if o["amount_inr"] is not None]),
            "order_id_formats": dict(Counter(oid_format(o["order_id"]) for o in outs if o["order_id"])),
            "unique_products": len({o["product_name"].lower() for o in outs if o["product_name"]}),
            "unique_cities": len({o["city"].lower() for o in outs if o["city"]}),
            "words": {"min": min(wc), "mean": round(st.mean(wc), 1), "median": st.median(wc), "max": max(wc),
                      "buckets": dict(Counter("short(30-55)" if w <= 55 else "medium(56-85)" if w <= 85 else "long(86-120)" for w in wc))}
            if wc else {},
            "heuristic_language_guess": dict(Counter(guess_language(r["input"], h["hinglish_min_markers"], h["hinglish_min_ratio"],
                                                                    h["english_max_markers"]) for r in recs)),
            "top_openings_first3": Counter(" ".join(normalize_for_dup(r["input"]).split()[:3]) for r in recs).most_common(10),
        }
        toks = [normalize_for_dup(r["input"]).split() for r in recs]
        bigrams = [tuple(t[i:i + 2]) for t in toks for i in range(len(t) - 1)]
        s["distinct_bigram_ratio"] = round(len(set(bigrams)) / max(len(bigrams), 1), 4)
        s["type_token_ratio"] = round(len({w for t in toks for w in t}) / max(sum(len(t) for t in toks), 1), 4)
        if meta:
            ms = [meta[r["id"]] for r in recs if r["id"] in meta]
            s["language_meta"] = pct(Counter(m["language"] for m in ms), len(ms))
            s["language_x_intent"] = {i: dict(Counter(m["language"] for m, o in zip(ms, outs) if o["intent"] == i)) for i in INTENTS}
            s["language_x_sentiment"] = {se: dict(Counter(m["language"] for m, o in zip(ms, outs) if o["sentiment"] == se))
                                         for se in SENTIMENTS}
            s["codemix"] = dict(Counter(m["codemix"] for m in ms if m["codemix"]))
            s["category"] = dict(Counter(m["category"] for m in ms))
            s["city_tier"] = dict(Counter(m["city_tier"] for m in ms if m["city_tier"]))
            s["edge_cases"] = dict(Counter(e for m in ms for e in m["edge"]))
            s["hard_boundary_subtypes"] = sum(m["hard_boundary"] for m in ms)
            s["style_register"] = dict(Counter(m["style"]["register"] for m in ms))
            s["style_channel"] = dict(Counter(m["style"]["channel"] for m in ms))
            s["families"] = len({m["family_id"] for m in ms})
            s["records_with_generation_warnings"] = sum(bool(m["warnings"]) for m in ms)
        if split == "train":
            train_products = {o["product_name"].lower() for o in outs if o["product_name"]}
            train_cities = {o["city"].lower() for o in outs if o["city"]}
        else:
            with_prod = [o for o in outs if o["product_name"]]
            uniq = {o["product_name"].lower() for o in with_prod}
            s["products_unseen_in_train"] = len(uniq - train_products)
            s["unique_products_in_split"] = len(uniq)
            s["records_with_product_unseen_in_train"] = (
                f"{sum(o['product_name'].lower() not in train_products for o in with_prod)}/{len(with_prod)} records "
                f"with a product ({100 * sum(o['product_name'].lower() not in train_products for o in with_prod) / max(len(with_prod), 1):.1f}%); "
                f"{sum(o['product_name'].lower() not in train_products for o in with_prod)}/{n} of all records")
            s["records_with_product_unseen_pct_of_product_records"] = round(
                100 * sum(o["product_name"].lower() not in train_products for o in with_prod) / max(len(with_prod), 1), 1)
            s["cities_unseen_in_train"] = len({o["city"].lower() for o in outs if o["city"]} - train_cities)
        rep["splits"][split] = s
    return rep


def to_markdown(rep: dict) -> str:
    lines = [f"# Dataset analysis — profile `{rep['profile']}` (generated by scripts/analyze_dataset.py; actual counts)", ""]
    for split, s in rep["splits"].items():
        lines += [f"## {split} (n={s['n']})", "", "```json", json.dumps(s, indent=1, ensure_ascii=False, default=str), "```", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", default="final")
    p.add_argument("--data-root", default=None)
    a = p.parse_args(argv)
    _, _, _, layout = load_profile(a.profile, a.data_root)
    rep = analyze(a.profile, a.data_root)
    layout.audit_dir.mkdir(parents=True, exist_ok=True)
    (layout.audit_dir / "analysis.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (layout.audit_dir / "analysis.md").write_text(to_markdown(rep), encoding="utf-8")
    for split, s in rep["splits"].items():
        print(split, s["n"], "intent:", s["intent"], "| sentiment:", s["sentiment"], "| lang(meta):", s.get("language_meta"))
    print("->", layout.audit_dir / "analysis.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
