#!/usr/bin/env python
"""Seeded scenario generation (labels decided BEFORE any text exists) and batch-prompt rendering.

  python scripts/generate_scenarios.py generate --profile final            # writes data/scenarios/*.scenarios.jsonl
  python scripts/generate_scenarios.py render   --profile final            # writes data/batches/batch_XXXX.md
  python scripts/generate_scenarios.py render   --profile final --ids-file data/batches/regen_needed.txt --name regen_01

Same config + seed => byte-identical scenario files. Scenario files are INTERNAL (labels + provenance);
the assignment JSONL is produced later by build_splits.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset_io import CATALOG_PATH, PROMPT_PATH, Layout, load_profile, load_yaml  # noqa: E402
from src.schema import INTENTS, SPLITS, write_jsonl  # noqa: E402

TONES = {
    "negative": ["frustrated", "disappointed", "angry", "annoyed", "upset", "politely disappointed", "fed up"],
    "neutral": ["matter-of-fact", "calm and polite", "brief and factual", "neutral, just reporting"],
    "positive": ["appreciative", "warm and thankful", "cheerful and friendly"],
}
CODEMIX = {
    "light": "Hinglish, LIGHT code-mixing: mostly English sentences with a few Romanized Hindi words/phrases",
    "medium": "Hinglish, MEDIUM code-mixing: roughly half Romanized Hindi and half English, switching inside sentences",
    "heavy": "Hinglish, HEAVY code-mixing: mostly Romanized Hindi grammar with English nouns and phrases",
}
SECONDARY = {  # brief, minor mention of a DIFFERENT intent; must not become the main point
    "late_delivery": "it also came a day later than promised (minor point)",
    "missing_item": "the free sample was also not in the box (minor point)",
    "damaged_item": "the outer box was a bit dented, though that is not the main issue",
    "wrong_item": "the invoice inside also showed a slightly different item name (minor point)",
    "refund_status": "a small refund from an earlier order is also pending (minor point)",
    "payment_issue": "the payment page was also slow (minor point)",
    "cancel_order": "they had thought of cancelling but decided not to (minor point)",
    "other": "they also want to update their phone number later (minor point)",
}
CITY_ALIASES = [{"Delhi", "New Delhi"}, {"Bengaluru", "Bangalore"}, {"Gurugram", "Gurgaon"}, {"Mumbai", "Navi Mumbai"}]
AMOUNT_ROLE = {
    "late_delivery": "the price paid for the order/product", "missing_item": "the price paid for the missing product",
    "damaged_item": "the price paid for the damaged product", "wrong_item": "the price paid for the product ordered",
    "refund_status": "the refund amount that is pending", "payment_issue": "the amount debited/charged",
    "cancel_order": "the price paid for the order", "other": "the order value",
}


# ----------------------------------------------------------------------------- allocation helpers
def allocate(total: int, weights: list[float], rng: random.Random) -> list[int]:
    """Largest-remainder apportionment; ties broken by a seeded shuffle (no systematic bias)."""
    s = sum(weights)
    quotas = [total * w / s for w in weights]
    base = [int(q) for q in quotas]
    order = list(range(len(weights)))
    rng.shuffle(order)
    order.sort(key=lambda i: quotas[i] - base[i], reverse=True)  # stable sort keeps shuffled tie order
    for i in order[: total - sum(base)]:
        base[i] += 1
    return base


def expand(labels: list[str], counts: list[int], rng: random.Random) -> list[str]:
    out = [lab for lab, c in zip(labels, counts) for _ in range(c)]
    rng.shuffle(out)
    return out


def wchoice(rng: random.Random, d: dict) -> str:
    keys = list(d)
    return rng.choices(keys, weights=[float(d[k]["w"] if isinstance(d[k], dict) else d[k]) for k in keys])[0]


def unit_hash(seed: int, key: str) -> float:
    return int(hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:15], 16) / 16**15


# ----------------------------------------------------------------------------- entities
def partition_entities(cat: dict, cfg: dict, rng: random.Random) -> dict:
    frac = cfg["splits_assignment"]["heldout_entity_fraction"]
    held_products, held_cities = set(), set()
    for c, spec in cat["products"].items():
        items = sorted(spec["items"])
        held_products |= set(rng.sample(items, max(1, round(len(items) * frac))))
    for tier, cities in cat["cities"].items():
        items = sorted(cities)
        held_cities |= set(rng.sample(items, max(1, round(len(items) * frac))))
    return {"heldout_products": sorted(held_products), "heldout_cities": sorted(held_cities)}


def family_split(seed: int, key: str, product_heldout: bool, train_share: float) -> str:
    u = unit_hash(seed, key)
    if product_heldout:
        return "validation" if u < 0.5 else "test"
    if u < train_share:
        return "train"
    return "validation" if u < train_share + (1 - train_share) / 2 else "test"


def make_order_id(rng: random.Random, fmt: str) -> tuple[str, str]:
    """Returns (value, surface)."""
    d = lambda n: "".join(rng.choice("0123456789") for _ in range(n))  # noqa: E731
    L = lambda n: "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(n))  # noqa: E731
    nz = lambda n: rng.choice("123456789") + d(n - 1)  # noqa: E731
    if fmt == "O_digits":
        v = "O" + nz(rng.choice([4, 5]))
    elif fmt == "OD_long":
        v = "OD" + nz(12)
    elif fmt == "ORD_dash":
        v = "ORD-" + nz(6)
    elif fmt == "hash_digits":
        v = nz(rng.choice([6, 7, 8]))
        return v, "#" + v
    elif fmt == "three_part":
        v = f"{nz(3)}-{d(7)}-{d(7)}"
    elif fmt == "plain_digits":
        v = nz(rng.choice([8, 9, 10]))
    elif fmt == "letters_digits":
        v = L(2) + nz(rng.choice([6, 7]))
    elif fmt == "lower_ord":
        v = "ord" + nz(5)
    elif fmt == "alnum_dashed":
        v = f"{L(2)}{rng.choice('123456789')}-{nz(4)}-{L(2)}"
    else:
        raise ValueError(fmt)
    return v, v


def fmt_number(rng: random.Random, value: float, cfg_amt: dict) -> str:
    if value != int(value):
        whole, frac = f"{value:.2f}".split(".")
    else:
        whole, frac = str(int(value)), None
    n = int(whole)
    if frac is None and n >= 1000 and n % 500 == 0 and rng.random() < cfg_amt["k_notation_fraction"] * 10:
        k = n / 1000
        return (f"{k:g}k")
    if n >= 1000 and rng.random() < cfg_amt["indian_comma_fraction"]:
        s = str(n)
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        whole = ",".join(([head] if head else []) + groups + [tail])
    return whole + (f".{frac}" if frac else "")


def make_amount(rng: random.Random, lo: float, hi: float, cfg_amt: dict) -> tuple[float | int, str]:
    import math
    v = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    v = int(round(v, -1 if v < 1000 else -2))
    if rng.random() < 0.5:
        v -= 1  # 449 / 1299-style prices
    v = max(int(lo), v)
    value: float | int = v
    if rng.random() < cfg_amt["decimal_fraction"]:
        value = round(v + rng.choice([0.5, 0.99, 0.25, 0.75, 0.4]), 2)
    num = fmt_number(rng, float(value), cfg_amt)
    surf = rng.choices(list(cfg_amt["surfaces"]), weights=list(cfg_amt["surfaces"].values()))[0]
    if "k" in num:  # 2.5k style is always written with a currency word for clarity
        surf = rng.choice(["Rs {n}", "₹{n}", "{n} rupees"])
    return value, surf.replace("{n}", num)


# ----------------------------------------------------------------------------- scenario construction
def generate(cfg: dict, cat: dict, prof: dict) -> tuple[dict[str, list[dict]], dict]:
    seed = prof["seed"]
    rng = random.Random(seed)
    part = partition_entities(cat, cfg, rng)
    held_p, held_c = set(part["heldout_products"]), set(part["heldout_cities"])
    prod_cat = {p: c for c, spec in cat["products"].items() for p in spec["items"]}
    train_share = cfg["splits_assignment"]["train_share_of_shared_families"]
    fam_cache: dict[str, str] = {}

    def fam_of(intent, sub, product):
        key = f"{intent}|{sub}|{product}"
        if key not in fam_cache:
            fam_cache[key] = family_split(seed, key, product in held_p, train_share)
        return key, fam_cache[key]

    used_ids: set[str] = set()
    out: dict[str, list[dict]] = {}
    amt_cfg = cfg["amount_format"]
    edge = cfg["edge_cases"]
    sty = cfg["style"]
    for split in SPLITS:
        n = prof["sizes"][split]
        per_intent = allocate(n, [1.0] * len(INTENTS), rng)
        hing = allocate(round(n * cfg["language"]["hinglish_fraction"]), per_intent, rng)
        scen: list[dict] = []
        for intent, k, h in zip(INTENTS, per_intent, hing):
            sents = expand(["negative", "neutral", "positive"], allocate(k, cfg["sentiment_by_intent"][intent], rng), rng)
            langs = expand(["hinglish", "english"], [h, k - h], rng)
            bnames = list(cfg["length_buckets"])
            buckets = expand(bnames, allocate(k, [cfg["length_buckets"][b]["weight"] for b in bnames], rng), rng)
            pres_cfg = {**cfg["entity_presence"]["default"], **cfg["entity_presence"].get(intent, {})}
            presence = {f: expand(["y", "n"], allocate(k, [p, 1 - p], rng), rng) for f, p in pres_cfg.items()}
            for j in range(k):
                scen.append(_one(rng, cfg, cat, split, intent, sents[j], langs[j], buckets[j],
                                 {f: presence[f][j] == "y" for f in presence}, fam_of, prod_cat, held_c, held_p,
                                 used_ids, amt_cfg, edge, sty))
        rng.shuffle(scen)
        for i, s in enumerate(scen, 1):
            s["id"] = f"ddb-{split if prof['name'] == 'final' else prof['name'] + '-' + split}-{i:05d}"
        out[split] = [{"id": s.pop("id"), **s} for s in scen]
    fam_splits = Counter()
    for split, rows in out.items():
        for r in rows:
            fam_splits[(r["family_id"], split)] += 1
    meta = {"seed": seed, "profile": prof["name"], "entity_partition": part,
            "families_used": len({f for f, _ in fam_splits}),
            "family_split_counts": Counter(s for _, s in fam_splits)}
    return out, meta


def _one(rng, cfg, cat, split, intent, sentiment, lang, bucket, present, fam_of, prod_cat, held_c, held_p, used_ids,
         amt_cfg, edge, sty) -> dict:
    subs = cat["subtypes"][intent]
    compatible = {k: v for k, v in subs.items() if sentiment in v.get("moods", [sentiment])}
    sa = cfg["splits_assignment"]
    unseen = split != "train" and rng.random() < sa["unseen_product_record_fraction"]
    for _attempt in range(300):
        if _attempt == 150:
            unseen = not unseen  # no family available with the desired seen/unseen status: relax (rare)
        sub = wchoice(rng, compatible)
        cats = subs[sub].get("categories") or list(cat["category_weights"])
        category = rng.choices(cats, weights=[cat["category_weights"][c] for c in cats])[0]
        cands = [p for p in cat["products"][category]["items"]
                 if fam_of(intent, sub, p)[1] == split and (p in held_p) == unseen]
        if cands:
            break
    else:
        raise RuntimeError(f"no product family available for {split}/{intent}")
    product = rng.choice(cands)
    fam_key, _ = fam_of(intent, sub, product)
    # city: train never uses held-out cities; val/test draw held-out ones 40% of the time
    tier = rng.choices(list(cat["city_tier_weights"]), weights=list(cat["city_tier_weights"].values()))[0]
    pool = cat["cities"][tier]
    shared = [c for c in pool if c not in held_c]
    held = [c for c in pool if c in held_c]
    city = rng.choice(held if (split != "train" and held and rng.random() < sa["unseen_city_record_fraction"]) else shared)
    # order id (globally unique)
    while True:
        oid, osurf = make_order_id(rng, rng.choices(list(cfg["order_id_formats"]),
                                                     weights=list(cfg["order_id_formats"].values()))[0])
        if oid not in used_ids:
            used_ids.add(oid)
            break
    lo, hi = cat["products"][category]["price"]
    amount, asurf = make_amount(rng, lo, hi, amt_cfg)
    lb = cfg["length_buckets"][bucket]
    s: dict = {
        "split": split, "family_id": "fam-" + hashlib.sha1(fam_key.encode()).hexdigest()[:12], "family_key": fam_key,
        "intent": intent, "subtype": sub, "hard_boundary": bool(subs[sub].get("hard")),
        "situation": subs[sub]["situation"], "sentiment": sentiment, "tone": rng.choice(TONES[sentiment]),
        "language": lang, "codemix": wchoice(rng, cfg["language"]["codemix_levels"]) if lang == "hinglish" else None,
        "length": {"bucket": bucket, "min": lb["min"], "max": lb["max"]},
        "style": {"register": wchoice(rng, sty["register"]), "channel": wchoice(rng, sty["channel"]),
                  "typos": wchoice(rng, sty["typos"]), "punctuation": wchoice(rng, sty["punctuation"]),
                  "greeting": rng.random() < sty["greeting"]},
        "latent_product": product, "category": category,
        "entities": {
            "order_id": {"value": oid, "surface": osurf} if present["order_id"] else None,
            "product_name": {"value": product} if present["product_name"] else None,
            "city": {"value": city, "tier": tier} if present["city"] else None,
            "amount_inr": {"value": amount, "surface": asurf, "role": AMOUNT_ROLE[intent]} if present["amount_inr"] else None,
        },
        "edge": {},
    }
    e = s["edge"]
    ent = s["entities"]
    if ent["amount_inr"] and rng.random() < edge["distractor_amount"]:
        role = rng.choice(cat["distractor_amount_roles"])
        rng_lo, rng_hi = {"delivery fee": (29, 99), "coupon discount": (50, 500), "cashback promised": (20, 300),
                          "wallet balance": (50, 2000)}.get(role, (lo, hi))
        while True:
            v, surf = make_amount(rng, rng_lo, rng_hi, amt_cfg)
            if abs(float(v) - float(amount)) > 0.5:
                break
        e["distractor_amount"] = {"value": v, "surface": surf, "role": role}
    if ent["order_id"] and rng.random() < edge["second_order_id"]:
        while True:
            v2, s2 = make_order_id(rng, rng.choice(list(cfg["order_id_formats"])))
            if v2 not in used_ids:
                used_ids.add(v2)
                break
        e["second_order_id"] = {"value": v2, "surface": s2, "role": rng.choice(cat["second_order_id_roles"])}
    if ent["city"] and rng.random() < edge["distractor_city"]:
        same = next((g for g in CITY_ALIASES if city in g), {city})
        allc = [c for t in cat["cities"].values() for c in t  # never an alias of, or substring-overlapping with, the city
                if c not in same and c.lower() not in city.lower() and city.lower() not in c.lower()]
        e["distractor_city"] = {"value": rng.choice(allc), "role": rng.choice(cat["distractor_city_roles"])}
    if not ent["city"] and rng.random() < edge["only_other_city"]:
        same = next((g for g in CITY_ALIASES if city in g), {city})
        allc = [c for t in cat["cities"].values() for c in t if c not in same]
        e["only_other_city"] = {"value": rng.choice(allc), "role": rng.choice(cat["distractor_city_roles"])}
    if ent["product_name"] and rng.random() < edge["extra_product"]:
        e["extra_product"] = {"value": rng.choice([p for p in prod_cat if p != product])}
    if intent == "wrong_item" and ent["product_name"] and sub in ("different_product", "wrong_variant_or_brand") \
            and rng.random() < edge["received_instead"]:
        same = [p for p in cat["products"][category]["items"] if p != product]
        e["received_instead"] = {"value": rng.choice(same)}
    if rng.random() < edge["secondary_issue"]:
        e["secondary_issue"] = SECONDARY[rng.choice([i for i in INTENTS if i != intent])]
    if sentiment in ("negative", "positive") and rng.random() < edge["mixed_tone"]:
        e["mixed_tone"] = True
    if sentiment == "negative" and rng.random() < edge["sarcasm"]:
        e["sarcasm"] = True
    if rng.random() < edge["number_noise"]:
        e["number_noise"] = True
    s["output"] = {
        "intent": intent, "sentiment": sentiment,
        "order_id": ent["order_id"]["value"] if ent["order_id"] else None,
        "product_name": product if ent["product_name"] else None,
        "city": city if ent["city"] else None,
        "amount_inr": amount if ent["amount_inr"] else None,
    }
    return s


# ----------------------------------------------------------------------------- prompt rendering
def prompt_header() -> str:
    text = PROMPT_PATH.read_text(encoding="utf-8")
    a, b = text.index("<!-- PROMPT START -->"), text.index("<!-- PROMPT END -->")
    return text[a + len("<!-- PROMPT START -->"):b].strip()


MOOD = {"negative": "NEGATIVE", "neutral": "NEUTRAL", "positive": "POSITIVE"}


def scenario_spec(s: dict) -> dict:
    """What the generator sees: no label names, no family ids; exact strings to copy for present entities."""
    ent, e, st = s["entities"], s["edge"], s["style"]
    include, avoid, extra = {}, [], []
    if ent["order_id"]:
        include["order number"] = ent["order_id"]["surface"]
    else:
        avoid.append("any order number or ID")
    if ent["product_name"]:
        include["product (the one this message is about)"] = ent["product_name"]["value"]
    else:
        avoid.append("the product's name (refer to it vaguely, e.g. 'my order', 'the item', 'parcel', 'saman')")
    if ent["city"]:
        include["customer's city (delivery location)"] = ent["city"]["value"]
    elif "only_other_city" in e:
        avoid.append("any city, town or state name other than the one given under 'also'")
    else:
        avoid.append("any city, town or state name")
    if ent["amount_inr"]:
        include["money amount"] = f"{ent['amount_inr']['surface']}  <- {ent['amount_inr']['role']}"
    else:
        avoid.append("any money amount or price")
    if "distractor_amount" in e:
        extra.append(f"Also mention {e['distractor_amount']['surface']} as the {e['distractor_amount']['role']} "
                     f"(a different, secondary amount).")
    if "second_order_id" in e:
        extra.append(f"Also mention order {e['second_order_id']['surface']} as {e['second_order_id']['role']}.")
    if "distractor_city" in e:
        extra.append(f"Also mention {e['distractor_city']['value']} as {e['distractor_city']['role']} "
                     f"(NOT the delivery city).")
    if "only_other_city" in e:
        extra.append(f"Mention {e['only_other_city']['value']} only as {e['only_other_city']['role']}; the customer "
                     f"never says which city the order is delivered to.")
    if "extra_product" in e:
        extra.append(f"Also mention {e['extra_product']['value']} from the same order, which had no problem.")
    if "received_instead" in e:
        extra.append(f"Say they received {e['received_instead']['value']} instead of the product they ordered.")
    if "secondary_issue" in e:
        extra.append(f"Briefly add that {e['secondary_issue']}; keep the main situation clearly the main point.")
    if e.get("mixed_tone"):
        extra.append("Mix some praise with the main point, but the overall mood must stay as given.")
    if e.get("sarcasm"):
        extra.append("Use a touch of sarcasm (e.g. 'great service, really').")
    if e.get("number_noise"):
        extra.append("Include a date, time or quantity (not a money amount).")
    lang = "English (no Hindi words)" if s["language"] == "english" else CODEMIX[s["codemix"]]
    style = f"{st['register']} {st['channel']}, typos: {st['typos']}, punctuation: {st['punctuation']}" + \
            (", opens with a greeting" if st["greeting"] else ", no greeting")
    spec = {"scenario_id": s["id"], "situation": s["situation"],
            "overall_mood": f"{MOOD[s['sentiment']]} ({s['tone']})", "language": lang,
            "words": f"{s['length']['min']}-{s['length']['max']}", "style": style,
            "include_exactly": include, "do_not_mention": avoid}
    if extra:
        spec["also"] = extra
    return spec


def render_batch(name: str, scenarios: list[dict]) -> str:
    lines = [json.dumps(scenario_spec(s), ensure_ascii=False) for s in scenarios]
    return (f"{prompt_header()}\n\nBATCH: {name}\nSCENARIOS ({len(scenarios)}):\n" + "\n".join(lines) + "\n")


def compact_line(s: dict) -> str:
    """One short line per scenario (for the LLM writer; carries exactly the information of scenario_spec)."""
    ent, e, st = s["entities"], s["edge"], s["style"]
    inc = []
    if ent["order_id"]:
        inc.append(f"ID[{ent['order_id']['surface']}]")
    if ent["product_name"]:
        inc.append(f"PROD[{ent['product_name']['value']}]")
    if ent["city"]:
        inc.append(f"CITY[{ent['city']['value']}]")
    if ent["amount_inr"]:
        inc.append(f"AMT[{ent['amount_inr']['surface']}]={ent['amount_inr']['role']}")
    no = [k for k, v in (("id", ent["order_id"]), ("prod", ent["product_name"]), ("city", ent["city"]),
                         ("amt", ent["amount_inr"])) if not v]
    also = []
    if "distractor_amount" in e:
        also.append(f"2nd-amt[{e['distractor_amount']['surface']}]={e['distractor_amount']['role']}")
    if "second_order_id" in e:
        also.append(f"2nd-id[{e['second_order_id']['surface']}]={e['second_order_id']['role']}")
    if "distractor_city" in e:
        also.append(f"other-city[{e['distractor_city']['value']}]={e['distractor_city']['role']}")
    if "only_other_city" in e:
        also.append(f"ONLY-other-city[{e['only_other_city']['value']}]={e['only_other_city']['role']} (no delivery city given)")
    if "extra_product" in e:
        also.append(f"fine-item[{e['extra_product']['value']}]")
    if "received_instead" in e:
        also.append(f"got-instead[{e['received_instead']['value']}]")
    if "secondary_issue" in e:
        also.append(f"minor:{e['secondary_issue']}")
    for k, t in (("mixed_tone", "praise+complaint"), ("sarcasm", "sarcasm"), ("number_noise", "date/qty/time(not money)")):
        if e.get(k):
            also.append(t)
    lang = "EN" if s["language"] == "english" else f"HI-{s['codemix']}"
    style = f"{st['register'][:4]}/{st['channel'].split()[0]}/typo:{st['typos']}/punct:{st['punctuation']}/" \
            f"{'greet' if st['greeting'] else 'nogreet'}"
    tail = f" | NO:{','.join(no)}" if no else ""
    ext = f" | +{'; '.join(also)}" if also else ""
    return (f"{s['id'].rsplit('-', 1)[1]} {s['intent']}/{s['subtype']} | {s['sentiment'][:3].upper()}({s['tone']}) | "
            f"{lang} | {s['length']['min']}-{s['length']['max']}w | {style} | {' '.join(inc)}{tail}{ext}")


def cmd_show(a) -> int:
    _, _, _, layout = load_profile(a.profile, a.data_root)
    allsc = load_scenarios(layout)
    manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
    ids = manifest[a.batch]
    cat = load_yaml(CATALOG_PATH)
    used = sorted({(allsc[i]["intent"], allsc[i]["subtype"]) for i in ids})
    if a.pending_only:
        from scripts.ingest_generated_batch import latest_accepted, read_log
        acc = latest_accepted(read_log(layout))
        ids = [i for i in ids if i not in acc]
        if not ids:
            print(f"BATCH {a.batch}: nothing pending")
            return 0
    print(f"BATCH {a.batch} split={allsc[ids[0]]['split']} pending/shown={len(ids)} (reply lines: NNNNN|message)")
    if a.legend:
        for intent, sub in used:
            print(f"  [{intent}/{sub}] {cat['subtypes'][intent][sub]['situation']}")
    for i in ids:
        print(compact_line(allsc[i]))
    return 0


def load_scenarios(layout: Layout) -> dict[str, dict]:
    allsc: dict[str, dict] = {}
    for split in SPLITS:
        p = layout.scenarios(split)
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    allsc[r["id"]] = r
    return allsc


def cmd_generate(a) -> int:
    cfg, cat, prof, layout = load_profile(a.profile, a.data_root)
    if any(layout.scenarios(s).exists() for s in SPLITS) and not a.force:
        print(f"scenario files already exist under {layout.scenarios_dir}; refusing to overwrite (use --force "
              "only before any text has been generated).", file=sys.stderr)
        return 2
    if a.force and layout.generated_log.exists():
        print("REFUSING --force: generated texts already exist for these scenarios.", file=sys.stderr)
        return 2
    out, meta = generate(cfg, cat, prof)
    for split, rows in out.items():
        write_jsonl(layout.scenarios(split), rows)
    layout.families.write_text(json.dumps(meta, indent=2, default=list), encoding="utf-8")
    print(json.dumps({s: len(r) for s, r in out.items()}), "scenarios ->", layout.scenarios_dir)
    return 0


def cmd_render(a) -> int:
    cfg, _, prof, layout = load_profile(a.profile, a.data_root)
    allsc = load_scenarios(layout)
    if not allsc:
        print("no scenarios; run `generate` first", file=sys.stderr)
        return 2
    bs = a.batch_size or cfg["batching"]["batch_size"]
    layout.batches_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(layout.manifest.read_text(encoding="utf-8")) if layout.manifest.exists() else {}
    if a.ids_file:
        ids = [x.strip() for x in Path(a.ids_file).read_text(encoding="utf-8").split() if x.strip()]
        unknown = [i for i in ids if i not in allsc]
        if unknown:
            print(f"unknown scenario ids: {unknown[:5]}", file=sys.stderr)
            return 2
        groups = []
        for split in SPLITS:  # a batch never mixes splits
            sids = [i for i in ids if allsc[i]["split"] == split]
            groups += [sids[i:i + bs] for i in range(0, len(sids), bs)]
        names = [f"{a.name or 'regen'}_{k:02d}" for k in range(1, len(groups) + 1)]
    else:
        if manifest and not a.force:
            print("batches already rendered (manifest exists); use --force to re-render the same batches.",
                  file=sys.stderr)
            return 2
        groups = []
        for split in SPLITS:
            sids = [r for r in allsc if allsc[r]["split"] == split]
            groups += [sids[i:i + bs] for i in range(0, len(sids), bs)]
        names = [f"batch_{k:04d}" for k in range(1, len(groups) + 1)]
    for name, g in zip(names, groups):
        if name in manifest and manifest[name] != g:
            print(f"batch name {name} already used for different ids; choose another --name", file=sys.stderr)
            return 2
        (layout.batches_dir / f"{name}.md").write_text(render_batch(name, [allsc[i] for i in g]), encoding="utf-8")
        manifest[name] = g
    layout.manifest.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"rendered {len(groups)} batch prompt(s) -> {layout.batches_dir}")
    return 0


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252; messages contain ₹
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("show")
    q.add_argument("--profile", default="final")
    q.add_argument("--data-root", default=None)
    q.add_argument("--batch", required=True)
    q.add_argument("--pending-only", action="store_true")
    q.add_argument("--legend", action="store_true", help="also print the situation text of each subtype used")
    for name in ("generate", "render"):
        q = sub.add_parser(name)
        q.add_argument("--profile", default="final")
        q.add_argument("--data-root", default=None)
        q.add_argument("--force", action="store_true")
        if name == "render":
            q.add_argument("--batch-size", type=int, default=None)
            q.add_argument("--ids-file", default=None)
            q.add_argument("--name", default=None)
    a = p.parse_args(argv)
    return {"generate": cmd_generate, "render": cmd_render, "show": cmd_show}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
