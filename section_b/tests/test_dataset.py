"""Dataset engineering tests: text utilities, scenario generation, ingestion, build, validation, dedup, audit.
All CPU-only and offline; full pipeline runs in tmp dirs with the pilot profile (no real data touched)."""
import csv
import json
import random
import re

import pytest

from scripts import build_splits, deduplicate_dataset, generate_scenarios, ingest_generated_batch, prepare_manual_audit
from scripts import validate_dataset
from src.dataset_io import load_profile
from src.schema import INTENTS, SPLITS, read_jsonl, write_jsonl
from src.text_utils import (amount_grounded, extract_numbers, find_span, guess_language, label_leaks,
                            normalize_for_dup, word_count)


# ----------------------------------------------------------------------------- text utilities
@pytest.mark.parametrize("text,val", [
    ("I paid Rs. 1,299.50 for it", 1299.5), ("₹2,499/- charged", 2499), ("total 1,25,000 rupees", 125000),
    ("around Rs 2.5k", 2500), ("rs450 gaye", 450), ("450rs diye", 450), ("INR 899 only", 899),
    ("Rs.209/- refund", 209), ("1.2 lakh ka TV", 120000), ("paid 450.", 450),
])
def test_amount_parsing(text, val):
    assert amount_grounded(text, val), (text, extract_numbers(text))


def test_amount_parsing_skips_identifiers_and_units():
    vals = [n["value"] for n in extract_numbers("order O7821 and SM3920471, 2kg pack, ref 12,34567")]
    assert 7821 not in vals and 3920471 not in vals and 2 not in vals and 1234567 not in vals
    assert not amount_grounded("paid 4500", 450)
    cur = [n for n in extract_numbers("delivery fee Rs 40, item 3 pieces") if n["currency"]]
    assert [c["value"] for c in cur] == [40]


def test_find_span_boundaries_and_case():
    assert find_span("I live in Punekar colony", "Pune") is None
    assert find_span("deliver to PUNE asap", "Pune") == "PUNE"
    assert find_span("order #4471920 pending", "4471920") == "4471920"
    assert find_span("order O78210 pending", "O7821") is None
    assert find_span("my Lay’s  chips", "Lay's chips") == "Lay's chips"
    assert find_span("got the boAt Airdopes 141 today", "boat airdopes 141") == "boAt Airdopes 141"


def test_word_count_and_language_heuristic():
    assert word_count("  a b\tc\n d ") == 4
    assert guess_language("The parcel has not arrived and I want an update please.") == "english"
    assert guess_language("Mera order abhi tak nahi aaya hai, kab tak aayega bhai?") == "hinglish"
    assert label_leaks("this is a damaged_item case, intent unclear") == ["damaged_item", "intent"]
    assert label_leaks("the item arrived damaged") == []


# ----------------------------------------------------------------------------- scenario generation
@pytest.fixture(scope="module")
def final_scen():
    cfg, cat, prof, _ = load_profile("final")
    return generate_scenarios.generate(cfg, cat, prof), cfg, cat


def test_allocate_largest_remainder():
    rng = random.Random(1)
    for total, w in [(30, [0.7, 0.25, 0.05]), (240, [1] * 8), (7, [1, 1, 1])]:
        a = generate_scenarios.allocate(total, w, rng)
        assert sum(a) == total and all(abs(x - total * wi / sum(w)) < 1 for x, wi in zip(a, w))


def test_generation_deterministic_and_seed_sensitive():
    cfg, cat, prof, _ = load_profile("pilot")
    a, _ = generate_scenarios.generate(cfg, cat, prof)
    b, _ = generate_scenarios.generate(cfg, cat, prof)
    assert a == b
    c, _ = generate_scenarios.generate(cfg, cat, {**prof, "seed": prof["seed"] + 1})
    assert a != c


def test_final_distribution_targets(final_scen):
    (out, meta), cfg, _ = final_scen
    for split, n in {"train": 1600, "validation": 240, "test": 240}.items():
        rows = out[split]
        assert len(rows) == n
        per_intent = {i: [r for r in rows if r["intent"] == i] for i in INTENTS}
        assert {len(v) for v in per_intent.values()} == {n // 8}
        assert sum(r["language"] == "hinglish" for r in rows) == round(n * 0.4)
        assert {sum(r["language"] == "hinglish" for r in v) for v in per_intent.values()} == {round(n * 0.4) // 8}
        sent = {s: sum(r["sentiment"] == s for r in rows) / n for s in ("negative", "neutral", "positive")}
        assert abs(sent["negative"] - 0.6) < 0.01 and abs(sent["neutral"] - 0.3) < 0.01 and abs(sent["positive"] - 0.1) < 0.01


def test_family_isolation_and_heldout_entities(final_scen):
    (out, meta), _, _ = final_scen
    fam = {}
    for split, rows in out.items():
        for r in rows:
            fam.setdefault(r["family_id"], set()).add(split)
    assert all(len(v) == 1 for v in fam.values())
    held_p, held_c = set(meta["entity_partition"]["heldout_products"]), set(meta["entity_partition"]["heldout_cities"])
    train = out["train"]
    assert not any(r["latent_product"] in held_p for r in train)
    assert not any(r["output"]["city"] in held_c for r in train)
    assert any(r["latent_product"] in held_p for r in out["test"])


def test_scenarios_internally_consistent(final_scen):
    (out, _), _, cat = final_scen
    ids = set()
    for rows in out.values():
        for r in rows:
            e, o = r["entities"], r["output"]
            if e["amount_inr"]:
                assert amount_grounded(e["amount_inr"]["surface"], e["amount_inr"]["value"]), e["amount_inr"]
                assert o["amount_inr"] == e["amount_inr"]["value"]
            if e["order_id"]:
                assert find_span(e["order_id"]["surface"], e["order_id"]["value"])
                assert e["order_id"]["value"] not in ids
                ids.add(e["order_id"]["value"])
            if "distractor_amount" in r["edge"]:
                assert e["amount_inr"] and abs(float(r["edge"]["distractor_amount"]["value"]) - float(o["amount_inr"])) > 0.5
            if "distractor_city" in r["edge"]:
                dc, c = r["edge"]["distractor_city"]["value"].lower(), o["city"].lower()
                assert dc not in c and c not in dc
            sub = cat["subtypes"][r["intent"]][r["subtype"]]
            assert r["sentiment"] in sub.get("moods", [r["sentiment"]])
            if "categories" in sub:
                assert r["category"] in sub["categories"]
            assert not ({"sarcasm"} & set(r["edge"])) or r["sentiment"] == "negative"


def test_scenario_spec_has_no_labels_or_metadata(final_scen):
    (out, _), _, _ = final_scen
    for r in out["train"][:200]:
        spec = json.dumps(generate_scenarios.scenario_spec(r))
        assert ("_" not in r["intent"] or r["intent"] not in spec) and r["family_id"] not in spec and "subtype" not in spec


# ----------------------------------------------------------------------------- end-to-end pipeline (tmp, pilot profile)
FILLER = ("please kindly check resolve update confirm soon today really quickly support team help matter issue "
          "waiting response request courier app status message thanks again regarding this").split()


def synth_text(spec: dict, rng: random.Random, prefix: str = "") -> str:
    """Test-only realizer: inserts every required exact value, nothing forbidden, random filler to length."""
    parts = [prefix] if prefix else []
    inc = spec["include_exactly"]
    for k, v in inc.items():
        v = v.split("  <-")[0]
        parts.append({"order number": f"order {v}", "money amount": f"paid {v}"}.get(k, f"about {v}") if "product" not in k
                     else f"the {v}")
        parts[-1] = f"I live in {v}" if k.startswith("customer's city") else parts[-1]
    lo, hi = map(int, spec["words"].split("-"))
    words = " ".join(parts).split()
    target = rng.randint(lo, hi)
    while len(words) < target:
        words.append(rng.choice(FILLER))
    return " ".join(words[:max(target, len(" ".join(parts).split()))])


@pytest.fixture()
def pipeline(tmp_path):
    root = tmp_path / "pilot"
    assert generate_scenarios.main(["generate", "--profile", "pilot", "--data-root", str(root)]) == 0
    assert generate_scenarios.main(["render", "--profile", "pilot", "--data-root", str(root), "--batch-size", "16"]) == 0
    _, _, _, layout = load_profile("pilot", str(root))
    allsc = generate_scenarios.load_scenarios(layout)
    manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
    rng = random.Random(0)
    replies = {}
    for b, ids in manifest.items():
        lines = [json.dumps({"scenario_id": i, "input": synth_text(generate_scenarios.scenario_spec(allsc[i]), rng)})
                 for i in ids]
        p = tmp_path / f"{b}.txt"
        p.write_text("```json\n" + "\n".join(lines) + "\n```\nHere you go!\n", encoding="utf-8")
        replies[b] = p
    return root, layout, allsc, manifest, replies


def ingest(root, batch, path):
    return ingest_generated_batch.main(["--profile", "pilot", "--data-root", str(root), "--batch", batch,
                                        "--response", str(path), "--generator", "pytest"])


def test_pipeline_end_to_end(pipeline, tmp_path):
    root, layout, allsc, manifest, replies = pipeline
    for b, p in replies.items():
        assert ingest(root, b, p) == 0
    log = ingest_generated_batch.read_log(layout)
    assert all(r["status"] == "accepted" for r in log), [r["errors"] for r in log if r["errors"]]
    assert len(list(layout.responses_dir.iterdir())) == len(replies)             # raw replies preserved
    n_before = len(log)
    assert ingest(root, "batch_0001", replies["batch_0001"]) == 0                # idempotent
    assert len(ingest_generated_batch.read_log(layout)) == n_before
    assert layout.regen_needed.read_text(encoding="utf-8").strip() == ""
    assert build_splits.main(["--profile", "pilot", "--data-root", str(root)]) == 0
    for split in SPLITS:
        rows = [o for _, o, e in read_jsonl(layout.split_file(split))]
        assert all(set(r) == {"id", "input", "output"} for r in rows)
    rep = validate_dataset.validate("pilot", str(root), set())
    assert rep["deterministic_errors"] == [], rep["deterministic_errors"][:5]
    # cross-split exact duplicate must be a deterministic error
    tr = [o for _, o, _ in read_jsonl(layout.split_file("train"))]
    te = [o for _, o, _ in read_jsonl(layout.split_file("test"))]
    te[0]["input"] = tr[0]["input"].upper() + " !!"
    te[0]["output"] = tr[0]["output"]
    write_jsonl(layout.split_file("test"), te)
    rep = validate_dataset.validate("pilot", str(root), set())
    assert any("exact duplicate ACROSS splits" in e for e in rep["deterministic_errors"])


def test_validation_catches_family_leak_and_bad_records(pipeline):
    root, layout, allsc, manifest, replies = pipeline
    for b, p in replies.items():
        ingest(root, b, p)
    build_splits.main(["--profile", "pilot", "--data-root", str(root)])
    meta_te = [m for _, m, _ in read_jsonl(layout.meta_file("test"))]
    meta_tr = [m for _, m, _ in read_jsonl(layout.meta_file("train"))]
    meta_te[0]["family_id"] = meta_tr[0]["family_id"]
    write_jsonl(layout.meta_file("test"), meta_te)
    va = [o for _, o, _ in read_jsonl(layout.split_file("validation"))]
    va[0]["output"]["city"] = "Atlantis"                         # ungrounded entity
    va[1]["output"]["amount_inr"] = "450"                        # wrong type
    va[2]["extra"] = 1                                           # extra key
    va[3]["id"] = va[4]["id"]                                    # duplicate id
    write_jsonl(layout.split_file("validation"), va)
    with open(layout.split_file("validation"), "a", encoding="utf-8") as f:
        f.write("{broken json\n")
    errs = "\n".join(validate_dataset.validate("pilot", str(root), set())["deterministic_errors"])
    for needle in ("appears in several splits", "'Atlantis' not grounded", "amount_inr", "extra=['extra']",
                   "duplicate id", "malformed JSON"):
        assert needle in errs, needle


def test_ingestion_rejections(pipeline, tmp_path):
    root, layout, allsc, manifest, replies = pipeline
    cfg, cat, _, _ = load_profile("pilot", str(root))
    sid = next(i for i in allsc if allsc[i]["entities"]["order_id"] is None and allsc[i]["entities"]["city"] is None
               and allsc[i]["entities"]["amount_inr"] is None)
    sc = allsc[sid]
    good = synth_text(generate_scenarios.scenario_spec(sc), random.Random(1))
    assert ingest_generated_batch.check_item(good, sc, cfg, cat)[0] == []
    cases = {
        "order number must be absent": good + " order OD123456789012",
        "city must be absent": good + " from Jaipur",
        "money amount must be absent": good + " paid Rs. 300",
        "Devanagari": good + " मेरा",
        "label/metadata leakage": good + " late_delivery",
        "word count": " ".join(good.split()[:20]),
    }
    for needle, text in cases.items():
        errs = ingest_generated_batch.check_item(text, sc, cfg, cat)[0]
        assert any(needle in e for e in errs), (needle, errs)
    sid2 = next(i for i in allsc if allsc[i]["entities"]["product_name"])
    sc2 = allsc[sid2]
    t2 = synth_text(generate_scenarios.scenario_spec(sc2), random.Random(2))
    prod = sc2["entities"]["product_name"]["value"]
    errs, _, gold = ingest_generated_batch.check_item(t2.replace(prod, prod.upper()), sc2, cfg, cat)
    assert errs == [] and gold["product_name"] == prod.upper()             # gold = span as written
    errs = ingest_generated_batch.check_item(t2.replace(prod, "thing"), sc2, cfg, cat)[0]
    assert any("not found verbatim" in e for e in errs)


def test_parse_reply_tolerant_but_reports():
    items, probs = ingest_generated_batch.parse_reply('Sure!\n```\n{"scenario_id":"a","input":"x"},\n{bad\n```')
    assert items == [{"scenario_id": "a", "input": "x"}] and any("malformed" in p for p in probs)
    items, _ = ingest_generated_batch.parse_reply('[{"scenario_id":"a","input":"x"}]')
    assert items[0]["scenario_id"] == "a"


def test_regeneration_and_unknown_ids(pipeline, tmp_path):
    root, layout, allsc, manifest, replies = pipeline
    ids = manifest["batch_0001"]
    lines = replies["batch_0001"].read_text(encoding="utf-8").splitlines()
    bad = [ln if ids[0] not in ln else json.dumps({"scenario_id": ids[0], "input": "too short"}) for ln in lines]
    bad.append(json.dumps({"scenario_id": "ddb-pilot-test-00001", "input": "x " * 40}))  # not in this batch
    p = tmp_path / "bad.txt"
    p.write_text("\n".join(bad), encoding="utf-8")
    ingest(root, "batch_0001", p)
    log = ingest_generated_batch.read_log(layout)
    assert any(r["scenario_id"] == ids[0] and r["status"] == "rejected" for r in log)
    assert any("not in batch" in " ".join(r["errors"]) for r in log)
    assert ids[0] in layout.regen_needed.read_text(encoding="utf-8")
    assert build_splits.main(["--profile", "pilot", "--data-root", str(root)]) == 1          # incomplete -> refuse
    assert generate_scenarios.main(["render", "--profile", "pilot", "--data-root", str(root),
                                    "--ids-file", str(layout.regen_needed), "--name", "regen"]) == 0
    m = json.loads(layout.manifest.read_text(encoding="utf-8"))
    regen = [k for k in m if k.startswith("regen")]
    assert regen and all(allsc[i]["split"] == allsc[m[regen[0]][0]]["split"] for i in m[regen[0]])
    assert not re.search(r"(test|validation)", " ".join(m[k][0] for k in regen if "train" in m[k][0]))


def test_dedup_and_blocklist():
    recs = [{"id": "a", "split": "train", "input": "My order has not arrived yet, please check it today. " * 3},
            {"id": "b", "split": "test", "input": "my ORDER has not arrived yet please check it today " * 3},
            {"id": "c", "split": "train", "input": "Completely different words about a refund that never came back."},
            {"id": "d", "split": "test", "input": deduplicate_dataset.ASSIGNMENT_PROMPT_EXAMPLE}]
    cfg, _, _, _ = load_profile("pilot")
    rep = deduplicate_dataset.run(recs, cfg)
    assert [(p["a"], p["b"], p["cross_split"]) for p in rep["exact"]] == [("a", "b", True)]
    assert any(h["id"] == "d" for h in rep["blocklist_hits"])
    near = deduplicate_dataset.near_duplicates(
        [{"id": "x", "split": "train", "input": "the blue bottle arrived broken and leaking all over my bag today"},
         {"id": "y", "split": "test", "input": "the blue bottle arrived broken and leaking all over my bag yesterday"}], 3, 0.5)
    assert near and near[0]["score"] >= 0.7 and near[0]["cross_split"]
    assert normalize_for_dup("Hello,  WORLD!!") == "hello world"


def test_manual_audit_never_fabricates(pipeline, tmp_path):
    root, layout, allsc, manifest, replies = pipeline
    for b, p in replies.items():
        ingest(root, b, p)
    build_splits.main(["--profile", "pilot", "--data-root", str(root)])
    sheet = tmp_path / "sheet.csv"
    assert prepare_manual_audit.main(["sample", "--profile", "pilot", "--data-root", str(root), "--n", "20",
                                      "--out", str(sheet)]) == 0
    rows = list(csv.DictReader(open(sheet, encoding="utf-8-sig")))
    assert len(rows) >= 20 and all(r["decision"] == "" and r["reviewer"] == "" for r in rows)
    assert {r["split"] for r in rows} == set(SPLITS)
    assert prepare_manual_audit.main(["sample", "--profile", "pilot", "--data-root", str(root), "--out", str(sheet)]) == 2
    assert prepare_manual_audit.main(["summarize", "--profile", "pilot", "--data-root", str(root), "--sheet", str(sheet)]) == 0
    summ = json.loads((layout.audit_dir / "manual_audit_summary.json").read_text(encoding="utf-8"))
    assert summ["rows_reviewed"] == 0 and summ["meets_assignment_100_rows"] is False
    # one correction, one rejection, one row missing reviewer
    rows[0].update(decision="correct", reviewer="dev", review_date="2026-12-11", error_category="sentiment_wrong",
                   **{f"reviewed_{k}": rows[0][f"expected_{k}"] for k in ("intent", "order_id", "product_name",
                                                                          "city", "amount_inr")},
                   reviewed_sentiment="neutral")
    rows[1].update(decision="reject", reviewer="dev", review_date="2026-12-11", error_category="unnatural_text")
    rows[2].update(decision="accept")
    with open(sheet, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=prepare_manual_audit.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    assert prepare_manual_audit.main(["summarize", "--profile", "pilot", "--data-root", str(root), "--sheet", str(sheet)]) == 1
    summ = json.loads((layout.audit_dir / "manual_audit_summary.json").read_text(encoding="utf-8"))
    assert summ["rows_reviewed"] == 2 and any("reviewer" in p for p in summ["problems"])
    ov = [json.loads(x) for x in (layout.audit_dir / "overrides.jsonl").read_text(encoding="utf-8").splitlines()]
    assert ov[0]["id"] == rows[0]["record_id"] and ov[0]["output"]["sentiment"] == "neutral"
    assert build_splits.main(["--profile", "pilot", "--data-root", str(root), "--overrides",
                              str(layout.audit_dir / "overrides.jsonl"), "--exclude",
                              str(layout.audit_dir / "rejected_ids.txt"), "--allow-incomplete"]) == 0
    allrows = {o["id"]: o for s in SPLITS for _, o, _ in read_jsonl(layout.split_file(s))}
    assert allrows[rows[0]["record_id"]]["output"]["sentiment"] == "neutral"
    assert rows[1]["record_id"] not in allrows


# ===================== Phase 03 additions =====================
def test_unseen_product_share_in_val_test_is_20_to_30_percent(final_scen):
    (out, meta), _, _ = final_scen
    train_products = {r["latent_product"] for r in out["train"]}
    held = set(meta["entity_partition"]["heldout_products"])
    assert not (train_products & held)
    for split in ("validation", "test"):
        rows = out[split]
        share = sum(r["latent_product"] in held for r in rows) / len(rows)
        assert 0.20 <= share <= 0.30, (split, share)
        uniq = {r["latent_product"] for r in rows}
        assert len(uniq - train_products) >= 10        # unique-product coverage is reported separately


def test_challenging_case_only_other_city(final_scen):
    (out, _), cfg, _ = final_scen
    rows = [r for rows in out.values() for r in rows if "only_other_city" in r["edge"]]
    assert rows and all(r["output"]["city"] is None and r["entities"]["city"] is None for r in rows)
    spec = generate_scenarios.compact_line(rows[0])
    assert "ONLY-other-city" in spec and "CITY[" not in spec
    assert "other than the one given" in json.dumps(generate_scenarios.scenario_spec(rows[0]))
    cfgp, cat, _, _ = load_profile("final")
    ok, _, gold = ingest_generated_batch.check_item(
        "word " * 40 + f"parcel stuck at {rows[0]['edge']['only_other_city']['value']} hub", rows[0], cfgp, cat)
    assert not any("city must be absent" in e for e in ok) and gold["city"] is None


def test_compact_reply_format_and_progress_manifest(pipeline, tmp_path):
    root, layout, allsc, manifest, replies = pipeline
    ids = manifest["batch_0002"]
    prefix = ids[0].rsplit("-", 1)[0] + "-"
    lines = [json.loads(x) for x in replies["batch_0002"].read_text(encoding="utf-8").replace("```json", "").replace(
        "```", "").replace("Here you go!", "").split("\n") if x.strip().startswith("{")]
    compact = tmp_path / "compact.txt"
    compact.write_text("\n".join(f"{x['scenario_id'][-5:]}|{x['input']}" for x in lines), encoding="utf-8")
    items, problems = ingest_generated_batch.parse_reply(compact.read_text(encoding="utf-8"), prefix)
    assert [i["scenario_id"] for i in items] == ids and not problems
    assert ingest(root, "batch_0002", compact) == 0
    prog = json.loads((layout.batches_dir / "generation_manifest.json").read_text(encoding="utf-8"))
    b2, b1 = prog["batches"]["batch_0002"], prog["batches"]["batch_0001"]
    assert b2["status"] == "complete" and b2["remaining"] == 0 and b2["n_attempts"] == 1
    assert b1["status"] == "not_started" and b1["remaining"] == len(manifest["batch_0001"])
    assert "no sentence templates" in prog["generation_method"]
    assert generate_scenarios.main(["show", "--profile", "pilot", "--data-root", str(root), "--batch", "batch_0002"]) == 0


def test_semantic_audit_flags_language_and_cues():
    """Phase 03 semantic-audit helper: flags language disagreement and missing intent cues (heuristic, advisory)."""
    from scripts.semantic_audit_support import flags
    cfg = {"hinglish_heuristic": {"hinglish_min_markers": 3, "hinglish_min_ratio": 0.04, "english_max_markers": 1}}
    hi = "Namaste, mera order abhi tak nahi aaya, kripya batayein ki kab tak milega aur kya problem hai"
    recs = {
        "a": {"id": "a", "input": hi, "output": {"intent": "late_delivery", "sentiment": "negative"}},
        "b": {"id": "b", "input": "The parcel is here and I want to say thanks", "output": {"intent": "refund_status", "sentiment": "positive"}},
    }
    meta = {"a": {"language": "english"}, "b": {"language": "english"}}
    out = flags(cfg, recs, meta)
    assert any(x.startswith("lang:") for x in out["a"])      # Hinglish text with English target
    assert "no intent cue" in out["b"] and "a" in out
