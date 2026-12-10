#!/usr/bin/env python
"""Ingest one Claude Web reply for a rendered batch: preserve the raw text, parse, run per-record checks,
append to the append-only generation log, and refresh the regeneration list.

  python scripts/ingest_generated_batch.py --profile final --batch batch_0001 --response replies/batch_0001.txt
  python scripts/ingest_generated_batch.py --profile final --status          # progress summary only

Idempotent: re-ingesting an identical reply for the same batch is a no-op. The latest ACCEPTED attempt of a
scenario is the one used by build_splits.py. Checks here are deterministic (schema, length, grounding, leakage
patterns) plus HEURISTIC warnings (language markers, extra cities/amounts); none of them proves semantic correctness.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.generate_scenarios import load_scenarios  # noqa: E402
from src.dataset_io import Layout, load_profile, sha256_text  # noqa: E402
from src.schema import SPLITS, validate_record  # noqa: E402
from src.text_utils import (DEVANAGARI, amount_grounded, clean, currency_amounts, find_span,  # noqa: E402
                            guess_language, label_leaks, normalize_for_dup, word_count)

ORDER_LIKE = re.compile(r"(#\s?\d{4,}|\b(?!(?:rs|inr)-?\d)[A-Za-z]{1,4}-?\d{4,}\b|\b\d{3}-\d{5,}-\d{5,}\b|"
                        r"\b\d{7,}\b|\b[A-Za-z]{2}\d-\d{4}-[A-Za-z]{2}\b)", re.IGNORECASE)


SHORT_LINE = re.compile(r"^(\d{5})\s*\|\s*(.+)$")


def parse_reply(text: str, id_prefix: str | None = None) -> tuple[list[dict], list[str]]:
    """Extract {"scenario_id","input"} objects from a reply. Accepts JSON lines, a JSON array, or the compact
    `NNNNN|message` lines (needs id_prefix, e.g. 'ddb-train-'). Tolerates code fences and chatter lines."""
    items, problems = [], []
    t = text.strip()
    if t.startswith("["):
        try:
            arr = json.loads(t)
            return [x for x in arr if isinstance(x, dict)], problems
        except json.JSONDecodeError:
            pass
    for ln, line in enumerate(t.splitlines(), 1):
        s = line.strip().rstrip(",")
        if not s or s.startswith("```"):
            continue
        m = SHORT_LINE.match(s) if id_prefix else None
        if m:
            items.append({"scenario_id": id_prefix + m.group(1), "input": m.group(2).strip()})
            continue
        if not s.startswith("{"):
            problems.append(f"line {ln}: ignored non-JSON text: {s[:60]!r}")
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as e:
            problems.append(f"line {ln}: malformed JSON ({e.msg}): {s[:60]!r}")
            continue
        if isinstance(obj, dict):
            items.append(obj)
    return items, problems


def all_cities(cat: dict) -> list[str]:
    return sorted({c for t in cat["cities"].values() for c in t}, key=len, reverse=True)


def check_item(text: str, sc: dict, cfg: dict, cat: dict) -> tuple[list[str], list[str], dict | None]:
    """Return (errors, warnings, gold_output). gold uses entity spans AS WRITTEN in the text."""
    errs, warns = [], []
    ent, edge = sc["entities"], sc["edge"]
    if not isinstance(text, str) or not text.strip():
        return ["empty input"], warns, None
    if text != text.strip() or "\n" in text:
        text = clean(text)
    n = word_count(text)
    if not 30 <= n <= 120:
        errs.append(f"word count {n} outside 30-120")
    elif not sc["length"]["min"] <= n <= sc["length"]["max"]:
        warns.append(f"word count {n} outside requested bucket {sc['length']['min']}-{sc['length']['max']}")
    if DEVANAGARI.search(text):
        errs.append("contains Devanagari script")
    if leaks := label_leaks(text):
        errs.append(f"label/metadata leakage: {leaks}")
    gold = dict(sc["output"])
    # present entities: must be grounded; gold takes the surface span as written
    if ent["order_id"]:
        span = find_span(text, ent["order_id"]["value"])
        if span is None:
            errs.append(f"order_id {ent['order_id']['value']!r} not found verbatim")
        else:
            gold["order_id"] = span
    if ent["product_name"]:
        span = find_span(text, ent["product_name"]["value"])
        if span is None:
            errs.append(f"product {ent['product_name']['value']!r} not found verbatim")
        else:
            gold["product_name"] = span
    if ent["city"]:
        span = find_span(text, ent["city"]["value"])
        if span is None:
            errs.append(f"city {ent['city']['value']!r} not found")
        else:
            gold["city"] = span
    if ent["amount_inr"] and not amount_grounded(text, ent["amount_inr"]["value"]):
        errs.append(f"amount {ent['amount_inr']['value']} ({ent['amount_inr']['surface']!r}) not found as a number")
    # absent entities: must really be absent (deterministic pattern checks)
    allowed_ids = {v["value"] for v in (ent["order_id"], edge.get("second_order_id")) if v}
    if not ent["order_id"]:
        hits = [m.group(0) for m in ORDER_LIKE.finditer(text)]
        if hits:
            errs.append(f"order number must be absent but found {hits[:3]}")
    else:
        extra = [m.group(0) for m in ORDER_LIKE.finditer(text)
                 if not any(a.lower() in m.group(0).lower() for a in allowed_ids)]
        if extra:
            warns.append(f"unexpected order-like tokens {extra[:3]}")
    present_cities = []
    tmp = text
    for c in all_cities(cat):  # longest first so "New Delhi" is consumed before "Delhi"
        sp = find_span(tmp, c)
        if sp:
            present_cities.append(c)
            tmp = re.sub(re.escape(sp), " ", tmp, flags=re.IGNORECASE)
    allowed_c = {x["value"].lower() for x in (ent["city"], edge.get("distractor_city"), edge.get("only_other_city")) if x}
    if not ent["city"]:
        bad_c = [c for c in present_cities if c.lower() not in allowed_c]
        if bad_c:
            errs.append(f"city must be absent but found {bad_c}")
    elif ent["city"] and [c for c in present_cities if c.lower() not in allowed_c]:
        warns.append(f"unexpected city mentions {[c for c in present_cities if c.lower() not in allowed_c]}")
    if not ent["amount_inr"] and (cur := currency_amounts(text)):
        errs.append(f"money amount must be absent but found {cur}")
    elif ent["amount_inr"]:
        ok_vals = {float(ent["amount_inr"]["value"])} | (
            {float(edge["distractor_amount"]["value"])} if "distractor_amount" in edge else set())
        extra = [v for v in currency_amounts(text) if all(abs(v - o) > 1e-6 for o in ok_vals)]
        if extra:
            warns.append(f"unexpected extra money amounts {extra}")
    if not ent["product_name"] and find_span(text, sc["latent_product"]):
        errs.append(f"product must be unnamed but {sc['latent_product']!r} appears")
    for k, label in (("distractor_amount", "surface"), ("second_order_id", "value"), ("distractor_city", "value"),
                     ("extra_product", "value"), ("received_instead", "value"), ("only_other_city", "value")):
        if k in edge:
            if k == "distractor_amount":
                found = amount_grounded(text, edge[k]["value"])
            else:
                found = find_span(text, edge[k][label]) is not None
            if not found:
                warns.append(f"requested {k} {edge[k][label]!r} not found")
    h = cfg["hinglish_heuristic"]
    lang = guess_language(text, h["hinglish_min_markers"], h["hinglish_min_ratio"], h["english_max_markers"])
    if lang != sc["language"]:
        warns.append(f"HEURISTIC language guess {lang!r} != intended {sc['language']!r}")
    rec_errs = validate_record({"id": sc["id"], "input": text, "output": gold})
    errs += [f"schema: {e}" for e in rec_errs]
    return errs, warns, gold


def read_log(layout: Layout) -> list[dict]:
    if not layout.generated_log.exists():
        return []
    return [json.loads(x) for x in layout.generated_log.read_text(encoding="utf-8").splitlines() if x.strip()]


def latest_accepted(log: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in log:
        if r["status"] == "accepted":
            out[r["scenario_id"]] = r  # later lines win
    return out


def refresh_regen(layout: Layout, allsc: dict, log: list[dict]) -> list[str]:
    acc = latest_accepted(log)
    need = [sid for sid in allsc if sid not in acc]
    layout.regen_needed.parent.mkdir(parents=True, exist_ok=True)
    layout.regen_needed.write_text("\n".join(need) + ("\n" if need else ""), encoding="utf-8")
    return need


GENERATION_METHOD = ("direct LLM generation by Claude Code (messages written by the model into batch reply files; "
                     "no sentence templates, no external API); labels come from seeded scenarios")


def write_progress(layout: Layout, allsc: dict, log: list[dict]) -> dict:
    """Persistent generation manifest (recomputed from the append-only log; nothing is stored that is not logged)."""
    manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
    acc = latest_accepted(log)
    out = {"generation_method": GENERATION_METHOD, "batches": {}}
    for name, ids in manifest.items():
        rows = [r for r in log if r["batch"] == name]
        attempts: dict[str, dict] = {}
        for r in rows:
            a = attempts.setdefault(r["raw_sha256"], {"raw_file": r["raw_file"], "ingested_utc": r["ingested_utc"],
                                                      "generator": r["generator"], "accepted": 0, "rejected": 0})
            a[r["status"]] += 1
        remaining = [i for i in ids if i not in acc]
        out["batches"][name] = {
            "split": allsc[ids[0]]["split"], "n_scenarios": len(ids), "scenario_ids_first_last": [ids[0], ids[-1]],
            "attempts": list(attempts.values()), "n_attempts": len(attempts),
            "accepted_in_batch": len(ids) - len(remaining), "remaining": len(remaining),
            "status": "complete" if not remaining else ("not_started" if not rows else "incomplete"),
            "last_ingested_utc": rows[-1]["ingested_utc"] if rows else None}
    tot = status(layout, allsc)
    out["totals"] = tot
    (layout.batches_dir / "generation_manifest.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def status(layout: Layout, allsc: dict) -> dict:
    log = read_log(layout)
    acc = latest_accepted(log)
    per = {s: [sum(1 for i in allsc if allsc[i]["split"] == s and i in acc),
               sum(1 for i in allsc if allsc[i]["split"] == s)] for s in SPLITS}
    return {"accepted_by_split": {s: f"{a}/{b}" for s, (a, b) in per.items()},
            "log_entries": len(log), "rejected_attempts": sum(r["status"] == "rejected" for r in log),
            "pending": len(allsc) - len(acc)}


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252; messages contain ₹
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", default="final")
    p.add_argument("--data-root", default=None)
    p.add_argument("--batch", help="batch name from data/batches/manifest.json")
    p.add_argument("--response", help="file containing Claude's full reply (UTF-8)")
    p.add_argument("--generator", default="claude-web", help="provenance label, e.g. claude-web/<model shown in UI>")
    p.add_argument("--status", action="store_true")
    a = p.parse_args(argv)
    cfg, cat, prof, layout = load_profile(a.profile, a.data_root)
    allsc = load_scenarios(layout)
    if not allsc:
        print("no scenarios found; run generate_scenarios.py generate first", file=sys.stderr)
        return 2
    if a.status:
        print(json.dumps(status(layout, allsc), indent=1))
        return 0
    if not (a.batch and a.response):
        p.error("--batch and --response are required (or use --status)")
    manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
    if a.batch not in manifest:
        print(f"unknown batch {a.batch!r}", file=sys.stderr)
        return 2
    batch_ids = manifest[a.batch]
    raw = Path(a.response).read_text(encoding="utf-8-sig")
    digest = sha256_text(raw)
    log = read_log(layout)
    if any(r["batch"] == a.batch and r["raw_sha256"] == digest for r in log):
        print(f"identical reply for {a.batch} already ingested (sha {digest[:12]}); nothing to do.")
        return 0
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    layout.responses_dir.mkdir(parents=True, exist_ok=True)
    raw_copy = layout.responses_dir / f"{a.batch}__{ts}__{digest[:10]}.txt"
    shutil.copyfile(a.response, raw_copy)
    items, problems = parse_reply(raw, batch_ids[0].rsplit("-", 1)[0] + "-")
    prior_attempts = {}
    for r in log:
        prior_attempts[r["scenario_id"]] = prior_attempts.get(r["scenario_id"], 0) + 1
    seen: set[str] = set()
    openings: dict[str, int] = {}
    for r in latest_accepted(log).values():
        if r["split"] == allsc[batch_ids[0]]["split"]:
            op = " ".join(normalize_for_dup(r["input"]).split()[:4])
            openings[op] = openings.get(op, 0) + 1
    new_rows, summary = [], {"accepted": 0, "rejected": 0, "warnings": 0}
    for it in items:
        sid, text = it.get("scenario_id"), it.get("input")
        errs, warns, gold = [], [], None
        if sid not in batch_ids:
            errs = [f"scenario_id {sid!r} not in batch {a.batch}"]
        elif sid in seen:
            errs = ["duplicate scenario_id within this reply"]
        else:
            errs, warns, gold = check_item(text, allsc[sid], cfg, cat)
        seen.add(sid)
        if not errs and isinstance(text, str):
            op = " ".join(normalize_for_dup(text).split()[:4])
            n_same = openings.get(op, 0)
            if n_same >= 3:
                warns.append(f"HEURISTIC opening {op!r} already used by {n_same} accepted messages")
            openings[op] = n_same + 1
        st = "rejected" if errs else "accepted"
        summary[st] += 1
        summary["warnings"] += bool(warns)
        row = {"scenario_id": sid, "split": allsc[sid]["split"] if sid in allsc else None, "batch": a.batch,
               "attempt": prior_attempts.get(sid, 0) + 1, "status": st, "errors": errs, "warnings": warns,
               "input": clean(text) if isinstance(text, str) else text, "gold_output": gold,
               "raw_file": raw_copy.relative_to(layout.root).as_posix(), "raw_sha256": digest,
               "generator": a.generator, "ingested_utc": ts}
        new_rows.append(row)
    layout.generated_log.parent.mkdir(parents=True, exist_ok=True)
    with open(layout.generated_log, "a", encoding="utf-8", newline="\n") as f:
        for r in new_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    missing = [i for i in batch_ids if i not in seen]
    need = refresh_regen(layout, allsc, log + new_rows)
    write_progress(layout, allsc, log + new_rows)
    print(json.dumps({"batch": a.batch, "raw_saved": str(raw_copy), "parsed": len(items), **summary,
                      "missing_from_reply": len(missing), "parse_problems": problems[:10],
                      "total_pending_regeneration": len(need)}, indent=1))
    shown = 0
    for r in new_rows:  # all rejections; warnings capped to keep terminal output small
        if r["status"] == "rejected" or (r["warnings"] and shown < 10):
            shown += r["status"] != "rejected"
            print(f"  {r['status'].upper():8s} {r['scenario_id'][-9:]}: {'; '.join(r['errors'] + r['warnings'])[:240]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
