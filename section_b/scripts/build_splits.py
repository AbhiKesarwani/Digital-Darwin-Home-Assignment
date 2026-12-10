#!/usr/bin/env python
"""Assemble the assignment JSONL files from scenarios + latest accepted generations (+ reviewed corrections).

  python scripts/build_splits.py --profile final [--overrides data/audit/overrides.jsonl] [--exclude data/audit/rejected_ids.txt]

Writes data/{train,validation,test}.jsonl with EXACTLY {"id","input","output"} and the internal provenance
data/metadata/{split}.meta.jsonl (never part of the assignment files). Refuses to write incomplete splits unless
--allow-incomplete (pilot / progress checks only).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.generate_scenarios import load_scenarios  # noqa: E402
from scripts.ingest_generated_batch import latest_accepted, read_log  # noqa: E402
from src.dataset_io import load_profile  # noqa: E402
from src.schema import OUTPUT_FIELDS, SPLITS, make_record, validate_record, write_jsonl  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", default="final")
    p.add_argument("--data-root", default=None)
    p.add_argument("--overrides", default=None, help="JSONL {id, output, reason} from a completed human audit")
    p.add_argument("--exclude", default=None, help="ids rejected in human audit (one per line)")
    p.add_argument("--allow-incomplete", action="store_true")
    a = p.parse_args(argv)
    _, _, prof, layout = load_profile(a.profile, a.data_root)
    allsc = load_scenarios(layout)
    acc = latest_accepted(read_log(layout))
    overrides: dict[str, dict] = {}
    if a.overrides:
        for line in Path(a.overrides).read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                overrides[o["id"]] = o
    exclude = set(Path(a.exclude).read_text(encoding="utf-8").split()) if a.exclude else set()
    problems, written = [], {}
    for split in SPLITS:
        rows, metas = [], []
        sids = sorted(i for i in allsc if allsc[i]["split"] == split)
        for sid in sids:
            sc = allsc[sid]
            if sid in exclude:
                continue
            g = acc.get(sid)
            if g is None:
                problems.append(f"{sid}: no accepted generation")
                continue
            out = dict(g["gold_output"])
            ov = overrides.get(sid)
            if ov:
                out = {k: ov["output"][k] for k in OUTPUT_FIELDS}
            rec = make_record(sid, g["input"], out)
            errs = validate_record(rec)
            if errs:
                problems.append(f"{sid}: {errs}")
                continue
            rows.append(rec)
            metas.append({"id": sid, "split": split, "family_id": sc["family_id"], "family_key": sc["family_key"],
                          "subtype": sc["subtype"], "hard_boundary": sc["hard_boundary"], "language": sc["language"],
                          "codemix": sc["codemix"], "length_bucket": sc["length"]["bucket"], "style": sc["style"],
                          "edge": sorted(sc["edge"]), "category": sc["category"],
                          "city_tier": (sc["entities"]["city"] or {}).get("tier"),
                          "scenario_output": sc["output"], "override": ov.get("reason") if ov else None,
                          "batch": g["batch"], "attempt": g["attempt"], "raw_file": g["raw_file"],
                          "raw_sha256": g["raw_sha256"], "generator": g["generator"], "warnings": g["warnings"]})
        written[split] = (rows, metas)
    if problems and not a.allow_incomplete:
        print(f"{len(problems)} problem(s); nothing written. First: {problems[:5]}", file=sys.stderr)
        return 1
    for split, (rows, metas) in written.items():
        write_jsonl(layout.split_file(split), rows)
        write_jsonl(layout.meta_file(split), metas)
    print(json.dumps({s: len(r) for s, (r, _) in written.items()}), f"problems={len(problems)}",
          f"overrides={len(overrides)} excluded={len(exclude)} -> {layout.root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
