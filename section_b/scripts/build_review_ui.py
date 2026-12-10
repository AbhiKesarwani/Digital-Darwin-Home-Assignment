#!/usr/bin/env python
"""Build a standalone, offline human-review page from the audit sheet (no server, no framework, no network).

  python scripts/build_review_ui.py [--sheet data/audit/manual_audit_sheet.csv] [--out data/audit/review_ui.html]

Open the HTML file in Chrome/Edge/Firefox. Expected labels and AI-suggested annotations are embedded base64-encoded; reviewed_* columns are
filled only after the reviewer explicitly saves a decision (Verified / manual correction / reject). Progress autosaves to the browser's localStorage; use
"Export CSV" to produce a sheet that `prepare_manual_audit.py summarize` accepts. The tool never fills in decisions.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_manual_audit import COLUMNS, DECISIONS, ERROR_CATEGORIES  # noqa: E402

TEMPLATE = ROOT / "scripts" / "review_ui_template.html"


AI_FILE = ROOT / "data" / "audit" / "ai_suggestions.json"


def load_ai(path: Path, rows: list[dict]) -> dict:
    """AI suggestions keyed by audit_id; they must cover every row and are kept separate from expected_* and reviewed_*."""
    data = json.loads(path.read_text(encoding="utf-8"))
    ai = {d["audit_id"]: d for d in data["suggestions"]}
    missing = [r["audit_id"] for r in rows if r["audit_id"] not in ai]
    if missing:
        raise SystemExit(f"AI suggestions missing for {len(missing)} rows (first: {missing[:3]})")
    return ai


def build(sheet: Path, out: Path, ai_file: Path | None = None) -> dict:
    with open(sheet, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if list(rows[0].keys()) != COLUMNS:
        raise SystemExit(f"unexpected columns in {sheet}")
    prefilled = [r["audit_id"] for r in rows if r["decision"].strip() or r["reviewer"].strip()]
    if prefilled:
        raise SystemExit(f"refusing to build: {len(prefilled)} rows already carry review content; import that CSV in the page instead")
    ai = load_ai(ai_file or AI_FILE, rows)
    payload = {"columns": COLUMNS, "decisions": list(DECISIONS), "categories": list(ERROR_CATEGORIES), "rows": rows, "ai": ai}
    b64 = base64.b64encode(json.dumps(payload, ensure_ascii=False).encode("utf-8")).decode("ascii")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__PAYLOAD_B64__", b64)
    out.write_text(html, encoding="utf-8")
    return {"out": str(out), "rows": len(rows), "bytes": len(html)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sheet", default=str(ROOT / "data" / "audit" / "manual_audit_sheet.csv"))
    ap.add_argument("--out", default=str(ROOT / "data" / "audit" / "review_ui.html"))
    ap.add_argument("--ai", default=str(AI_FILE), help="AI-suggested annotations JSON (data/audit/ai_suggestions.json)")
    a = ap.parse_args()
    print(json.dumps(build(Path(a.sheet), Path(a.out), Path(a.ai))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
