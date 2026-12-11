"""Write an evaluator-style alternate dataset for an end-to-end run with unfamiliar data.

    python scripts/alt_demo.py OUT_DIR
    DATA_DB=OUT_DIR/evaluator.sqlite DOCS_DIR=OUT_DIR/docs python -m app.run --input OUT_DIR/cases.jsonl --output OUT_DIR/out

Uses the same fixture as tests/test_mcp_integration.py (IDs such as U-42, ZX-9001,
RF-1; articles KB-901, KB-902, KB-A07). Hand-calculated expectations:
  ALT1  2 of 3 veg-77 on ZX-9001: refund 59.99, Gold valid -> instant wallet, P2
  ALT2  rice-10 on ZX-9200 (U-77): 4th refund in 30 days -> escalated, P1, amount 800.00
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from alt_data import AS_OF, DOCS_A, build_alternate_db, build_docs  # noqa: E402

CASES = [
    {"case_id": "ALT1", "input": {"as_of": AS_OF, "text": (
        "Leela Varma here, order ZX-9001: 2 of the 3 methi bunches were rotten when I opened them. Please refund.")}},
    {"case_id": "ALT2", "input": {"as_of": AS_OF, "text": (
        "Sunil Rao (U-77). Order ZX-9200: the 10 kg rice bag arrived torn and the rice spilled everywhere. "
        "I want a refund for it.")}},
]


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "alt_demo")
    out.mkdir(parents=True, exist_ok=True)
    db = out / "evaluator.sqlite"
    if db.exists():
        db.unlink()
    build_alternate_db(db)
    build_docs(out / "docs", DOCS_A)
    (out / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in CASES), encoding="utf-8")
    print(f"wrote {db}, {out / 'docs'} and {out / 'cases.jsonl'}")


if __name__ == "__main__":
    main()
