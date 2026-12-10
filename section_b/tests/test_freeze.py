"""Freeze script: refuses incomplete audits / wrong sizes, writes hashes, detects tampering."""
import csv
import json

from scripts import freeze_dataset as F
from scripts.prepare_manual_audit import COLUMNS


def _root(tmp_path, sizes=(1600, 240, 240), decision="accept"):
    (tmp_path / "metadata").mkdir()
    (tmp_path / "audit").mkdir()
    for s, n in zip(F.SPLITS, sizes):
        rows = [{"id": f"{s}-{i}", "input": "x", "output": {"intent": "other", "sentiment": "neutral", "order_id": None,
                                                           "product_name": None, "city": None, "amount_inr": None}} for i in range(n)]
        (tmp_path / f"{s}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        (tmp_path / "metadata" / f"{s}.meta.jsonl").write_text("{}\n", encoding="utf-8")
    r = {c: "" for c in COLUMNS}
    r.update(audit_id="A001", reviewer="R", review_date="2026-12-10", decision=decision)
    with open(tmp_path / "audit" / "manual_audit_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerow(r)


def test_freeze_verify_and_tamper(tmp_path):
    _root(tmp_path)
    assert F.main(["--data-root", str(tmp_path)]) == 0
    m = json.loads((tmp_path / "DATASET_MANIFEST.json").read_text(encoding="utf-8"))
    assert "NOT independent human annotation" in m["human_audit"]["kind"] and m["human_audit"]["decisions"] == {"accept": 1}
    assert F.main(["--data-root", str(tmp_path), "--verify"]) == 0
    with open(tmp_path / "test.jsonl", "a", encoding="utf-8") as f:
        f.write("\n")
    assert F.main(["--data-root", str(tmp_path), "--verify"]) == 1       # any byte change is detected


def test_freeze_refuses_bad_state(tmp_path):
    _root(tmp_path, decision="")
    assert F.main(["--data-root", str(tmp_path)]) == 2                    # undecided audit row
    _root_dir = tmp_path / "b"
    _root_dir.mkdir()
    _root(_root_dir, sizes=(10, 240, 240))
    assert F.main(["--data-root", str(_root_dir)]) == 2                   # wrong split size
