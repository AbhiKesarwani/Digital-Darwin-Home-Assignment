"""Phase 03 human-audit interface v2: builder, AI-suggestion separation, JS logic, export round trip into summarize."""
import base64
import csv
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import build_review_ui as B
from scripts.prepare_manual_audit import COLUMNS

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe") if (ROOT / ".venv" / "Scripts").exists() else "python"


def _sheet(tmp_path, n=4):
    rows = []
    for i in range(n):
        r = {c: "" for c in COLUMNS}
        r.update(audit_id=f"A{i+1:03d}", record_id=f"ddb-train-{i+1:05d}", split="train", language="english",
                 message=f"Hello, order ORD-{i+1}{i+1}{i+1}{i+1} for the kettle, Rs. 500 debited twice.",
                 expected_intent="payment_issue", expected_sentiment="negative", expected_order_id=f"ORD-{i+1}{i+1}{i+1}{i+1}",
                 expected_product_name="kettle", expected_city="null", expected_amount_inr="500")
        rows.append(r)
    p = tmp_path / "sheet.csv"
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    ai = [{"audit_id": r["audit_id"], "intent": "payment_issue", "sentiment": "negative" if i != 1 else "neutral",
           "order_id": r["expected_order_id"], "product_name": "kettle", "city": None, "amount_inr": 500} for i, r in enumerate(rows)]
    a = tmp_path / "ai.json"
    a.write_text(json.dumps({"suggestions": ai}), encoding="utf-8")
    return p, a


def _payload(html):
    return json.loads(base64.b64decode(html.split('type="application/json">')[1].split("</script>")[0].strip()).decode("utf-8"))


def test_builder_keeps_ai_separate_and_never_prefills_reviewed(tmp_path):
    p, a = _sheet(tmp_path)
    out = tmp_path / "ui.html"
    B.build(p, out, a)
    html = out.read_text(encoding="utf-8")
    data = _payload(html)
    assert len(data["rows"]) == 4 and set(data["ai"]) == {"A001", "A002", "A003", "A004"}
    assert all(r["decision"] == "" and r["reviewed_intent"] == "" for r in data["rows"])   # AI never written into reviewed_*
    assert "ORD-1111" not in html.split('type="application/json">')[0]
    ai = json.loads(a.read_text(encoding="utf-8"))
    ai["suggestions"].pop()
    a.write_text(json.dumps(ai), encoding="utf-8")
    with pytest.raises(SystemExit):
        B.build(p, out, a)                                  # incomplete suggestions refused
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    rows[0]["decision"], rows[0]["reviewer"] = "accept", "x"
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(SystemExit):
        B.build(p, out, a)                                  # pre-filled review content refused


def test_real_ai_suggestions_cover_audit_sheet_and_are_separate():
    sheet = ROOT / "data" / "audit" / "manual_audit_sheet.csv"
    ai = ROOT / "data" / "audit" / "ai_suggestions.json"
    if not (sheet.exists() and ai.exists()):
        pytest.skip("audit files not present")
    rows = list(csv.DictReader(open(sheet, encoding="utf-8-sig")))
    d = json.loads(ai.read_text(encoding="utf-8"))
    assert "NOT human-reviewed" in d["kind"] and len(d["suggestions"]) == len(rows) == 121
    assert {s["audit_id"] for s in d["suggestions"]} == {r["audit_id"] for r in rows}
    # after the human review the sheet may carry decisions; every decided row must be complete and attributed
    assert all((not r["decision"]) or (r["decision"] in ("accept", "correct", "reject") and r["reviewer"] and r["review_date"]) for r in rows)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_logic_and_export_roundtrip(tmp_path):
    p, a = _sheet(tmp_path)
    out = tmp_path / "ui.html"
    B.build(p, out, a)
    logic = out.read_text(encoding="utf-8").split("/*LOGIC*/")[1].split("/*END*/")[0]
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    ai = json.loads(a.read_text(encoding="utf-8"))["suggestions"]
    harness = logic + """
    var cols=%s, rows=%s, ai=%s;
    var exp0=expectedOf(rows[0]);
    if(diffFields(ai[0],exp0).length!==0)throw new Error('ai0 should equal expected');
    if(diffFields(ai[1],expectedOf(rows[1])).join()!=='sentiment')throw new Error('ai1 diff');
    if(decisionFor(ai[0],rows[0])!=='accept'||decisionFor(ai[1],rows[1])!=='correct')throw new Error('decisionFor');
    if(suggestCategory(ai[1],rows[1])!=='sentiment_wrong')throw new Error('cat');
    if(canSave('save',ai[1],rows[1],'', 'Tester')==='')throw new Error('correction without category must be refused');
    if(canSave('save',ai[0],rows[0],'none','')==='')throw new Error('reviewer name required');
    if(canSave('save',ai[0],rows[0],'none','Tester')!=='')throw new Error('plain verify allowed');
    if(canSave('reject',{},rows[2],'', 'Tester')==='')throw new Error('reject needs category');
    var bad=JSON.parse(JSON.stringify(ai[0]));bad.intent='nonsense';if(canSave('save',bad,rows[0],'x','T')==='')throw new Error('bad intent');
    var st={items:{
      A001:{decision:'accept',fields:ai[0],error_category:'none',date:'2026-12-10',notes:'[via: verified AI suggestion]'},
      A002:{decision:'correct',fields:ai[1],error_category:'sentiment_wrong',date:'2026-12-10',notes:'tone, "calm" [via: verified AI suggestion]'},
      A003:{decision:'reject',fields:{},error_category:'ambiguous_message',date:'2026-12-10',notes:''},
      A004:{editing:true,draft:{intent:'other'}}}};
    var c=counts(rows,st);if(c.accept!==1||c.correct!==1||c.reject!==1||c.decided!==3)throw new Error('counts '+JSON.stringify(c));
    process.stdout.write(toCSV(cols,buildRows(cols,rows,st,'Tester')));
    """ % (json.dumps(COLUMNS), json.dumps(rows), json.dumps(ai))
    js = tmp_path / "h.js"
    js.write_text(harness, encoding="utf-8")
    res = subprocess.run(["node", str(js)], capture_output=True, text=True, encoding="utf-8")
    assert res.returncode == 0, res.stderr
    exported = tmp_path / "exported.csv"
    exported.write_bytes(res.stdout.encode("utf-8"))
    o = list(csv.DictReader(open(exported, encoding="utf-8-sig", newline="")))
    assert [r["decision"] for r in o] == ["accept", "correct", "reject", ""]
    assert o[3]["reviewed_intent"] == "" and o[3]["reviewer"] == ""            # editing-in-progress row stays blank
    assert o[2]["reviewed_intent"] == "" and o[1]["reviewed_sentiment"] == "neutral"
    assert o[1]["notes"].startswith('tone, "calm"')
    r = subprocess.run([PY, str(ROOT / "scripts" / "prepare_manual_audit.py"), "summarize", "--profile", "final",
                        "--data-root", str(tmp_path), "--sheet", str(exported)], capture_output=True, text=True, encoding="utf-8")
    summ = json.loads(r.stdout)
    assert summ["rows_reviewed"] == 3 and summ["rows_blank_not_reviewed"] == 1 and summ["problems"] == []
    assert summ["decisions"] == {"accept": 1, "correct": 1, "reject": 1}
    ov = [json.loads(x) for x in (tmp_path / "audit" / "overrides.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(ov) == 1 and ov[0]["output"]["sentiment"] == "neutral" and ov[0]["id"] == "ddb-train-00002"
