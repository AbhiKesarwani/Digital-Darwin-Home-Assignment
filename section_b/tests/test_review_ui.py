"""Phase 03 human-audit interface: builder + JS logic round trip into prepare_manual_audit.py summarize."""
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
    return p


def test_builder_hides_expected_and_refuses_prefilled(tmp_path):
    p = _sheet(tmp_path)
    out = tmp_path / "ui.html"
    B.build(p, out)
    html = out.read_text(encoding="utf-8")
    payload = html.split('type="application/json">')[1].split("</script>")[0].strip()
    data = json.loads(base64.b64decode(payload).decode("utf-8"))
    assert len(data["rows"]) == 4 and data["columns"] == COLUMNS
    assert "ORD-1111" not in html.replace(payload, "")          # entity strings only inside the encoded payload
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    rows[0]["decision"], rows[0]["reviewer"] = "accept", "x"
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(SystemExit):
        B.build(p, out)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_export_roundtrips_into_summarize(tmp_path):
    p = _sheet(tmp_path)
    out = tmp_path / "ui.html"
    B.build(p, out)
    html = out.read_text(encoding="utf-8")
    logic = html.split("/*LOGIC*/")[1].split("/*END*/")[0]
    harness = logic + """
    var cols=%s, rows=%s;
    var st={items:{
      A001:{intent:'payment_issue',sentiment:'negative',order_id:'ORD-1111',product_name:'kettle',city:'null',amount_inr:'500',revealed:true,decision:'accept',error_category:'none',date:'2026-12-10',notes:''},
      A002:{intent:'payment_issue',sentiment:'neutral',order_id:'ORD-2222',product_name:'kettle',city:'null',amount_inr:'5,00',revealed:true,decision:'correct',error_category:'sentiment_wrong',date:'2026-12-10',notes:'tone, "calm"'},
      A003:{intent:'other',sentiment:'negative',order_id:'ORD-3333',product_name:'null',city:'null',amount_inr:'null',revealed:true,decision:'reject',error_category:'ambiguous_message',date:'2026-12-10',notes:''},
      A004:{intent:'payment_issue',sentiment:'negative'}}};
    if(!answered(st.items.A001)||answered(st.items.A004))throw new Error('answered');
    if(!matches(st.items.A001,rows[0])||matches(st.items.A002,rows[1]))throw new Error('matches');
    if(canDecide(st.items.A001,rows[0],'accept')!==''||canDecide(st.items.A002,rows[1],'accept')==='')throw new Error('canDecide');
    var c=counts(rows,st);if(c.accept!==1||c.correct!==1||c.reject!==1||c.answered!==0)throw new Error('counts '+JSON.stringify(c));
    process.stdout.write(toCSV(cols,buildRows(cols,rows,st,'Tester')));
    """ % (json.dumps(COLUMNS), json.dumps(list(csv.DictReader(open(p, encoding="utf-8-sig")))))
    js = tmp_path / "h.js"
    js.write_text(harness, encoding="utf-8")
    res = subprocess.run(["node", str(js)], capture_output=True, text=True, encoding="utf-8")
    assert res.returncode == 0, res.stderr
    exported = tmp_path / "exported.csv"
    exported.write_bytes(res.stdout.encode("utf-8"))
    out_rows = list(csv.DictReader(open(exported, encoding="utf-8-sig", newline="")))
    assert [r["decision"] for r in out_rows] == ["accept", "correct", "reject", ""]
    assert out_rows[3]["reviewer"] == "" and out_rows[3]["reviewed_intent"] == ""       # undecided stays blank
    assert out_rows[1]["notes"] == 'tone, "calm"'
    # the existing summarizer accepts it (data root redirected to tmp so nothing real is overwritten)
    r = subprocess.run([str(ROOT / ".venv" / "Scripts" / "python.exe") if (ROOT / ".venv" / "Scripts").exists() else "python",
                        str(ROOT / "scripts" / "prepare_manual_audit.py"), "summarize", "--profile", "final",
                        "--data-root", str(tmp_path), "--sheet", str(exported)], capture_output=True, text=True, encoding="utf-8")
    summ = json.loads(r.stdout)
    assert summ["rows_reviewed"] == 3 and summ["rows_blank_not_reviewed"] == 1 and summ["problems"] == []
    assert summ["decisions"] == {"accept": 1, "correct": 1, "reject": 1}
