"""Phase 07: Kaggle evidence verification + independent metric recomputation + error-analysis consistency.
CPU only. The recomputation tests use the committed real evidence (artifacts/kaggle/evidence_*) and are skipped if it is absent."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import phase07_analysis as pa  # noqa: E402
import phase07_report as pr  # noqa: E402
import verify_kaggle_evidence as vk  # noqa: E402

STAMP = "20261211T074615Z"
EVID = ROOT / "artifacts" / "kaggle" / f"evidence_{STAMP}"
needs_evidence = pytest.mark.skipif(not (EVID / "persist").exists(), reason="Kaggle evidence not present")


def _zip_with_manifest(path: Path, files: dict[str, bytes], kind="evidence", tamper=False):
    man = {"kind": kind, "files": {n: {"size": len(b), "sha256": hashlib.sha256(b).hexdigest()} for n, b in files.items()}}
    with zipfile.ZipFile(path, "w") as z:
        for n, b in files.items():
            z.writestr(n, b + (b"x" if tamper else b""))
        z.writestr("ARCHIVE_MANIFEST.json", json.dumps(man))


def test_archive_check_accepts_matching_and_rejects_tampered(tmp_path, monkeypatch):
    monkeypatch.setitem(vk.REQUIRED, "evidence", ["a.txt"])
    ok = tmp_path / "ok.zip"
    _zip_with_manifest(ok, {"a.txt": b"hello"})
    r = vk.check_archive(ok, "evidence", vk.sha256_file(ok), ok.stat().st_size)
    assert r["ok"] and r["manifest_entries_verified"] == 1 and r["sha256_matches_notebook"]
    bad = tmp_path / "bad.zip"
    _zip_with_manifest(bad, {"a.txt": b"hello"}, tamper=True)
    assert not vk.check_archive(bad, "evidence", None, None)["ok"]
    assert not vk.check_archive(ok, "evidence", "0" * 64, None)["ok"]  # notebook hash mismatch


def test_archive_check_rejects_unsafe_and_missing(tmp_path, monkeypatch):
    monkeypatch.setitem(vk.REQUIRED, "evidence", ["a.txt", "needed.txt"])
    p = tmp_path / "u.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("a.txt", b"1")
        z.writestr("../evil.txt", b"2")
        z.writestr("ARCHIVE_MANIFEST.json", json.dumps({"kind": "evidence", "files": {}}))
    r = vk.check_archive(p, "evidence", None, None)
    assert not r["ok"]
    assert any("unsafe path" in e for e in r["errors"]) and r["required_missing"] == ["needed.txt"]


def test_extract_never_overwrites_different_content(tmp_path):
    z = tmp_path / "e.zip"
    _zip_with_manifest(z, {"d/a.txt": b"one"})
    dest = tmp_path / "out"
    assert vk.extract(z, dest) == {"written": 2, "already_identical": 0}
    assert vk.extract(z, dest) == {"written": 0, "already_identical": 2}
    (dest / "d" / "a.txt").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        vk.extract(z, dest)
    assert (dest / "d" / "a.txt").read_bytes() == b"changed"


def test_secret_patterns_catch_tokens_not_plain_text():
    import re
    assert re.search(vk.SECRET_PATTERNS["hf_token"], "x hf_" + "a" * 30)
    assert not re.search(vk.SECRET_PATTERNS["hf_token"], "HF_TOKEN secret name only")
    assert re.search(vk.SECRET_PATTERNS["api_key_assignment"], "token = '" + "A1" * 15 + "'")


def test_deep_diff_detects_float_and_structure_changes():
    assert pa.deep_diff({"a": [1.0, {"b": 2}]}, {"a": [1.0, {"b": 2}]}) == []
    assert pa.deep_diff({"a": 0.5}, {"a": 0.5000001})
    assert pa.deep_diff({"a": 1}, {"b": 1})


@needs_evidence
def test_recomputation_matches_saved_and_brief(tmp_path):
    ann = ROOT / "docs" / "phase07_error_annotations.json"
    rc = pa.main(["--evidence", str(EVID), "--out", str(tmp_path), "--annotations", str(ann)])
    assert rc == 0
    v = json.loads((tmp_path / "verified_evaluation.json").read_text(encoding="utf-8"))
    assert v["ok"] and v["problems"] == [] and v["matches_brief_expected_test_numbers"] and v["comparison_json_equals_recomputed"]
    assert v["dataset_verified_against_manifest"] and v["training"]["ok"]
    for sp in ("validation", "test"):
        assert v["protocol"][sp]["only_adapter_differs"]
        for m in ("baseline", "finetuned"):
            c = v["splits"][sp][m]["checks"]
            assert c["recomputed_equals_saved_metrics_json"] and c["ids_in_frozen_order"] and c["n_raw_rows"] == 240
            assert c["generation_errors"] == 0
    ft = v["splits"]["test"]["finetuned"]["strict_headline"]
    assert round(ft["exact_match"], 6) == round(220 / 240, 6) and round(ft["field_f1_micro"], 6) == 0.979924
    ea = json.loads((tmp_path / "error_analysis.json").read_text(encoding="utf-8"))
    assert ea["statistics"]["n_incorrect_records"] == len(ea["errors"]) == 20
    assert all("explanation" in e and e["gold_ambiguity"] in ("none", "low", "moderate", "high") for e in ea["errors"])
    assert sum(ea["statistics"]["errors_by_field"].values()) == sum(len(e["incorrect_fields"]) for e in ea["errors"]) == 22
    # a test-split score fully consistent with exact match: 240 - 20 incorrect records
    assert ea["statistics"]["exact_match_rate"] == pytest.approx(ft["exact_match"])


def test_readme_failure_picks_are_real_errors_and_annotated():
    ea = json.loads((ROOT / "artifacts" / "analysis" / "phase07" / "error_analysis.json").read_text(encoding="utf-8"))
    ids = {e["id"] for e in ea["errors"]}
    assert len(pr.README_PICK) == 5 and set(pr.README_PICK) <= ids
    assert len({next(e for e in ea["errors"] if e["id"] == i)["error_category"].split("_")[0] for i in pr.README_PICK}) >= 3
    ann = json.loads((ROOT / "docs" / "phase07_error_annotations.json").read_text(encoding="utf-8"))["annotations"]
    assert {a["id"] for a in ann} == ids


def test_gitignore_blocks_weights_and_archives():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pat in ("*.zip", "*.safetensors", "*.pt", "artifacts/kaggle/best_adapter_*/", "artifacts/kaggle/*.ipynb"):
        assert pat in gi
