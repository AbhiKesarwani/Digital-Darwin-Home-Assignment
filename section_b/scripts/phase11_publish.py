"""Phase 11: build, publish and verify the Hugging Face adapter repository. Never prints or stores a token.

  python scripts/phase11_publish.py build                  # verified adapter -> git-ignored staging dir + model card
  python scripts/phase11_publish.py upload                 # upload ONLY the staged package (needs write access)
  python scripts/phase11_publish.py verify-remote          # anonymous (token-less) check: file list, sizes, sha256 vs package
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPO_ID = "AbhiKesarwani/dd-hinglish-order-complaint-qwen3-1.7b-lora"
BASE, REVISION = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
ADAPTER_SRC = ROOT / "artifacts/kaggle/best_adapter_20261211T074615Z/best_adapter"
STAGE = ROOT / "artifacts/phase11/publication_package"
EVIDENCE = ROOT / "artifacts/phase11/publication_record.json"
FILES = ["adapter_model.safetensors", "adapter_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
LICENSE_SRC = ROOT / ".venv/Lib/site-packages/transformers-5.27.0.dist-info/licenses/LICENSE"  # Apache-2.0 text


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pct(x, nd=2):
    return f"{100 * x:.{nd}f}%"


def model_card() -> str:
    ve = json.loads((ROOT / "artifacts/analysis/phase07/verified_evaluation.json").read_text(encoding="utf-8"))
    ea = json.loads((ROOT / "artifacts/analysis/phase07/error_analysis.json").read_text(encoding="utf-8"))["statistics"]
    t = ve["splits"]["test"]
    b, f = t["baseline"]["strict_headline"], t["finetuned"]["strict_headline"]
    tr = ve["training"]
    rows = [("Valid JSON", "valid_json_rate"), ("Schema validity", "schema_valid_rate"), ("Field micro-F1", "field_f1_micro"),
            ("Exact match", "exact_match"), ("Intent macro-F1", "intent_macro_f1"), ("Sentiment macro-F1", "sentiment_macro_f1")]
    table = "\n".join(f"| {n} | {pct(b[k])} | {pct(f[k])} |" for n, k in rows)
    lang = "\n".join(f"| {lg.capitalize()} ({t['finetuned']['n_by_language'][lg]}) | {pct(t['baseline']['exact_match_by_language'][lg])} | "
                     f"{pct(t['finetuned']['exact_match_by_language'][lg])} |" for lg in ("english", "hinglish"))
    from src.schema import INTENTS, SENTIMENTS
    fe = ea["errors_by_field"]
    return f"""---
base_model: {BASE}
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
language:
- en
- hi
tags:
- peft
- lora
- qwen3
- information-extraction
- json
- hinglish
- customer-support
- text-generation
---

# Hinglish/English order-complaint extraction — Qwen3-1.7B LoRA adapter

A LoRA adapter for [`{BASE}`](https://huggingface.co/{BASE}) (pinned revision `{REVISION}`) that reads a customer's order
complaint written in **English or Hinglish** (Hindi in Roman script) and answers with **one JSON object** with six fields.
It was built for the Digital Darwin home assignment (Section B). Only the adapter (~70 MB) is published; the base model is
downloaded separately.

**Intended use:** extracting structured fields from short order-related support messages (30–120 words), as a component that
is checked by code or a human. **Not intended for:** other domains/languages/scripts (e.g. Devanagari), long threads,
automated decisions without review, or any use that needs guaranteed correctness.

## Output schema
Exactly six keys, in this order: `intent, sentiment, order_id, product_name, city, amount_inr`.

* `intent` ∈ {", ".join(f"`{i}`" for i in INTENTS)}
* `sentiment` ∈ {", ".join(f"`{s}`" for s in SENTIMENTS)}
* `order_id`, `product_name`, `city`: string copied as written, or `null` if the message does not contain it
  (delivery city only; warehouse/travel/relative cities are `null`; for a wrong item `product_name` is the product that was *ordered*).
* `amount_inr`: JSON number (integer when there is no fractional part, no currency symbol or comma), or `null`.
* Information that is absent is always `null` (never `""` or `"N/A"`); `intent` and `sentiment` are never null.

Example: `{{"intent": "late_delivery", "sentiment": "negative", "order_id": "7781203", "product_name": "steel water bottle", "city": "Pune", "amount_inr": 649}}`

## Usage
The prompt (`extract-v1`, a fixed zero-shot instruction) and the inference protocol are part of the project code
(`section_b/` of <https://github.com/AbhiKesarwani/Digital-Darwin-Home-Assignment>); use the same prompt, greedy decoding,
Qwen3 thinking disabled and at most 128 new tokens. With the project's prediction CLI:

```bash
python predict.py --model-dir {REPO_ID} --input in.jsonl --output out.jsonl
```
`in.jsonl`: one `{{"id": ..., "input": "<message>"}}` per line; `out.jsonl`: `{{"id": ..., "output": {{six fields}}}}` per line, same order.
The CLI loads the pinned base revision, applies this adapter (CUDA → float16, CPU → float32) and, if a generation is not
schema-valid, emits a clearly reported all-null fallback object rather than inventing values. Plain PEFT loading:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained("{BASE}", revision="{REVISION}")
base = AutoModelForCausalLM.from_pretrained("{BASE}", revision="{REVISION}")
model = PeftModel.from_pretrained(base, "{REPO_ID}")
```

## Training data
Synthetic, English/Hinglish order complaints (8 intents, 3 sentiments) generated by an LLM from a fixed scenario catalogue with
seeded labels, then validated, de-duplicated and split by scenario family: **1,600 train / 240 validation / 240 test**
(40 % Hinglish in every split: 640 / 96 / 96). **121 records were reviewed by the developer** (AI-assisted review of a sample,
not independent annotation); 13 labels were corrected. All data is synthetic: no real customer data.

## Training
* LoRA r = 16, alpha = 32, dropout 0.05, no bias, on `q, k, v, o, gate, up, down` projections: **17,432,576 trainable parameters** (≈1.0 % of 1.74 B).
* fp16 autocast + GradScaler on one Kaggle T4; AdamW, lr 2e-4 cosine, 5 % warm-up, effective batch 16 (2 × 8), max length 768, seed 42.
* **3 epochs = 300 optimizer steps** (≈35 min); response-only loss on the JSON + end token.
* Checkpoint chosen by **validation loss**: best at **step 200**, validation loss **0.007208919964531853** (this is the published adapter).
  The test split was never used for training or selection.

## Evaluation (frozen test split, 240 records, strict scoring)
Same prompt, greedy decoding, parser and metric code for both models; the base model is plain Qwen3-1.7B without the adapter.

| Metric | Base | Fine-tuned |
|---|---:|---:|
{table}

*Field micro-F1* pools the six fields over all records (a record with one wrong field still earns credit for the other five); it is
**not** the accuracy of the model. *Exact match* needs all six fields right in a schema-valid output and is the stricter, per-record number.
Exact match by language:

| Language (n) | Base | Fine-tuned |
|---|---:|---:|
{lang}

## Limitations and failure modes
* **{ea['n_incorrect_records']} of {ea['n_records']} test records are not exactly correct**; errors by field: intent {fe['intent']}, sentiment {fe['sentiment']},
  product_name {fe['product_name']}, city {fe['city']}, amount {fe['amount_inr']}, order_id {fe['order_id']}.
* **Unseen product names:** all {fe['product_name']} product errors were on names never used as a training label (e.g. `mixer grinder jar` → `mixer grinder`, a dropped model number).
* **Sentiment boundary:** factual messages without emotional words are labelled inconsistently even by annotators; several remaining errors are borderline gold labels.
* **Other recurring mistakes:** intent confusions between missing_item / wrong_item / damaged_item, `other` vs `late_delivery` for agent feedback, a distractor amount chosen, a non-delivery city extracted.
* **Synthetic data:** scores measure this generated distribution, not real customer traffic; the test set is small (±≈3.5 points on exact match), a single seed/run.
  Hinglish was wrong somewhat more often than English (11/96 vs 9/144 records), a difference this test set cannot establish.
* Outputs are not guaranteed to be valid JSON for unusual inputs; validate them. Do not use for decisions about people.

## Files
`adapter_model.safetensors`, `adapter_config.json` (records the base model and pinned revision), tokenizer/chat-template copies
from the base model (informational; inference uses the base tokenizer), `LICENSE` (Apache-2.0).
Training provenance: step {tr['best_validation_step']}, {tr['optimizer_steps']} steps, reload check max |logit difference| = {tr['adapter_reload_check']['max_abs_logit_diff']}.
"""


def cmd_build(_a) -> int:
    man = json.loads((ADAPTER_SRC / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    meta = json.loads((ADAPTER_SRC / "adapter_metadata.json").read_text(encoding="utf-8"))
    cfg = json.loads((ADAPTER_SRC / "adapter_config.json").read_text(encoding="utf-8"))
    assert meta["step"] == 200 and meta["val_loss"] == 0.007208919964531853, "not the verified best checkpoint"
    assert cfg["base_model_name_or_path"] == BASE and cfg["revision"] == REVISION, "adapter config base/revision mismatch"
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    for n in FILES:
        assert sha256(ADAPTER_SRC / n) == man[n]["sha256"], f"{n} differs from the verified MANIFEST"
        shutil.copyfile(ADAPTER_SRC / n, STAGE / n)
        assert sha256(STAGE / n) == man[n]["sha256"]
    lic = LICENSE_SRC.read_text(encoding="utf-8").split("\n", 2)[2].lstrip("\n")
    assert "Apache License" in lic and "Version 2.0" in lic
    (STAGE / "LICENSE").write_text(lic, encoding="utf-8")
    (STAGE / "README.md").write_text(model_card(), encoding="utf-8")
    listing = {p.name: {"size": p.stat().st_size, "sha256": sha256(p)} for p in sorted(STAGE.iterdir())}
    print(json.dumps({"staged": listing, "total_bytes": sum(v["size"] for v in listing.values())}, indent=1))
    return 0


def cmd_upload(_a) -> int:
    from huggingface_hub import HfApi
    api = HfApi()
    info = api.model_info(REPO_ID)
    assert info.private is False and info.card_data and info.card_data.license == "apache-2.0", "target repo must be public Apache-2.0"
    names = sorted(p.name for p in STAGE.iterdir())
    assert set(names) == set(FILES) | {"README.md", "LICENSE"}, f"unexpected package content {names}"
    c = api.upload_folder(repo_id=REPO_ID, folder_path=str(STAGE), commit_message="Add LoRA adapter (best checkpoint, step 200), tokenizer files, model card and license")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sha = c.oid
    rec = {"repo": REPO_ID, "url": f"https://huggingface.co/{REPO_ID}", "commit": sha, "published_utc": now,
           "files": {p.name: {"size": p.stat().st_size, "sha256": sha256(p)} for p in sorted(STAGE.iterdir())}}
    EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("url", "commit", "published_utc")}, indent=1))
    return 0


def cmd_verify_remote(_a) -> int:
    """Token-less: HTTP only, no credentials sent."""
    import urllib.request
    rec = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    out, ok = {}, True
    api_url = f"https://huggingface.co/api/models/{REPO_ID}"
    with urllib.request.urlopen(api_url, timeout=60) as r:
        info = json.loads(r.read())
    out["anonymous_api_access"] = True
    out["private"] = info["private"]
    out["license"] = info.get("cardData", {}).get("license")
    out["head_sha"] = info["sha"]
    out["head_equals_published_commit"] = info["sha"] == rec["commit"]
    out["remote_files"] = sorted(s["rfilename"] for s in info["siblings"])
    tmp = ROOT / "artifacts/phase11/remote_download_check"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for name, meta in rec["files"].items():
        url = f"https://huggingface.co/{REPO_ID}/resolve/{rec['commit']}/{name}"
        dst = tmp / name
        with urllib.request.urlopen(url, timeout=600) as r, open(dst, "wb") as f:
            shutil.copyfileobj(r, f)
        same = dst.stat().st_size == meta["size"] and sha256(dst) == meta["sha256"]
        out.setdefault("downloaded_matches_local_package", {})[name] = same
        ok &= same
    out["adapter_sha256_remote"] = sha256(tmp / "adapter_model.safetensors")
    out["adapter_sha256_equals_verified_manifest"] = out["adapter_sha256_remote"] == json.loads(
        (ADAPTER_SRC / "MANIFEST.json").read_text(encoding="utf-8"))["files"]["adapter_model.safetensors"]["sha256"]
    ok &= out["adapter_sha256_equals_verified_manifest"] and out["head_equals_published_commit"] and not out["private"]
    out["ok"] = bool(ok)
    (ROOT / "artifacts/phase11/remote_verification.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    shutil.rmtree(tmp)  # weights stay out of the working tree
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "upload", "verify-remote"))
    a = ap.parse_args()
    sys.exit({"build": cmd_build, "upload": cmd_upload, "verify-remote": cmd_verify_remote}[a.cmd](a))
