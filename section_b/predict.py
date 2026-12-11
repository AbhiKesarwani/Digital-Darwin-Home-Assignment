#!/usr/bin/env python
"""Extract {intent, sentiment, order_id, product_name, city, amount_inr} from order-complaint messages.

    python predict.py --model-dir <local adapter folder | local merged model | Hugging Face repo id> \\
                      --input test.jsonl --output preds.jsonl

Input : JSONL, one object per line with string `id` and `input`. A gold `output` may be present; it is never read.
Output: JSONL, one `{"id": ..., "output": {six keys}}` line per input record, same order, same ids.

Inference protocol = the one approved and used for the evaluation (src/prompts.py extract-v1, greedy decoding, Qwen3 thinking
off, <=128 new tokens, only new tokens decoded, native layers / no Hub kernels). CUDA -> float16, CPU -> float32 (slow but works).

Malformed model output (documented policy, deterministic; the evaluation metrics are NOT affected by it):
  1. strict parse is schema-valid                       -> emitted as is                       (status model_strict)
  2. JSON object found inside fences/prose, schema-valid -> that object is emitted              (status model_recovered)
  3. otherwise (or generation error / blank input text)  -> FALLBACK object: intent "other", sentiment "neutral", all
     entity fields null. No entity is ever invented. These records are NOT model predictions; they are counted and listed
     on stderr and, with --diagnostics FILE, written (status + raw model text) so they can be audited.
Fatal problems (bad input file, model cannot be loaded, ...) exit non-zero and leave NO output file behind.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.generation import InferenceItem  # noqa: E402
from src.parsing import parse_response, recover_json  # noqa: E402
from src.prompts import PROMPT_VERSION, prompt_sha256  # noqa: E402
from src.schema import OUTPUT_FIELDS  # noqa: E402

DEFAULT_BASE = "Qwen/Qwen3-1.7B"
DEFAULT_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
BATCH_SIZE, MAX_NEW_TOKENS = 8, 128  # approved inference protocol (docs/DECISIONS.md); not tuned
FALLBACK_OUTPUT = {"intent": "other", "sentiment": "neutral", "order_id": None, "product_name": None, "city": None,
                   "amount_inr": None}
EXIT_USAGE, EXIT_INPUT, EXIT_MODEL, EXIT_FALLBACK = 2, 3, 4, 5


class CliError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code, self.msg = code, msg


# ---------------------------------------------------------------- input
def read_input(path: Path, skip_invalid: bool = False) -> tuple[list[dict], list[str]]:
    """Returns (records [{id, input}], problems). Only `id` and `input` are ever read: a gold `output` is ignored.
    Blank lines are ignored. Without skip_invalid any problem is fatal (CliError)."""
    if not path.is_file():
        raise CliError(EXIT_INPUT, f"input file not found: {path}")
    records, problems, seen = [], [], set()
    try:
        fh = open(path, encoding="utf-8-sig")
    except OSError as e:
        raise CliError(EXIT_INPUT, f"cannot read {path}: {e}") from e
    with fh:
        try:
            lines = list(fh)
        except UnicodeDecodeError as e:
            raise CliError(EXIT_INPUT, f"{path} is not valid UTF-8: {e}") from e
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            problems.append(f"line {n}: malformed JSON ({e.msg}, column {e.colno})")
            continue
        if not isinstance(obj, dict):
            problems.append(f"line {n}: expected a JSON object, got {type(obj).__name__}")
        elif not isinstance(obj.get("id"), str) or not obj["id"].strip():
            problems.append(f"line {n}: `id` must be a non-empty string")
        elif not isinstance(obj.get("input"), str):
            problems.append(f"line {n} (id {obj['id']!r}): `input` must be a string")
        elif obj["id"] in seen:
            problems.append(f"line {n}: duplicate id {obj['id']!r}")
        else:
            seen.add(obj["id"])
            records.append({"id": obj["id"], "input": obj["input"]})  # deliberately drops `output`
    if problems and not skip_invalid:
        shown = "\n  ".join(problems[:20]) + (f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else "")
        raise CliError(EXIT_INPUT, f"{len(problems)} invalid input line(s) in {path}:\n  {shown}\n"
                                   "fix them, or pass --skip-invalid to drop them (they are then listed on stderr)")
    return records, problems


# ---------------------------------------------------------------- model source
def _read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def resolve_model_source(model_dir: str, list_repo_files=None, download_file=None) -> dict:
    """Classify --model-dir. Returns {kind: adapter|merged, location, base_model, revision, origin: local|hub}.
    Local folder with adapter_config.json -> adapter (also one level down in best_adapter/); local folder with config.json
    -> merged model; otherwise an `owner/name` Hugging Face repo id, classified by its file list (adapter_config.json?)."""
    p = Path(model_dir)
    if p.exists():
        if not p.is_dir():
            raise CliError(EXIT_USAGE, f"--model-dir {model_dir!r} is a file, expected a folder")
        for cand in (p, p / "best_adapter"):
            if (cand / "adapter_config.json").is_file():
                cfg = _read_json(cand / "adapter_config.json")
                return _adapter_source(str(cand), cfg, "local")
        if (p / "config.json").is_file():
            return {"kind": "merged", "location": str(p), "base_model": str(p), "revision": None, "origin": "local"}
        raise CliError(EXIT_USAGE, f"{p} contains neither adapter_config.json (LoRA adapter) nor config.json (full model)")
    if model_dir.count("/") != 1 or model_dir.startswith(("/", ".", "~")) or "\\" in model_dir or ":" in model_dir:
        raise CliError(EXIT_USAGE, f"--model-dir {model_dir!r} is not an existing folder and not a Hugging Face repo id "
                                   "(expected 'owner/name')")
    try:
        if list_repo_files is None:
            from huggingface_hub import list_repo_files as list_repo_files
        files = list(list_repo_files(model_dir))
    except Exception as e:  # noqa: BLE001 - network / not found / private: report actionably
        raise CliError(EXIT_MODEL, f"cannot access Hugging Face repo {model_dir!r}: {type(e).__name__}: {e}\n"
                                   "check the id, your network, and that the repo is public (or run `huggingface-cli login`)") from e
    if "adapter_config.json" in files:
        if download_file is None:
            from huggingface_hub import hf_hub_download as download_file
        cfg = _read_json(Path(download_file(model_dir, "adapter_config.json")))
        return _adapter_source(model_dir, cfg, "hub")
    if "config.json" in files:
        return {"kind": "merged", "location": model_dir, "base_model": model_dir, "revision": None, "origin": "hub"}
    raise CliError(EXIT_USAGE, f"Hugging Face repo {model_dir!r} has neither adapter_config.json nor config.json")


def _adapter_source(location: str, cfg: dict, origin: str) -> dict:
    base = cfg.get("base_model_name_or_path") or DEFAULT_BASE
    rev = cfg.get("revision") or (DEFAULT_REVISION if base == DEFAULT_BASE else None)  # pinned base unless the adapter says otherwise
    return {"kind": "adapter", "location": location, "base_model": base, "revision": rev, "origin": origin}


def choose_device(requested: str, cuda_available: bool) -> tuple[str, str]:
    """(device, dtype): CUDA -> float16, CPU -> float32. `auto` falls back to CPU when there is no CUDA."""
    if requested == "cuda" and not cuda_available:
        raise CliError(EXIT_USAGE, "--device cuda requested but CUDA is not available; use --device cpu (slow) or auto")
    dev = "cuda" if (requested == "cuda" or (requested == "auto" and cuda_available)) else "cpu"
    return dev, ("float16" if dev == "cuda" else "float32")


# ---------------------------------------------------------------- post-processing policy
def postprocess(raw: str | None, finish_reason: str = "eos", error: str | None = None, blank_input: bool = False) -> dict:
    """-> {output, status, repair, errors}. See the module docstring for the policy."""
    if blank_input:
        return {"output": dict(FALLBACK_OUTPUT), "status": "fallback_blank_input", "repair": None, "errors": ["blank input text"]}
    if finish_reason == "error" or error:
        return {"output": dict(FALLBACK_OUTPUT), "status": "fallback_generation_error", "repair": None, "errors": [error or "error"]}
    strict = parse_response(raw)
    if strict.schema_valid:
        return {"output": strict.output, "status": "model_strict", "repair": None, "errors": []}
    rec = recover_json(raw)
    if rec.schema_valid:
        return {"output": rec.output, "status": "model_recovered", "repair": rec.repair, "errors": strict.errors}
    return {"output": dict(FALLBACK_OUTPUT), "status": "fallback_unparseable", "repair": None, "errors": rec.errors or strict.errors}


def ordered_output(out: dict) -> dict:
    return {k: out[k] for k in OUTPUT_FIELDS}


# ---------------------------------------------------------------- main
def write_atomic(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(line + "\n" for line in lines)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="predict.py", description=__doc__.split("\n\n")[0],
        epilog="Examples:\n  python predict.py --model-dir artifacts/kaggle/best_adapter_<stamp>/best_adapter --input in.jsonl --output out.jsonl\n"
               "  python predict.py --model-dir <owner>/<repo> --input in.jsonl --output out.jsonl --device cpu",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True, help="local LoRA adapter folder (adapter_config.json), local merged model "
                    "folder, or a Hugging Face repo id 'owner/name' (adapter or merged). Adapters use the pinned base "
                    f"{DEFAULT_BASE}@{DEFAULT_REVISION[:12]}")
    ap.add_argument("--input", required=True, help="JSONL with `id` and `input` per line (an `output` field is ignored)")
    ap.add_argument("--output", required=True, help="JSONL to write: {\"id\", \"output\"} per input record, same order")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="auto = CUDA if available else CPU")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE, help=f"generation batch size (default {BATCH_SIZE}, the evaluated setting)")
    ap.add_argument("--skip-invalid", action="store_true", help="drop invalid input lines (reported) instead of failing")
    ap.add_argument("--diagnostics", default=None, help="optional JSONL: per-record status, repair, errors, raw model text")
    ap.add_argument("--fail-on-fallback", action="store_true", help=f"exit {EXIT_FALLBACK} (after writing the output) if any record used the fallback")
    return ap


def run(a, load_fn=None, generate_fn=None) -> int:
    out_path, in_path = Path(a.output), Path(a.input)
    if a.batch_size < 1:
        raise CliError(EXIT_USAGE, "--batch-size must be >= 1")
    try:
        if out_path.resolve() == in_path.resolve():
            raise CliError(EXIT_USAGE, "--output must differ from --input")
    except OSError:
        pass
    records, problems = read_input(in_path, a.skip_invalid)
    for p in problems:
        print(f"skipped invalid input: {p}", file=sys.stderr)
    todo = []
    for r in records:
        if r["input"].strip():
            todo.append(InferenceItem(r["id"], r["input"]))
    raw: dict[str, object] = {}
    if todo:
        src = resolve_model_source(a.model_dir)
        if load_fn is None:
            import torch
            dev, dtype = choose_device(a.device, torch.cuda.is_available())
            from src.model_loader import load_model as load_fn_  # noqa: N813
            load_fn = load_fn_
        else:
            dev, dtype = a.device, "float32"
        print(f"model: {src['kind']} ({src['origin']}) {src['location']}  base={src['base_model']}"
              f"@{(src['revision'] or '-')[:12]}  device={dev} dtype={dtype}  prompt={PROMPT_VERSION}/{prompt_sha256()[:12]}",
              file=sys.stderr)
        try:
            loaded = load_fn(src["base_model"], src["revision"], dtype, dev, src["location"] if src["kind"] == "adapter" else None)
        except Exception as e:  # noqa: BLE001
            raise CliError(EXIT_MODEL, f"could not load the model: {type(e).__name__}: {e}") from e
        if generate_fn is None:
            from src.generation import generate as generate_fn

        def progress(batch):
            raw.update({g.id: g for g in batch})
            print(f"  generated {len(raw)}/{len(todo)}", file=sys.stderr)
        try:
            generate_fn(loaded, todo, batch_size=a.batch_size, max_new_tokens=MAX_NEW_TOKENS, enable_thinking=False, on_batch=progress)
        except Exception as e:  # noqa: BLE001
            raise CliError(EXIT_MODEL, f"generation failed: {type(e).__name__}: {e}") from e
        missing = [it.id for it in todo if it.id not in raw]
        if missing:
            raise CliError(EXIT_MODEL, f"generation returned no result for {len(missing)} record(s), e.g. {missing[:3]}")
    lines, diag, counts = [], [], {}
    for r in records:
        g = raw.get(r["id"])
        pp = postprocess(None if g is None else g.raw_response, "eos" if g is None else g.finish_reason,
                         None if g is None else g.error, blank_input=g is None)
        counts[pp["status"]] = counts.get(pp["status"], 0) + 1
        lines.append(json.dumps({"id": r["id"], "output": ordered_output(pp["output"])}, ensure_ascii=False))
        diag.append({"id": r["id"], "status": pp["status"], "repair": pp["repair"], "errors": pp["errors"],
                     "finish_reason": None if g is None else g.finish_reason, "raw_response": None if g is None else g.raw_response})
    write_atomic(out_path, lines)
    if a.diagnostics:
        write_atomic(Path(a.diagnostics), [json.dumps(d, ensure_ascii=False) for d in diag])
    n_fb = sum(v for k, v in counts.items() if k.startswith("fallback"))
    print(f"wrote {len(lines)} record(s) to {out_path}  status counts: {json.dumps(counts, sort_keys=True)}", file=sys.stderr)
    if n_fb:
        ids = [d["id"] for d in diag if d["status"].startswith("fallback")]
        print(f"WARNING: {n_fb} record(s) used the FALLBACK object (other/neutral/nulls), not a model prediction: {ids[:10]}"
              f"{' ...' if n_fb > 10 else ''}", file=sys.stderr)
        if a.fail_on_fallback:
            return EXIT_FALLBACK
    return 0


def main(argv: list[str] | None = None, load_fn=None, generate_fn=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return run(a, load_fn, generate_fn)
    except CliError as e:
        print(f"error: {e.msg}", file=sys.stderr)
        return e.code
    except KeyboardInterrupt:
        print("interrupted; no output file was written", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
