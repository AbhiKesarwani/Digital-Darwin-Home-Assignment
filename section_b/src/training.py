"""LoRA fine-tuning: plain PyTorch loop (no Trainer/TRL), FP16 autocast + GradScaler, fp32 adapter weights.

Precision recipe (DECISIONS P-17): base weights fp16 (frozen), LoRA A/B fp32 (PEFT default), forward under
torch.autocast(fp16), GradScaler for loss scaling; bf16 never used. CPU runs (tests/diagnostics) are fp32 without AMP.

Loss = sum of token cross-entropy over supervised (completion+EOS) tokens / number of supervised tokens in the whole
accumulation window. In exact arithmetic with dropout off this makes gradient accumulation equal to one large batch.
In practice it is only *numerically close*: floating-point summation order, fp16 autocast and GradScaler differ
(the CPU test compares fp32 with dropout 0 within a tolerance, not bitwise), and with LoRA dropout > 0 each micro-batch
draws its own dropout mask, so accumulation is statistically, not bitwise, equivalent to a single large batch.

Persistence: every checkpoint and the best adapter carry a SHA-256 MANIFEST and are verified after writing and before
loading; a Drive/FUSE write is never assumed atomic or complete.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from src.collator import Collator
from src.training_data import IGNORE_INDEX, TrainExample

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
STATE_FILE = "training_state.pt"
TRAINER_STATE = "trainer_state.json"
COMPLETE_MARK = "COMPLETE"


class TrainingAbort(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------- configuration
REQUIRED = {
    "model": ["name", "revision", "dtype"],
    "data": ["profile", "train_split", "validation_split"],
    "lora": ["r", "alpha", "dropout", "bias", "target_modules"],
    "training": ["epochs", "micro_batch_size", "gradient_accumulation_steps", "learning_rate", "warmup_ratio",
                 "max_grad_norm", "max_seq_len", "seed", "fp16", "gradient_checkpointing", "scheduler", "optimizer"],
    "evaluation": ["eval_steps", "eval_batch_size", "early_stopping_patience", "early_stopping_min_delta"],
    "checkpointing": ["save_steps", "save_total_limit"],
    "safety": ["max_consecutive_skipped_steps", "max_nonfinite_losses"],
}


def validate_config(cfg: dict) -> list[str]:
    errs = [f"missing {sec}.{k}" for sec, ks in REQUIRED.items() for k in ks if k not in (cfg.get(sec) or {})]
    if errs:
        return errs
    t, lo, d, ev = cfg["training"], cfg["lora"], cfg["data"], cfg["evaluation"]
    if d["train_split"] != "train" or d["validation_split"] != "validation":
        errs.append("data.train_split must be 'train' and data.validation_split 'validation' (test is never used)")
    for k in ("epochs", "micro_batch_size", "gradient_accumulation_steps", "max_seq_len"):
        if not (isinstance(t[k], int) and t[k] >= 1):
            errs.append(f"training.{k} must be a positive int")
    if not (isinstance(t["learning_rate"], (int, float)) and 0 < t["learning_rate"] < 1):
        errs.append("training.learning_rate must be in (0, 1)")
    if not (0 <= t["warmup_ratio"] < 1):
        errs.append("training.warmup_ratio must be in [0, 1)")
    if t["scheduler"] != "cosine" or t["optimizer"] != "adamw":
        errs.append("only scheduler=cosine and optimizer=adamw are implemented")
    if t.get("max_steps") is not None and not (isinstance(t["max_steps"], int) and t["max_steps"] >= 1):
        errs.append("training.max_steps must be null or a positive int")
    if cfg["model"]["dtype"] not in ("float16", "float32"):
        errs.append("model.dtype must be float16 (GPU) or float32 (CPU diagnostics); bf16 is not used")
    if t["fp16"] and cfg["model"]["dtype"] != "float16":
        errs.append("training.fp16 requires model.dtype float16")
    if not (isinstance(lo["r"], int) and lo["r"] >= 1) or lo["alpha"] <= 0 or not (0 <= lo["dropout"] < 1):
        errs.append("invalid lora r/alpha/dropout")
    if lo["bias"] != "none":
        errs.append("lora.bias must be 'none'")
    if not lo["target_modules"] or set(lo["target_modules"]) - set(TARGET_MODULES):
        errs.append(f"lora.target_modules must be a non-empty subset of {TARGET_MODULES}")
    if ev["eval_steps"] is not None and not (isinstance(ev["eval_steps"], int) and ev["eval_steps"] >= 1):
        errs.append("evaluation.eval_steps must be null or a positive int")
    if ev["early_stopping_patience"] is not None and not (isinstance(ev["early_stopping_patience"], int)
                                                          and ev["early_stopping_patience"] >= 1):
        errs.append("evaluation.early_stopping_patience must be null (disabled) or a positive int")
    return errs


def epochs_completed(epoch_index: int, step_in_epoch: int, steps_in_epoch: int) -> int:
    """Number of FULLY completed epochs. `epoch_index` is the 0-based epoch being worked on; it is only advanced when a
    following epoch starts, so after the last optimizer step of the last epoch it still points at that epoch while
    step_in_epoch == steps_in_epoch (Kaggle run 20261211: 300 steps, 3 x 100, reported epochs_completed=2 before this fix)."""
    return epoch_index + (1 if step_in_epoch >= steps_in_epoch else 0)


def steps_per_epoch(n_examples: int, micro_batch: int, accum: int) -> int:
    return math.ceil(math.ceil(n_examples / micro_batch) / accum)


def total_steps(cfg: dict, n_train: int) -> int:
    t = cfg["training"]
    full = steps_per_epoch(n_train, t["micro_batch_size"], t["gradient_accumulation_steps"]) * t["epochs"]
    return min(full, t["max_steps"]) if t.get("max_steps") else full


def config_fingerprint(cfg: dict, extra: dict) -> dict:
    """Everything that must be identical for a checkpoint to be resumed. `extra`: data hashes, prompt, tokenizer..."""
    keep = {k: cfg[k] for k in ("model", "data", "lora", "training", "prompt") if k in cfg}
    fp = {"config": keep, **extra}
    fp["sha256"] = hashlib.sha256(json.dumps(fp, sort_keys=True, default=str).encode()).hexdigest()
    return fp


# ----------------------------------------------------------------------------------------------- model / LoRA
def target_linear_dims(model, targets: Sequence[str]) -> list[tuple[str, int, int]]:
    import torch
    return [(n, m.in_features, m.out_features) for n, m in model.named_modules()
            if n.split(".")[-1] in targets and isinstance(m, torch.nn.Linear)]


def attach_lora(model, cfg: dict, revision: str | None = None) -> tuple[Any, dict]:
    """Verify target modules exist, snapshot base weights, wrap with LoRA, verify counts/freezing/dtypes/init."""
    import torch
    from peft import LoraConfig, get_peft_model

    from scripts.gpu_smoke_test import lora_expected_params, snapshot_base_params, verify_base_frozen
    lo, t = cfg["lora"], cfg["training"]
    dims = target_linear_dims(model, lo["target_modules"])
    found = sorted({n.split(".")[-1] for n, _, _ in dims})
    missing = sorted(set(lo["target_modules"]) - set(found))
    if missing:
        raise TrainingAbort(f"LoRA target modules not found in {type(model).__name__}: {missing}")
    snapshot = snapshot_base_params(dict(model.named_parameters()))
    if t["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    pm = get_peft_model(model, LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"], bias=lo["bias"],
                                          task_type="CAUSAL_LM", target_modules=list(lo["target_modules"]),
                                          revision=revision))  # recorded in adapter_config.json (pinned base)
    from src.model_loader import assert_no_hub_kernels
    hub_kernels = assert_no_hub_kernels(pm, "attach_lora")
    named = dict(pm.named_parameters())
    trainable = {n: p for n, p in named.items() if p.requires_grad}
    n_train = sum(p.numel() for p in trainable.values())
    n_all = sum(p.numel() for p in named.values())
    expected = lora_expected_params(dims, lo["r"])
    rep = {"target_modules_found": found, "n_adapted_linears": len(dims), "trainable_params": n_train,
           "trainable_params_expected": expected, "all_params": n_all, "trainable_pct": round(100 * n_train / n_all, 4),
           "peft_reported": list(pm.get_nb_trainable_parameters()), "hub_kernels": hub_kernels,
           "trainable_all_lora": all("lora_" in n for n in trainable), "trainable_dtypes": sorted({str(p.dtype) for p in trainable.values()}),
           "base_dtypes": sorted({str(p.dtype) for n, p in named.items() if not p.requires_grad}),
           "bf16_params_present": any(p.dtype == torch.bfloat16 for p in named.values()),
           "lora_B_zero_at_init": all(float(p.detach().abs().max()) == 0.0 for n, p in trainable.items() if "lora_B" in n),
           "base_frozen_at_wrap": verify_base_frozen(snapshot, named)}
    problems = [k for k, ok in (("count_mismatch", n_train == expected == rep["peft_reported"][0]),
                                ("non_lora_trainable", rep["trainable_all_lora"]),
                                ("trainable_not_fp32", rep["trainable_dtypes"] == ["torch.float32"]),
                                ("bf16_present", not rep["bf16_params_present"]),
                                ("lora_B_not_zero", rep["lora_B_zero_at_init"]),
                                ("base_not_frozen", rep["base_frozen_at_wrap"]["ok"])) if not ok]
    rep["problems"] = problems
    if problems:
        raise TrainingAbort(f"LoRA verification failed: {problems}")
    return pm, {"report": rep, "base_snapshot": snapshot}


# ----------------------------------------------------------------------------------------------- loss / eval
def supervised_loss_sum(logits, labels):
    """Sum of next-token CE over supervised positions (computed in fp32 on those rows only) and their count."""
    import torch.nn.functional as F
    sl, tl = logits[:, :-1, :], labels[:, 1:]
    mask = tl != IGNORE_INDEX
    n = int(mask.sum())
    if n == 0:
        return logits.sum() * 0.0, 0
    return F.cross_entropy(sl[mask].float(), tl[mask], reduction="sum"), n


def accumulate_window(model, microbatches: Sequence[Sequence[TrainExample]], collator: Collator, device: str, amp: bool,
                      scaler=None) -> tuple[float, int, int, bool]:
    """Forward/backward every micro-batch of one optimizer step. Each micro-batch loss is divided by the number of
    supervised tokens in the WHOLE window, so the accumulated gradient equals that of one big batch."""
    import torch
    n_sup = sum(e.n_supervised for mb in microbatches for e in mb)
    if n_sup == 0:
        raise TrainingAbort("optimizer step with zero supervised tokens")
    loss_sum, n_tok, nonfinite = 0.0, 0, False
    for mb in microbatches:
        b = {k: v.to(device) for k, v in collator(mb).items()}
        with _autocast(device, amp):
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).logits
        ls, _ = supervised_loss_sum(logits, b["labels"])
        nonfinite |= not bool(torch.isfinite(ls))
        loss = ls / n_sup
        (scaler.scale(loss) if scaler is not None else loss).backward()
        loss_sum += float(ls.detach())
        n_tok += int(b["attention_mask"].sum())
    return loss_sum, n_sup, n_tok, nonfinite


def _autocast(device: str, enabled: bool):
    import contextlib

    import torch
    return torch.autocast("cuda", dtype=torch.float16) if (enabled and device.startswith("cuda")) else contextlib.nullcontext()


def evaluate_loss(model, examples: Sequence[TrainExample], collator: Collator, batch_size: int, device: str, amp: bool) -> dict:
    """Token-weighted mean validation loss over all supervised tokens."""
    import torch
    was_training = model.training
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(examples), batch_size):
            b = {k: v.to(device) for k, v in collator(examples[s:s + batch_size]).items()}
            with _autocast(device, amp):
                logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).logits
            ls, k = supervised_loss_sum(logits, b["labels"])
            tot += float(ls)
            n += k
    if was_training:
        model.train()
    loss = tot / n if n else float("nan")
    return {"loss": loss, "supervised_tokens": n, "finite": math.isfinite(loss)}


# ----------------------------------------------------------------------------------------------- state
@dataclass
class TrainerState:
    global_step: int = 0
    epoch: int = 0
    step_in_epoch: int = 0
    best_val_loss: float | None = None
    best_step: int | None = None
    evals_without_improvement: int = 0
    consecutive_skipped: int = 0
    skipped_steps: int = 0
    nonfinite_losses: int = 0
    early_stopped: bool = False
    finished: bool = False
    train_seconds: float = 0.0
    tokens_seen: int = 0
    examples_seen: int = 0
    history: list = field(default_factory=list)
    eval_history: list = field(default_factory=list)
    peak_gpu_gib: float | None = None          # max over all sessions (a finalize-only session must not report ~0)


def _hms(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    import torch
    g = torch.Generator().manual_seed(seed * 1000 + epoch)
    return torch.randperm(n, generator=g).tolist()


def epoch_windows(n: int, micro: int, accum: int, seed: int, epoch: int) -> list[list[list[int]]]:
    order = epoch_order(n, seed, epoch)
    mbs = [order[i:i + micro] for i in range(0, n, micro)]
    return [mbs[i:i + accum] for i in range(0, len(mbs), accum)]


def _rng_state() -> dict:
    import torch
    st = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st: dict) -> None:
    import torch
    random.setstate(st["python"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


MANIFEST = "MANIFEST.json"
BEST_DIR = "best_adapter"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(d: Path) -> None:
    """Record size + SHA-256 of every file (re-read from disk), then the manifest's own hash in COMPLETE (written last)."""
    d = Path(d)
    files = {}
    for f in sorted(d.rglob("*")):
        if f.is_file() and f.name not in (MANIFEST, COMPLETE_MARK):
            files[f.relative_to(d).as_posix()] = {"size": f.stat().st_size, "sha256": _sha256(f)}
    (d / MANIFEST).write_text(json.dumps({"files": files}, indent=1), encoding="utf-8")
    (d / COMPLETE_MARK).write_text(_sha256(d / MANIFEST), encoding="utf-8")


def verify_dir(d: Path) -> list[str]:
    """Problems that make a checkpoint/adapter directory untrustworthy (empty list = intact). Re-hashes every file."""
    d = Path(d)
    if not d.is_dir():
        return [f"{d.name}: not a directory"]
    if not (d / COMPLETE_MARK).exists() or not (d / MANIFEST).exists():
        return [f"{d.name}: incomplete (missing COMPLETE/MANIFEST)"]
    if (d / COMPLETE_MARK).read_text(encoding="utf-8").strip() != _sha256(d / MANIFEST):
        return [f"{d.name}: manifest does not match COMPLETE marker"]
    try:
        files = json.loads((d / MANIFEST).read_text(encoding="utf-8"))["files"]
    except (ValueError, KeyError):
        return [f"{d.name}: unreadable manifest"]
    errs = []
    for rel, m in files.items():
        f = d / rel
        if not f.is_file():
            errs.append(f"{d.name}/{rel}: missing")
        elif f.stat().st_size != m["size"]:
            errs.append(f"{d.name}/{rel}: size {f.stat().st_size} != {m['size']}")
        elif _sha256(f) != m["sha256"]:
            errs.append(f"{d.name}/{rel}: sha256 mismatch (corrupt)")
    on_disk = {f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file() and f.name not in (MANIFEST, COMPLETE_MARK)}
    errs += [f"{d.name}/{rel}: not in manifest" for rel in sorted(on_disk - set(files))]
    return errs


def _checkpoint_dirs(out_dir: Path) -> list[Path]:
    d = Path(out_dir) / "checkpoints"
    if not d.exists():
        return []
    return sorted([p for p in d.iterdir() if p.is_dir() and p.name.startswith("step-")], key=lambda p: int(p.name.split("-")[-1]))


def list_checkpoints(out_dir: Path) -> list[Path]:
    """Checkpoint dirs that finished writing (COMPLETE marker). Use valid_checkpoints() before trusting one."""
    return [p for p in _checkpoint_dirs(out_dir) if (p / COMPLETE_MARK).exists()]


def valid_checkpoints(out_dir: Path) -> tuple[list[Path], dict[str, list[str]]]:
    """(intact checkpoints oldest->newest, {name: problems} for rejected ones). Full re-hash of every file."""
    ok, bad = [], {}
    for p in _checkpoint_dirs(out_dir):
        errs = verify_dir(p)
        if errs:
            bad[p.name] = errs
        else:
            ok.append(p)
    return ok, bad


def quarantine_rejected(out_dir: Path, rejected: dict[str, list[str]]) -> None:
    """Move corrupt/incomplete checkpoints aside (kept for forensics, never resumed from, never counted)."""
    root = Path(out_dir) / "checkpoints"
    for name in rejected:
        dst = root / "rejected" / f"{name}-{int(time.time())}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        (root / name).rename(dst)
    for t in root.glob(".tmp-*") if root.exists() else []:
        shutil.rmtree(t, ignore_errors=True)


def save_checkpoint(out_dir: Path, model, opt, sched, scaler, state: TrainerState, fingerprint: dict, keep: int) -> Path:
    """Written to a temp dir, hashed, marked COMPLETE, renamed, then RE-VERIFIED from disk (one retry). Older checkpoints
    are pruned only after the new one verified, and only intact ones count toward `keep`. best_adapter/ is never touched."""
    import torch
    root = Path(out_dir) / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    final = root / f"step-{state.global_step:06d}"
    for attempt in (1, 2):
        tmp = root / f".tmp-{final.name}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        trainable = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
        torch.save({"trainable": trainable, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None, "rng": _rng_state()}, tmp / STATE_FILE)
        (tmp / TRAINER_STATE).write_text(json.dumps({"state": state.__dict__, "fingerprint": fingerprint}, indent=1), encoding="utf-8")
        write_manifest(tmp)
        shutil.rmtree(final, ignore_errors=True)
        tmp.rename(final)
        errs = verify_dir(final)
        if not errs:
            break
        shutil.rmtree(final, ignore_errors=True)
        if attempt == 2:
            raise TrainingAbort(f"checkpoint {final.name} failed integrity verification twice after writing: {errs[:3]}")
    if keep:
        ok, _ = valid_checkpoints(out_dir)
        for old in ok[:-keep]:
            shutil.rmtree(old, ignore_errors=True)
    return final


def load_checkpoint(ckpt: Path, model, opt, sched, scaler, fingerprint: dict) -> TrainerState:
    import torch
    errs = verify_dir(ckpt)
    if errs:
        raise TrainingAbort(f"REFUSING to load corrupt/incomplete checkpoint: {errs[:3]}")
    meta = json.loads((ckpt / TRAINER_STATE).read_text(encoding="utf-8"))
    if meta["fingerprint"]["sha256"] != fingerprint["sha256"]:
        old, new = meta["fingerprint"], fingerprint
        diff = sorted(k for k in set(old) | set(new) if k != "sha256" and old.get(k) != new.get(k))
        if old.get("config") != new.get("config"):
            diff += [f"config.{s}" for s in sorted(set(old["config"]) | set(new["config"]))
                     if old["config"].get(s) != new["config"].get(s)]
        raise TrainingAbort(f"REFUSING to resume {ckpt}: fingerprint differs in {sorted(set(diff))}")
    blob = torch.load(ckpt / STATE_FILE, map_location="cpu", weights_only=False)
    params = dict(model.named_parameters())
    if set(blob["trainable"]) != {n for n, p in params.items() if p.requires_grad}:
        raise TrainingAbort("checkpoint trainable parameter names do not match the model")
    with torch.no_grad():
        for n, v in blob["trainable"].items():
            params[n].copy_(v.to(params[n].device, params[n].dtype))
    opt.load_state_dict(blob["optimizer"])
    sched.load_state_dict(blob["scheduler"])
    if scaler is not None and blob["scaler"] is not None:
        scaler.load_state_dict(blob["scaler"])
    _set_rng_state(blob["rng"])
    return TrainerState(**meta["state"])


# ----------------------------------------------------------------------------------------------- adapter export
def save_adapter(model, tok, path: Path, meta: dict, extras: dict | None = None) -> None:
    """Best-adapter write that never leaves the directory empty: new copy is built + hashed in <path>.tmp, the previous
    good copy is parked as <path>.old until the swap is done (recover_adapter_dir() restores it after a crash)."""
    import torch
    path = Path(path)
    tmp, old = path.with_name(path.name + ".tmp"), path.with_name(path.name + ".old")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, save_embedding_layers=False)
    tok.save_pretrained(tmp)
    (tmp / "adapter_metadata.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    for name, obj in (extras or {}).items():
        torch.save(obj, tmp / name)
    write_manifest(tmp)
    if path.exists():
        shutil.rmtree(old, ignore_errors=True)
        path.rename(old)
    tmp.rename(path)
    errs = verify_dir(path)
    if errs:
        shutil.rmtree(path, ignore_errors=True)
        if old.exists():
            old.rename(path)
        raise TrainingAbort(f"best adapter failed integrity verification after writing: {errs[:3]}")
    shutil.rmtree(old, ignore_errors=True)


def recover_adapter_dir(path: Path) -> list[str]:
    """After an interrupted swap: drop stale .tmp; if only .old exists restore it; if both exist keep the verified one."""
    path = Path(path)
    tmp, old = path.with_name(path.name + ".tmp"), path.with_name(path.name + ".old")
    actions = []
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
        actions.append("removed unfinished .tmp")
    if old.exists():
        if not path.exists() or verify_dir(path):
            if not verify_dir(old):
                shutil.rmtree(path, ignore_errors=True)
                old.rename(path)
                actions.append("restored previous best adapter from .old")
            else:
                shutil.rmtree(old, ignore_errors=True)
        else:
            shutil.rmtree(old, ignore_errors=True)
            actions.append("removed stale .old")
    return actions


def reconcile_best_adapter(state: TrainerState, out_dir: Path, log: Callable[[str], None] = print) -> None:
    """On resume: the best adapter must be intact and consistent with the restored trainer state, else abort.
    An adapter NEWER than the checkpoint (crash between 'new best saved' and 'checkpoint saved') with a lower validation
    loss is adopted: it is a genuinely evaluated, better adapter. Anything else inconsistent is refused."""
    path = Path(out_dir) / BEST_DIR
    for act in recover_adapter_dir(path):
        log(f"best adapter: {act}")
    if not path.exists():
        if state.best_step is not None:
            raise TrainingAbort(f"best adapter missing but trainer state says best step {state.best_step}; refusing to resume")
        return
    errs = verify_dir(path)
    if errs:
        raise TrainingAbort(f"best adapter is corrupt/incomplete: {errs[:3]}")
    meta = json.loads((path / "adapter_metadata.json").read_text(encoding="utf-8"))
    if state.best_val_loss is None or meta["val_loss"] < state.best_val_loss:
        if state.best_val_loss is None and state.global_step > 0 and state.eval_history:
            raise TrainingAbort("best adapter exists but trainer state has no best step; refusing to resume")
        log(f"best adapter (step {meta['step']}, val_loss {meta['val_loss']:.5f}) is newer than the checkpoint; adopting it")
        state.best_val_loss, state.best_step, state.evals_without_improvement = meta["val_loss"], meta["step"], 0
    elif not (meta["step"] == state.best_step and abs(meta["val_loss"] - state.best_val_loss) < 1e-9):
        raise TrainingAbort(f"best adapter (step {meta['step']}, loss {meta['val_loss']}) inconsistent with trainer state "
                            f"(step {state.best_step}, loss {state.best_val_loss})")


def reference_logits(model, examples: Sequence[TrainExample], collator: Collator, device: str, amp: bool):
    """Logits at supervised positions for a few examples (eval mode) -> used to verify adapter reload."""
    import torch
    was = model.training
    model.eval()
    outs = []
    with torch.no_grad():
        for e in examples:
            b = {k: v.to(device) for k, v in collator([e]).items()}
            with _autocast(device, amp):
                lg = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).logits
            m = b["labels"][:, 1:] != IGNORE_INDEX
            outs.append(lg[:, :-1, :][m].float().cpu())
    if was:
        model.train()
    return outs


def verify_adapter_reload(base_factory: Callable[[], Any], adapter_dir: Path, examples: Sequence[TrainExample],
                          ref: list, collator: Collator, device: str, amp: bool, tol: float, tok=None) -> dict:
    """Fresh base model + saved adapter must reproduce the reference logits; saved tokenizer must re-tokenize identically."""
    from peft import PeftModel
    from transformers import AutoTokenizer
    base = base_factory()
    m = PeftModel.from_pretrained(base, str(adapter_dir)).to(device)
    from src.model_loader import hub_kernel_status
    reloaded_kernels = hub_kernel_status(m)
    got = reference_logits(m, examples, collator, device, amp)
    diffs = [float((a - b).abs().max()) for a, b in zip(ref, got)]
    argmax = all(bool((a.argmax(-1) == b.argmax(-1)).all()) for a, b in zip(ref, got))
    rep = {"max_abs_logit_diff": max(diffs) if diffs else None, "tolerance": tol, "argmax_identical": argmax,
           "n_examples": len(examples), "hub_kernels_reloaded": reloaded_kernels}
    if tok is not None:
        t2 = AutoTokenizer.from_pretrained(str(adapter_dir))
        rep["tokenizer_identical"] = all(
            t2(tok.decode(e.input_ids), add_special_tokens=False)["input_ids"] == tok(tok.decode(e.input_ids), add_special_tokens=False)["input_ids"]
            for e in examples) and t2.chat_template == tok.chat_template and t2.eos_token_id == tok.eos_token_id
    rep["ok"] = (bool(diffs) and max(diffs) <= tol and argmax and rep.get("tokenizer_identical", True)
                 and reloaded_kernels["disabled"])
    del m, base
    return rep


# ----------------------------------------------------------------------------------------------- loss curve
def plot_loss_curve(state: TrainerState, path: Path, title: str) -> Path:
    from src.runtime_env import configure_headless_matplotlib
    configure_headless_matplotlib()        # BEFORE the import: an inherited invalid MPLBACKEND makes `import matplotlib` raise
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    tr = [(h["step"], h["loss"]) for h in state.history if h.get("loss") is not None and math.isfinite(h["loss"])]
    if tr:
        ax.plot(*zip(*tr), label="train loss (per optimizer step)", linewidth=1.2)
    va = [(h["step"], h["val_loss"]) for h in state.eval_history if math.isfinite(h["val_loss"])]
    if va:
        ax.plot(*zip(*va), marker="o", label="validation loss", linewidth=1.5)
    if state.best_step is not None:
        ax.axvline(state.best_step, linestyle="--", color="gray", label=f"best step {state.best_step}")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("token-weighted cross-entropy (supervised tokens)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    tmp = Path(path).with_name(Path(path).name + ".tmp.png")
    fig.savefig(tmp)
    plt.close(fig)
    if tmp.stat().st_size == 0 or tmp.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("loss curve is not a valid PNG")
    tmp.replace(path)
    return path


# ----------------------------------------------------------------------------------------------- training loop
def train(cfg: dict, model, tok, train_ex: Sequence[TrainExample], val_ex: Sequence[TrainExample], out_dir: Path, *,
          fingerprint: dict, device: str, resume: bool = False, base_factory: Callable[[], Any] | None = None,
          log: Callable[[str], None] = print, backup=None, finalize_only: bool = False) -> dict:
    """`model` must already be LoRA-wrapped (attach_lora). Returns a summary dict; artifacts are written to out_dir.

    `backup` (src.backup.ExternalBackup): every verified checkpoint and best adapter is mirrored + verified externally;
    a backup failure raises BackupError (training stops; the local copy stays resumable).
    `finalize_only`: never optimizes -- requires an intact checkpoint marked finished, then (re)runs finalization."""
    import torch
    from transformers import get_cosine_schedule_with_warmup

    t, ev, ck, sf = cfg["training"], cfg["evaluation"], cfg["checkpointing"], cfg["safety"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    amp = bool(t["fp16"]) and device.startswith("cuda")
    if t["fp16"] and not amp:
        raise TrainingAbort("training.fp16=true needs a CUDA device")
    random.seed(t["seed"])
    torch.manual_seed(t["seed"])
    collator = Collator(tok.pad_token_id)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t["learning_rate"], betas=tuple(t.get("adam_betas", (0.9, 0.999))),
                            eps=t.get("adam_eps", 1e-8), weight_decay=t.get("weight_decay", 0.0))
    n_total = total_steps(cfg, len(train_ex))
    n_warm = math.ceil(t["warmup_ratio"] * n_total)
    sched = get_cosine_schedule_with_warmup(opt, n_warm, n_total)
    scaler = torch.amp.GradScaler("cuda") if amp else None
    state = TrainerState()
    ckpts, rejected = valid_checkpoints(out_dir)
    if rejected:
        for name, errs in rejected.items():
            log(f"REJECTED checkpoint {name}: {errs[:2]}")
        if not resume:
            raise TrainingAbort(f"{out_dir} contains unusable checkpoints {sorted(rejected)}; use a new output dir or --resume")
        if not ckpts:   # nothing intact to resume from: refuse WITHOUT touching the evidence
            raise TrainingAbort("--resume requested but every checkpoint is corrupt/incomplete; refusing to silently restart")
        quarantine_rejected(out_dir, rejected)
    if finalize_only:
        if not ckpts:
            raise TrainingAbort("--finalize-only: no intact checkpoint in the run directory (restore one first)")
        if not json.loads((ckpts[-1] / TRAINER_STATE).read_text(encoding="utf-8"))["state"].get("finished"):
            raise TrainingAbort(f"--finalize-only: newest checkpoint {ckpts[-1].name} is not a finished run; "
                                "use --resume to continue training instead")
        resume = True
    if ckpts and not resume:
        raise TrainingAbort(f"{out_dir} already has checkpoints ({ckpts[-1].name}); pass resume or use a new output dir")
    if resume and ckpts:
        state = load_checkpoint(ckpts[-1], model, opt, sched, scaler, fingerprint)
        log(f"resumed from {ckpts[-1].name}: step {state.global_step}, epoch {state.epoch}, step_in_epoch {state.step_in_epoch}")
        reconcile_best_adapter(state, out_dir, log)
        # steps logged after the checkpoint are re-run: rewrite the log from the restored history (no duplicates)
        with open(out_dir / "train_log.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(h) + "\n" for h in state.history)
    elif resume and ((out_dir / "train_log.jsonl").exists() or (out_dir / BEST_DIR).exists()):
        log("no checkpoint yet (crash before the first save): restarting from step 0, discarding the partial log/best adapter")
        (out_dir / "train_log.jsonl").unlink(missing_ok=True)
        shutil.rmtree(out_dir / BEST_DIR, ignore_errors=True)
        recover_adapter_dir(out_dir / BEST_DIR)
        shutil.rmtree(out_dir / BEST_DIR, ignore_errors=True)
    elif not resume and ((out_dir / "train_log.jsonl").exists() or (out_dir / BEST_DIR).exists()):
        raise TrainingAbort(f"{out_dir} has a log/best adapter from another run; use a new output dir")
    if state.finished:
        log("checkpoint says training already finished: no optimizer steps will run; finalizing")
    model.train()
    from src.model_loader import assert_no_hub_kernels
    assert_no_hub_kernels(model, "train mode")
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    spe = steps_per_epoch(len(train_ex), t["micro_batch_size"], t["gradient_accumulation_steps"])
    meta = {"steps_per_epoch": spe, "total_steps": n_total, "warmup_steps": n_warm, "amp_fp16": amp, "device": device,
            "effective_batch_size": t["micro_batch_size"] * t["gradient_accumulation_steps"],
            "n_train": len(train_ex), "n_validation": len(val_ex)}
    (out_dir / "schedule.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    ref_examples = list(val_ex[:2])

    def do_eval() -> bool:
        """Validation + best-adapter selection. Returns True if early stopping triggers."""
        r = evaluate_loss(model, val_ex, collator, ev["eval_batch_size"], device, amp)
        rec = {"step": state.global_step, "epoch": state.epoch, "val_loss": r["loss"], "supervised_tokens": r["supervised_tokens"]}
        if not r["finite"]:
            state.eval_history.append(rec)
            raise TrainingAbort(f"non-finite validation loss at step {state.global_step}")
        improved = state.best_val_loss is None or r["loss"] < state.best_val_loss - ev["early_stopping_min_delta"]
        rec["improved"] = improved
        state.eval_history.append(rec)
        log(f"[eval] step {state.global_step} val_loss {r['loss']:.5f}{' *best*' if improved else ''}")
        if improved:
            state.best_val_loss, state.best_step = r["loss"], state.global_step
            state.evals_without_improvement = 0
            save_adapter(model, tok, out_dir / BEST_DIR, {"step": state.global_step, "epoch": state.epoch,
                         "val_loss": r["loss"], "fingerprint": fingerprint, "selection": "lowest validation loss"},
                         extras={"reload_reference.pt": reference_logits(model, ref_examples, collator, device, amp)})
            log(f"[best] adapter saved + verified for step {state.global_step}")
            if backup is not None:
                backup.best_adapter(out_dir / BEST_DIR)
        else:
            state.evals_without_improvement += 1
        pat = ev["early_stopping_patience"]
        return pat is not None and state.evals_without_improvement >= pat

    def _save_ckpt() -> None:
        path = save_checkpoint(out_dir, model, opt, sched, scaler, state, fingerprint, ck["save_total_limit"])
        log(f"[ckpt] {path.name} saved + verified")
        if backup is not None:
            backup.checkpoint(path)

    stop = state.finished or state.early_stopped
    t_start = time.perf_counter()
    while not stop and state.epoch < t["epochs"] and state.global_step < n_total:
        windows = epoch_windows(len(train_ex), t["micro_batch_size"], t["gradient_accumulation_steps"], t["seed"], state.epoch)
        for w_idx in range(state.step_in_epoch, len(windows)):
            win = windows[w_idx]
            t0 = time.perf_counter()
            loss_sum, n_sup, n_tok, nonfinite = accumulate_window(model, [[train_ex[i] for i in mb] for mb in win],
                                                                  collator, device, amp, scaler)
            if scaler:
                scaler.unscale_(opt)
            grads_finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in params)
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, t["max_grad_norm"]))
            if nonfinite:
                state.nonfinite_losses += 1
            if scaler:
                before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                skipped = scaler.get_scale() < before
            else:
                skipped = nonfinite or not grads_finite
                if not skipped:
                    opt.step()
            opt.zero_grad(set_to_none=True)
            lr = sched.get_last_lr()[0]
            sched.step()
            state.global_step += 1
            state.step_in_epoch = w_idx + 1
            state.skipped_steps += skipped
            state.consecutive_skipped = state.consecutive_skipped + 1 if skipped else 0
            state.tokens_seen += n_tok
            state.examples_seen += sum(len(mb) for mb in win)
            dt = time.perf_counter() - t0
            state.train_seconds += dt
            rec = {"step": state.global_step, "epoch": state.epoch, "loss": loss_sum / n_sup if not nonfinite else None,
                   "lr": lr, "grad_norm": gnorm if math.isfinite(gnorm) else None, "grads_finite": grads_finite,
                   "skipped": bool(skipped), "loss_scale": scaler.get_scale() if scaler else None,
                   "supervised_tokens": n_sup, "tokens": n_tok, "seconds": round(dt, 4)}
            state.history.append(rec)
            with open(out_dir / "train_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if state.global_step % max(1, cfg.get("logging_steps", 10)) == 0 or state.global_step in (1, 2, 5):
                recent = [h["seconds"] for h in state.history[-10:]]
                mean_s = sum(recent) / len(recent)
                eta = (n_total - state.global_step) * mean_s
                peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.startswith("cuda") else None
                if peak is not None:
                    state.peak_gpu_gib = max(state.peak_gpu_gib or 0.0, peak)
                log(f"step {state.global_step}/{n_total} ep {state.epoch} loss {rec['loss']} lr {lr:.3e} gn {gnorm:.3f}"
                    f"{' SKIPPED' if skipped else ''} | {mean_s:.2f} s/step (last {len(recent)}) | ETA {_hms(eta)} "
                    f"(optimizer steps only; excludes evals/checkpoints) | peak GPU {peak if peak is not None else 'n/a'} GiB")
                (out_dir / "progress.json").write_text(json.dumps({
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "step": state.global_step, "total_steps": n_total,
                    "epoch": state.epoch, "loss": rec["loss"], "lr": lr, "mean_step_seconds_recent": round(mean_s, 3),
                    "eta_seconds_steps_only": round(eta, 1), "peak_gpu_memory_gib": peak, "skipped_steps": state.skipped_steps,
                    "best_val_loss": state.best_val_loss, "best_step": state.best_step}), encoding="utf-8")
                if state.global_step == 5:
                    log(f"[projection] ~{_hms(n_total * mean_s)} for all {n_total} optimizer steps at the measured speed "
                        f"(early estimate; add time for {len(state.eval_history) + 1}+ validation passes and checkpoint saves)")
            if state.nonfinite_losses > sf["max_nonfinite_losses"]:
                raise TrainingAbort(f"too many non-finite losses ({state.nonfinite_losses})")
            if state.consecutive_skipped > sf["max_consecutive_skipped_steps"]:
                raise TrainingAbort(f"{state.consecutive_skipped} consecutive skipped optimizer steps")
            last = state.global_step >= n_total
            if (ev["eval_steps"] and state.global_step % ev["eval_steps"] == 0) or last:
                if do_eval():
                    state.early_stopped = True
                    log(f"early stopping at step {state.global_step}")
            if last or state.early_stopped:
                state.finished = True
            if state.finished or (ck["save_steps"] and state.global_step % ck["save_steps"] == 0):
                _save_ckpt()
            if state.finished:
                stop = True
                break
        if not stop:
            state.epoch += 1
            state.step_in_epoch = 0
            if ev.get("eval_each_epoch", True) and not (ev["eval_steps"] and state.global_step % ev["eval_steps"] == 0):
                if do_eval():
                    state.early_stopped = state.finished = stop = True
            _save_ckpt()
    wall = time.perf_counter() - t_start
    if device.startswith("cuda"):
        state.peak_gpu_gib = max(state.peak_gpu_gib or 0.0, round(torch.cuda.max_memory_allocated() / 2**30, 3))
    summary = {"global_step": state.global_step, "epochs_completed": epochs_completed(state.epoch, state.step_in_epoch, spe),
               "last_epoch_index_zero_based": state.epoch, "finished": state.finished,
               "early_stopped": state.early_stopped, "best_val_loss": state.best_val_loss, "best_step": state.best_step,
               "skipped_steps": state.skipped_steps, "nonfinite_losses": state.nonfinite_losses,
               "train_seconds_total": round(state.train_seconds, 2), "wall_seconds_this_session": round(wall, 2),
               "tokens_seen": state.tokens_seen, "examples_seen": state.examples_seen,
               "tokens_per_second": round(state.tokens_seen / state.train_seconds, 2) if state.train_seconds else None,
               "examples_per_second": round(state.examples_seen / state.train_seconds, 3) if state.train_seconds else None,
               "peak_gpu_memory_gib": state.peak_gpu_gib, "finalize_only_session": finalize_only, **meta}
    return finalize(cfg, state, summary, out_dir, tok=tok, collator=collator, ref_examples=ref_examples, device=device,
                    amp=amp, base_factory=base_factory, backup=backup, log=log)


def finalize(cfg: dict, state: TrainerState, summary: dict, out_dir: Path, *, tok, collator, ref_examples, device: str,
             amp: bool, base_factory, backup=None, log: Callable[[str], None] = print) -> dict:
    """Post-optimization steps, ordered so that nothing optional can destroy completed work, and safe to repeat:
    1. durable records (loss history, provisional summary) -> 2. backup -> 3. loss curve (failure recorded, not fatal
    here) -> 4. best-adapter integrity + reload check -> 5. final summary + backup. Never writes the best adapter or a
    checkpoint. `complete` is True only when optimization finished AND the loss curve AND the reload check succeeded."""
    import torch
    out_dir = Path(out_dir)

    def write_summary(s: dict) -> None:
        tmp = out_dir / "training_summary.json.tmp"
        tmp.write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")
        tmp.replace(out_dir / "training_summary.json")

    (out_dir / "loss_history.json").write_text(json.dumps({"train": state.history, "validation": state.eval_history,
                                                           "lr": [[h["step"], h["lr"]] for h in state.history]}, indent=1), encoding="utf-8")
    summary["finalization"] = {"status": "in_progress", "loss_curve": None, "adapter_reload_check": None}
    summary["complete"] = False
    write_summary(summary)
    if backup is not None:
        backup.run_files()
    fin = summary["finalization"]
    log("[finalize] optimization records saved; generating loss curve")
    try:
        p = plot_loss_curve(state, out_dir / "loss_curve.png", cfg.get("run_name", "LoRA fine-tuning"))
        fin["loss_curve"] = {"ok": True, "path": p.name, "bytes": p.stat().st_size}
        log(f"[finalize] loss curve written ({p.stat().st_size} bytes)")
    except Exception as e:  # noqa: BLE001 - recorded; the trained adapter and checkpoints are untouched
        fin["loss_curve"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:500]}"}
        log(f"[finalize] LOSS CURVE FAILED (artifacts preserved; re-run with --finalize-only): {fin['loss_curve']['error']}")
    best_dir = out_dir / BEST_DIR
    summary["best_adapter_integrity_errors"] = verify_dir(best_dir) if best_dir.exists() else ["best_adapter missing"]
    if base_factory is not None and not summary["best_adapter_integrity_errors"]:
        log("[finalize] verifying best adapter reload on a fresh base model")
        try:
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            ref = torch.load(best_dir / "reload_reference.pt", weights_only=False)
            summary["adapter_reload_check"] = verify_adapter_reload(
                base_factory, best_dir, ref_examples, ref, collator, device, amp,
                cfg["evaluation"].get("reload_logit_tolerance", 1e-3), tok)
        except Exception as e:  # noqa: BLE001 - recorded as a failed check
            summary["adapter_reload_check"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:500]}"}
        log(f"[finalize] adapter reload check: {summary['adapter_reload_check']}")
    fin["adapter_reload_check"] = (summary.get("adapter_reload_check") or {}).get("ok")
    curve_ok = bool(fin["loss_curve"] and fin["loss_curve"].get("ok"))
    summary["complete"] = bool(state.finished and curve_ok and fin["adapter_reload_check"] is True
                               and not summary["best_adapter_integrity_errors"])
    fin["status"] = "complete" if summary["complete"] else "incomplete"
    write_summary(summary)
    if backup is not None:
        backup.run_files()
    log(f"[finalize] {fin['status'].upper()}: finished={state.finished} loss_curve={curve_ok} "
        f"reload={fin['adapter_reload_check']} best_step={state.best_step}")
    return summary
