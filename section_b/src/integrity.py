"""Frozen-dataset integrity checks shared by evaluation and training."""
from __future__ import annotations

import json
from pathlib import Path

from src.dataset_io import sha256_file


def load_manifest(root: Path) -> dict:
    mp = Path(root) / "DATASET_MANIFEST.json"
    return json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}


def verify_dataset(root: Path) -> list[str]:
    """Files whose SHA-256 differs from data/DATASET_MANIFEST.json (empty list = frozen data intact)."""
    root = Path(root)
    m = load_manifest(root)
    if not m:
        return ["DATASET_MANIFEST.json (missing)"]
    return [k for k, h in m["sha256"].items() if not (root / k).exists() or sha256_file(root / k) != h]


def split_sha256(root: Path, split: str) -> str | None:
    return load_manifest(root).get("sha256", {}).get(f"{split}.jsonl")
