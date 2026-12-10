"""Config loading and the on-disk layout of the dataset pipeline (shared by all data scripts)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "data.yaml"
CATALOG_PATH = PROJECT_ROOT / "configs" / "scenario_catalog.yaml"
PROMPT_PATH = PROJECT_ROOT / "prompts" / "dataset_generation.md"


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass(frozen=True)
class Layout:
    """All paths for one profile (final dataset or pilot). Internal metadata never goes into split files."""
    root: Path

    @property
    def scenarios_dir(self) -> Path: return self.root / "scenarios"
    def scenarios(self, split: str) -> Path: return self.scenarios_dir / f"{split}.scenarios.jsonl"
    @property
    def families(self) -> Path: return self.scenarios_dir / "families.json"
    @property
    def batches_dir(self) -> Path: return self.root / "batches"
    @property
    def manifest(self) -> Path: return self.batches_dir / "manifest.json"
    @property
    def regen_needed(self) -> Path: return self.batches_dir / "regen_needed.txt"
    @property
    def responses_dir(self) -> Path: return self.root / "raw" / "responses"
    @property
    def generated_log(self) -> Path: return self.root / "raw" / "generated.jsonl"
    def split_file(self, split: str) -> Path: return self.root / f"{split}.jsonl"
    def meta_file(self, split: str) -> Path: return self.root / "metadata" / f"{split}.meta.jsonl"
    @property
    def audit_dir(self) -> Path: return self.root / "audit"


def load_profile(profile: str, data_root: str | None = None) -> tuple[dict, dict, dict, Layout]:
    """Returns (data_config, catalog, profile_settings, layout)."""
    cfg = load_yaml(CONFIG_PATH)
    cat = load_yaml(CATALOG_PATH)
    if profile not in cfg["profiles"]:
        raise SystemExit(f"unknown profile {profile!r}; choose from {list(cfg['profiles'])}")
    prof = dict(cfg["profiles"][profile])
    prof["name"] = profile
    prof["seed"] = cfg["seed"] + prof.get("seed_offset", 0)
    root = Path(data_root) if data_root else PROJECT_ROOT / prof["data_root"]
    return cfg, cat, prof, Layout(root)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
