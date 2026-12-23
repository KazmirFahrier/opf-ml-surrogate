"""Small shared helpers: config loading, RNG seeding, path handling."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str = "config/default.yaml", overrides: dict | None = None) -> dict:
    """Load the YAML config and apply optional CLI overrides.

    Overrides use dotted keys, e.g. {"data.n_samples": 20000}.
    """
    with open(path, "r") as fh:
        cfg = yaml.safe_load(fh)

    if overrides:
        for dotted, value in overrides.items():
            _set_dotted(cfg, dotted, value)

    # Resolve {grid} placeholders that appear in path templates.
    grid = cfg["grid"]
    cfg["data"]["raw_path"] = cfg["data"]["raw_path"].format(grid=grid)
    return cfg


def _set_dotted(d: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def set_seed(seed: int) -> None:
    """Seed python, numpy and (if available) torch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # torch is optional for the sklearn-only path
        pass


def ensure_dirs(cfg: dict) -> None:
    for key in ("data_dir", "models_dir", "results_dir", "figures_dir"):
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)


def grid_tag(cfg: dict) -> str:
    """A short identifier used in output filenames, e.g. 'case14_gen_setpoints'."""
    return f"{cfg['grid']}_{cfg['target']}"


def save_json(result: dict, name: str, folder: str = "artifacts/results") -> Path:
    """Write one script's result where 05_paper_figures.py looks for it."""
    path = Path(folder) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(f"[save] {path}")
    return path
