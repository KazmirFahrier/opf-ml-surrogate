"""Fit surrogate models and persist them alongside their dataset split."""
from __future__ import annotations

import time
from pathlib import Path

import joblib

from .models import build_model
from .utils import set_seed


def train_model(name: str, split, cfg) -> dict:
    """Train one model; return a small record with fit time + the model object."""
    set_seed(cfg["split"]["seed"])            # start weights and batches of the neural network
    model = build_model(name, cfg)
    t0 = time.perf_counter()
    model.fit(split)
    fit_time = time.perf_counter() - t0
    print(f"[train] {name:14s} fit in {fit_time:6.1f}s")
    return {"name": name, "model": model, "fit_time_s": fit_time}


def save_bundle(name: str, model, split, cfg) -> Path:
    """Persist model + scalers + column metadata for later evaluation."""
    out = Path(cfg["paths"]["models_dir"]) / f"{cfg['grid']}_{cfg['target']}_{name}.joblib"
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "name": name,
            "model": model,
            "x_scaler": split.x_scaler,
            "y_scaler": split.y_scaler,
            "input_cols": split.input_cols,
            "target_cols": split.target_cols,
        },
        out,
    )
    return out


def load_bundle(path) -> dict:
    return joblib.load(path)
