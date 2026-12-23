#!/usr/bin/env python
"""Step 4 -- quick figures for one grid: cost gap, violations, speed, neural network.

    python scripts/04_make_figures.py --grid case30

Writes fig_<name>_<grid>.png and .pdf to artifacts/figures. The figures of the README
and the papers come from 05_paper_figures.py.
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd
from opfml.datagen import load_table
from opfml.dataset import build_splits
from opfml.evaluate import predict_physical
from opfml.plots import (
    learning_curve,
    optimality_gap_bars,
    pred_vs_true_scatter,
    speedup_vs_accuracy,
    violation_bars,
)
from opfml.train import load_bundle
from opfml.utils import ensure_dirs, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--grid", default=None)
    args = ap.parse_args()

    overrides = {"grid": args.grid} if args.grid else {}
    cfg = load_config(args.config, overrides)
    ensure_dirs(cfg)
    fig_dir, grid = cfg["paths"]["figures_dir"], cfg["grid"]

    results_path = Path(cfg["paths"]["results_dir"]) / f"{cfg['grid']}_{cfg['target']}_results.csv"
    if results_path.exists():
        results = pd.read_csv(results_path)
        optimality_gap_bars(results, fig_dir, f"fig_optimality_gap_{grid}")
        violation_bars(results, fig_dir, f"fig_violation_rate_{grid}")
        speedup_vs_accuracy(results, fig_dir, f"fig_speed_accuracy_{grid}")
        print(f"[fig] wrote gap / violation / speed figures to {fig_dir}")

    # Model-specific figures (learning curve + scatter) from the MLP if present.
    df = load_table(cfg["data"]["raw_path"])
    split = build_splits(df, cfg["target"], cfg["split"])
    models_dir = Path(cfg["paths"]["models_dir"])

    mlp_path = models_dir / f"{cfg['grid']}_{cfg['target']}_mlp.joblib"
    if mlp_path.exists():
        bundle = load_bundle(mlp_path)
        hist = getattr(bundle["model"], "history", None)
        if hist and hist.get("train"):
            learning_curve(hist, fig_dir, f"fig_learning_curve_{grid}")
        y_pred = predict_physical(bundle, split)
        y_true = split.y_scaler.inverse_transform(split.y_test)
        pred_vs_true_scatter(y_true, y_pred, bundle["target_cols"], fig_dir, f"fig_pred_vs_true_{grid}")
        print(f"[fig] wrote learning-curve + scatter to {fig_dir}")


if __name__ == "__main__":
    main()
