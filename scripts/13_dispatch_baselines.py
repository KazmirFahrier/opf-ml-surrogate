#!/usr/bin/env python
"""Step 13 -- simple references for the four dispatch models.

A benchmark needs to show what the task is worth without a real model. This script
scores four references through the same evaluation as 03_evaluate.py:

optimum        the AC-OPF answer itself. Its violation rate shows whether the
               limit check is fair: it should be zero.
training_mean  the average dispatch of the training split, whatever the demand.
total_demand   the 25 training scenarios with the closest total active demand,
               averaged. One input, no learning.
xgboost_total  the benchmark's XGBoost with total active and reactive demand as
               two extra inputs.

    python scripts/13_dispatch_baselines.py --grid case39

Requires a dataset from 01_generate_data.py. Writes <grid>_<target>_baselines.csv.
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor

from opfml.datagen import load_table
from opfml.dataset import build_splits
from opfml.evaluate import evaluate_bundle, solver_time
from opfml.models import make_xgboost
from opfml.utils import ensure_dirs, load_config


class Fixed:
    """Returns stored answers for the test split, in the order of its rows."""

    def __init__(self, answers):
        self.answers = answers

    def predict(self, X):
        return self.answers[:len(X)]


class NearestDemand:
    def __init__(self, column, neighbours=25):
        self.column = column
        self.knn = KNeighborsRegressor(neighbours)

    def fit(self, split):
        self.knn.fit(split.X_train[:, [self.column]], split.y_train)
        return self

    def predict(self, X):
        return self.knn.predict(X[:, [self.column]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--grid", default=None)
    ap.add_argument("--max_physics", type=int, default=None)
    args = ap.parse_args()

    overrides = {"split.total_demand_feature": True}
    if args.grid:
        overrides["grid"] = args.grid
    cfg = load_config(args.config, overrides)
    ensure_dirs(cfg)
    split = build_splits(load_table(cfg["data"]["raw_path"]), cfg["target"], cfg["split"])

    models = {
        "optimum": Fixed(split.y_test),
        "training_mean": Fixed(np.zeros_like(split.y_test)),     # targets are standardised
        "total_demand": NearestDemand(split.input_cols.index("p_total")).fit(split),
        "xgboost_total": make_xgboost(cfg).fit(split),
    }
    opf_time = solver_time(split, cfg)
    rows = []
    for name, model in models.items():
        bundle = {"name": name, "model": model, "y_scaler": split.y_scaler,
                  "target_cols": split.target_cols}
        print(f"[baseline] {name} ...", flush=True)
        rows.append({**evaluate_bundle(bundle, split, cfg, args.max_physics, opf_time),
                     "grid": cfg["grid"]})

    table = pd.DataFrame(rows)
    out = Path(cfg["paths"]["results_dir"]) / f"{cfg['grid']}_{cfg['target']}_baselines.csv"
    table.to_csv(out, index=False)
    print(table[["model", "mae_pg", "opt_gap_mean_pct", "violation_rate",
                 "violation_rate_network", "violation_rate_reactive"]].round(4).to_string(index=False))
    print(f"[save] {out}")


if __name__ == "__main__":
    main()
