#!/usr/bin/env python
"""Step 2 -- train the surrogate models listed in the config.

    python scripts/02_train.py
    python scripts/02_train.py --grid case30 --models mlp,xgboost
"""
import argparse

import _bootstrap  # noqa: F401
from opfml.datagen import load_table
from opfml.dataset import build_splits
from opfml.train import save_bundle, train_model
from opfml.utils import ensure_dirs, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--grid", default=None)
    ap.add_argument("--models", default=None, help="comma-separated subset override")
    args = ap.parse_args()

    overrides = {}
    if args.grid:
        overrides["grid"] = args.grid
    if args.models:
        overrides["models.run"] = args.models.split(",")

    cfg = load_config(args.config, overrides)
    ensure_dirs(cfg)

    df = load_table(cfg["data"]["raw_path"])
    split = build_splits(df, cfg["target"], cfg["split"])
    print(f"[data] train={len(split.X_train)} val={len(split.X_val)} "
          f"test={len(split.X_test)} | in={split.n_in} out={split.n_out}")

    for name in cfg["models"]["run"]:
        rec = train_model(name, split, cfg)
        path = save_bundle(name, rec["model"], split, cfg)
        print(f"[save] {name} -> {path}")


if __name__ == "__main__":
    main()
