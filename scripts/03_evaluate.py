#!/usr/bin/env python
"""Step 3 -- evaluate every trained model (accuracy, feasibility, speed).

    python scripts/03_evaluate.py
    python scripts/03_evaluate.py --grid case30 --max_physics 500
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd
from opfml.datagen import load_table
from opfml.dataset import build_splits
from opfml.evaluate import evaluate_bundle, results_table, solver_time
from opfml.train import load_bundle
from opfml.utils import ensure_dirs, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--grid", default=None)
    ap.add_argument("--max_physics", type=int, default=None,
                    help="cap the number of test samples used for the physics eval")
    args = ap.parse_args()

    overrides = {"grid": args.grid} if args.grid else {}
    cfg = load_config(args.config, overrides)
    ensure_dirs(cfg)

    df = load_table(cfg["data"]["raw_path"])
    split = build_splits(df, cfg["target"], cfg["split"])

    models_dir = Path(cfg["paths"]["models_dir"])
    pattern = f"{cfg['grid']}_{cfg['target']}_*.joblib"
    bundles = sorted(models_dir.glob(pattern))
    if not bundles:
        raise SystemExit(f"No trained models matching {pattern}. Run 02_train.py first.")

    opf_time = solver_time(split, cfg)      # one reference time for all models
    rows = []
    for b in bundles:
        bundle = load_bundle(b)
        print(f"[eval] {bundle['name']} ...")
        row = evaluate_bundle(bundle, split, cfg, max_physics=args.max_physics,
                              opf_time=opf_time)
        row["grid"] = cfg["grid"]          # tag for cross-grid paper figures
        rows.append(row)

    table = results_table(rows)
    out = Path(cfg["paths"]["results_dir"]) / f"{cfg['grid']}_{cfg['target']}_results.csv"
    table.to_csv(out, index=False)

    pd.set_option("display.width", 200, "display.max_columns", 50)
    print("\n=== Results ===")
    print(table.round(4).to_string(index=False))
    print(f"\n[save] {out}")


if __name__ == "__main__":
    main()
