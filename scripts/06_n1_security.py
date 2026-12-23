#!/usr/bin/env python
"""Step 6 -- N-1 contingency security of ML dispatches vs. the optimal dispatch.

For each trained model on a grid, screens single-line outages on both the
predicted and the true OPF dispatch and reports the fraction that stay within
limits (see opfml/contingency.py). Both dispatches face the same outages, and the
gap comes with a 95% interval. Writes <grid>_<target>_n1.csv, and every operating
point with its demand to <grid>_<target>_n1_points.csv.

    python scripts/06_n1_security.py --grid case118 --m_samples 40 --k 20
    python scripts/06_n1_security.py --grid case39 --m_samples 40 --k 0    # every line
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd
from opfml.datagen import load_table
from opfml.dataset import build_splits
from opfml.evaluate import n1_metrics
from opfml.train import load_bundle
from opfml.utils import ensure_dirs, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--grid", default=None)
    ap.add_argument("--m_samples", type=int, default=40)
    ap.add_argument("--k", type=int, default=20, help="line outages drawn per operating point; 0 screens every line")
    args = ap.parse_args()

    cfg = load_config(args.config, {"grid": args.grid} if args.grid else {})
    ensure_dirs(cfg)
    df = load_table(cfg["data"]["raw_path"])
    split = build_splits(df, cfg["target"], cfg["split"])

    models_dir = Path(cfg["paths"]["models_dir"])
    pattern = f"{cfg['grid']}_{cfg['target']}_*.joblib"
    bundles = sorted(models_dir.glob(pattern))
    if not bundles:
        raise SystemExit(f"No trained models matching {pattern}. Run 02_train.py first.")

    rows, points = [], []
    for b in bundles:
        bundle = load_bundle(b)
        print(f"[n1] {cfg['grid']}/{bundle['name']} ...", flush=True)
        row = {"grid": cfg["grid"], "model": bundle["name"]}
        row.update(n1_metrics(bundle, split, cfg, m_samples=args.m_samples, k_contingencies=args.k or None))
        points += [{"model": bundle["name"], **p} for p in row.pop("n1_points")]
        rows.append(row)

    out = Path(cfg["paths"]["results_dir"]) / f"{cfg['grid']}_{cfg['target']}_n1.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(points).round(4).to_csv(out.with_name(out.stem + "_points.csv"), index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(f"[n1] saved {out}")


if __name__ == "__main__":
    main()
