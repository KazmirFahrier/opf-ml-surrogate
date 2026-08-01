#!/usr/bin/env python
"""Step 1 -- generate the AC-OPF dataset for one grid.

Examples
--------
    python scripts/01_generate_data.py
    python scripts/01_generate_data.py --grid case30 --n_samples 20000
"""
import argparse

import _bootstrap  # noqa: F401  (path shim)
from opfml.datagen import generate_dataset
from opfml.grids import grid_summary, load_grid
from opfml.utils import ensure_dirs, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--grid", default=None)
    ap.add_argument("--n_samples", type=int, default=None)
    args = ap.parse_args()

    overrides = {}
    if args.grid:
        overrides["grid"] = args.grid
    if args.n_samples:
        overrides["data.n_samples"] = args.n_samples

    cfg = load_config(args.config, overrides)
    ensure_dirs(cfg)

    print(f"[grid] {cfg['grid']}: {grid_summary(load_grid(cfg['grid']))}")
    generate_dataset(cfg)


if __name__ == "__main__":
    main()
