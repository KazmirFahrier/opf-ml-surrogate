#!/usr/bin/env python
"""Step 1 -- generate the AC-OPF dataset for one grid.

Examples
--------
    python scripts/01_generate_data.py
    python scripts/01_generate_data.py --grid case30 --n_samples 20000
    python scripts/01_generate_data.py --grid case118 --workers 4
    python scripts/01_generate_data.py --grid case300 --n_samples 300 --wide_band

``--wide_band`` applies the limits of the transfer study (0.90-1.10 pu, see
opfml/grids.load_wide_band_grid) and writes data/<grid>_wb.parquet.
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
    ap.add_argument("--workers", type=int, default=1, help="scenarios solved side by side")
    ap.add_argument("--wide_band", action="store_true",
                    help="use the transfer study's limits and write data/<grid>_wb.parquet")
    args = ap.parse_args()

    overrides = {}
    if args.grid:
        overrides["grid"] = args.grid
    if args.n_samples:
        overrides["data.n_samples"] = args.n_samples
    if args.wide_band:
        overrides["data.wide_band"] = True
        overrides["data.raw_path"] = "data/{grid}_wb.parquet"

    cfg = load_config(args.config, overrides)
    ensure_dirs(cfg)

    print(f"[grid] {cfg['grid']}: {grid_summary(load_grid(cfg['grid']))}")
    generate_dataset(cfg, workers=args.workers)


if __name__ == "__main__":
    main()
