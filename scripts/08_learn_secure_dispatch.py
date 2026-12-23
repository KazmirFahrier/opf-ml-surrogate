#!/usr/bin/env python
"""Step 8 -- learning the secure dispatch (the SC-OPF surrogate capstone).

Generates SC-DCOPF labels for a grid's load samples, trains one surrogate to
imitate the base AC-OPF active dispatch and one to imitate the SC-DCOPF (secure)
dispatch, then compares the AC N-1 security of four dispatch sources on a held-out
test set: outages without an overload, and outages that also keep every voltage in
its band.

Every source sets active power only. The voltage setpoints are the ones shipped
with the grid, moved into the bus limits, so the "base AC-OPF" row is not the full
optimum of script 14.

    python scripts/08_learn_secure_dispatch.py --grid case39 --n 1300 --eval 60 --workers 4

Requires a dataset from 01_generate_data.py (data/<grid>_raw.csv|parquet) whose
rows carry the optimal Pg (pg_* columns).
"""
import argparse
from multiprocessing import get_context

import _bootstrap  # noqa: F401
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor

from opfml.datagen import load_table
from opfml.grids import load_grid
from opfml.sampling import apply_scenario
from opfml.contingency import islanding_lines, outage_shares
from opfml.feasibility import clip_voltage_setpoints
from opfml.scdcopf import solve_scdcopf
from opfml.utils import save_json


_W: dict = {}


def _start(grid, margin, gidx):
    net = load_grid(grid)
    clip_voltage_setpoints(net)
    _W.update(net=net, island=islanding_lines(net), margin=margin, gidx=gidx)


def _set_dispatch(pg):
    for g, p in zip(_W["gidx"], pg):
        _W["net"].gen.at[g, "p_mw"] = float(p)


def _secure_label(scenario):
    """Secure active dispatch of one scenario, or None if the QP did not solve."""
    net = _W["net"]
    apply_scenario(net, scenario)
    r = solve_scdcopf(net, enforce_n1=True, island_set=_W["island"],
                      margin=_W["margin"], soft=True)
    return [float(net.gen.at[g, "p_mw"]) for g in _W["gidx"]] if r["success"] else None


def _security(job):
    scenario, pg = job
    apply_scenario(_W["net"], scenario)
    _set_dispatch(pg)
    shares = outage_shares(_W["net"], _W["island"])
    return shares["thermal"], shares["network"]


def main():
    from xgboost import XGBRegressor
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="case39")
    ap.add_argument("--n", type=int, default=1300, help="samples to SC-label")
    ap.add_argument("--eval", type=int, default=60, help="test samples for N-1 eval")
    ap.add_argument("--margin", type=float, default=0.9)
    ap.add_argument("--data", default=None)
    ap.add_argument("--workers", type=int, default=1, help="scenarios solved side by side")
    args = ap.parse_args()

    df = load_table(args.data or f"data/{args.grid}_raw.parquet").head(args.n).reset_index(drop=True)
    icols = [c for c in df.columns if c.startswith(("p_", "q_"))]
    pgc = sorted([c for c in df.columns if c.startswith("pg_")], key=lambda s: int(s.split("_")[1]))
    gidx = [int(c.split("_")[1]) for c in pgc]
    scenarios = df[icols].to_dict("records")

    with get_context("spawn").Pool(args.workers, _start, (args.grid, args.margin, gidx)) as pool:
        labels = pool.map(_secure_label, scenarios, chunksize=4)
        keep = np.array([i for i, y in enumerate(labels) if y is not None])
        X = df.iloc[keep][icols].to_numpy(np.float32)
        y_base = df.iloc[keep][pgc].to_numpy(np.float32)
        y_sc = np.array([labels[i] for i in keep], np.float32)
        print(f"[sc] labelled {len(keep)}/{len(df)} samples; the QP did not solve "
              f"{len(df) - len(keep)}, which are left out")

        tr, te = train_test_split(np.arange(len(X)), test_size=0.15, random_state=42)

        def fit(Y):
            m = MultiOutputRegressor(XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05,
                                                  subsample=0.9, tree_method="hist", n_jobs=1,
                                                  random_state=42), n_jobs=args.workers)
            return m.fit(X[tr], Y[tr])
        mb, ms = fit(y_base), fit(y_sc)

        sources = {"base AC-OPF": y_base[te], "SC-DCOPF solver": y_sc[te],
                   "surrogate(base)": mb.predict(X[te]), "surrogate(SC)": ms.predict(X[te])}
        m = min(args.eval, len(te))
        print(f"\nAC N-1 security ({m} test samples): no overload / voltages in band as well")
        thermal, network = {}, {}
        for name, Y in sources.items():
            jobs = [(scenarios[keep[te[i]]], Y[i]) for i in range(m)]
            thermal[name], network[name] = map(float, np.mean(pool.map(_security, jobs), axis=0))
            print(f"  {name:18s}: {100 * thermal[name]:.1f}% / {100 * network[name]:.1f}%", flush=True)
    save_json({"grid": args.grid, "labels": len(keep), "asked": len(df), "test_points": m,
               "margin": args.margin, "thermal_n1": thermal, "network_n1": network}, f"{args.grid}_learned_security")


if __name__ == "__main__":
    main()
