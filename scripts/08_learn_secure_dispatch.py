#!/usr/bin/env python
"""Step 8 -- learning the secure dispatch (the SC-OPF surrogate capstone).

Generates SC-DCOPF labels for a grid's load samples, trains one surrogate to
imitate the base AC-OPF active dispatch and one to imitate the SC-DCOPF (secure)
dispatch, then compares the AC N-1 thermal security of four dispatch sources on
a held-out test set. Demonstrates that the secure dispatch is learnable: the
SC-trained surrogate inherits nearly all of the SC-DCOPF solver's N-1 security
at inference speed.

    python scripts/08_learn_secure_dispatch.py --grid case39 --n 1200 --eval 60

Requires a dataset from 01_generate_data.py (data/<grid>_raw.csv|parquet) whose
rows carry the optimal Pg (pg_* columns).
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np
import pandapower as pp
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor

from opfml.datagen import load_table
from opfml.grids import load_grid
from opfml.sampling import apply_scenario
from opfml.contingency import islanding_lines
from opfml.scdcopf import solve_scdcopf


def ac_n1_thermal(net, island):
    try:
        pp.runpp(net, init="flat")
    except Exception:
        return np.nan
    ok, tot = 0, 0
    for l in net.line.index:
        if l in island:
            continue
        net.line.at[l, "in_service"] = False
        try:
            pp.runpp(net, init="results"); conv = net.converged
        except Exception:
            conv = False
        net.line.at[l, "in_service"] = True
        tot += 1
        if conv:
            ll = net.res_line["loading_percent"].to_numpy(); ll[net.line.index.get_loc(l)] = 0
            if (ll <= 100.5).all():
                ok += 1
    return ok / tot if tot else np.nan


def main():
    from xgboost import XGBRegressor
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="case39")
    ap.add_argument("--n", type=int, default=1200, help="samples to SC-label")
    ap.add_argument("--eval", type=int, default=60, help="test samples for N-1 eval")
    ap.add_argument("--margin", type=float, default=0.9)
    ap.add_argument("--data", default=None)
    args = ap.parse_args()

    df = load_table(args.data or f"data/{args.grid}_raw.parquet").head(args.n).reset_index(drop=True)
    icols = [c for c in df.columns if c.startswith(("p_", "q_"))]
    pgc = sorted([c for c in df.columns if c.startswith("pg_")], key=lambda s: int(s.split("_")[1]))
    gidx = [int(c.split("_")[1]) for c in pgc]
    island = islanding_lines(load_grid(args.grid))

    # SC-DCOPF labels
    net = load_grid(args.grid)
    keep, y_sc = [], []
    for i in range(len(df)):
        apply_scenario(net, df.iloc[i][icols])
        r = solve_scdcopf(net, enforce_n1=True, island_set=island, margin=args.margin, soft=True)
        if r["success"]:
            keep.append(i)
            y_sc.append([float(net.gen.at[g, "p_mw"]) for g in gidx])
    keep = np.array(keep)
    X = df.iloc[keep][icols].to_numpy(np.float32)
    y_base = df.iloc[keep][pgc].to_numpy(np.float32)
    y_sc = np.array(y_sc, np.float32)
    print(f"[sc] labelled {len(keep)}/{len(df)} samples")

    tr, te = train_test_split(np.arange(len(X)), test_size=0.15, random_state=42)

    def fit(Y):
        m = MultiOutputRegressor(XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05,
                                              subsample=0.9, tree_method="hist", n_jobs=1,
                                              random_state=42), n_jobs=-1)
        return m.fit(X[tr], Y[tr])
    mb, ms = fit(y_base), fit(y_sc)

    sources = {"base AC-OPF": y_base[te], "SC-DCOPF solver": y_sc[te],
               "surrogate(base)": mb.predict(X[te]), "surrogate(SC)": ms.predict(X[te])}
    m = min(args.eval, len(te))
    print(f"\nAC N-1 thermal security ({m} test samples, nominal voltages):")
    for name, Y in sources.items():
        secs = []
        for i in range(m):
            apply_scenario(net, df.iloc[keep[te[i]]][icols])
            for j, g in enumerate(gidx):
                net.gen.at[g, "p_mw"] = float(Y[i, j])
            secs.append(ac_n1_thermal(net, island))
        print(f"  {name:18s}: {100*np.nanmean(secs):.0f}%")


if __name__ == "__main__":
    main()
