#!/usr/bin/env python
"""Step 7 -- security-constrained DC-OPF (SC-DCOPF) demonstration.

Compares the AC N-1 (thermal) security of the base AC-OPF dispatch against the
LODF-constrained SC-DCOPF dispatch (opfml/scdcopf.py) on sampled operating
points, and reports the security improvement and cost premium.

    python scripts/07_scdcopf_demo.py --grid case39 --n 12 --margin 0.9
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np
import pandapower as pp

from opfml.grids import load_grid
from opfml.sampling import sample_loads, apply_scenario
from opfml.datagen import _solve_one
from opfml.scdcopf import solve_scdcopf
from opfml.contingency import islanding_lines
from opfml.feasibility import generation_cost


def ac_n1_thermal(net, island):
    """Fraction of non-islanding single-line outages with no thermal overload."""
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
            load = net.res_line["loading_percent"].to_numpy()
            load[net.line.index.get_loc(l)] = 0.0
            if (load <= 100.5).all():
                ok += 1
    return ok / tot if tot else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="case39")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--margin", type=float, default=0.9)
    ap.add_argument("--penalty", type=float, default=1e3)
    ap.add_argument("--seed", type=int, default=21)
    args = ap.parse_args()

    base = load_grid(args.grid)
    island = islanding_lines(base)
    rng = np.random.default_rng(args.seed)
    scen = sample_loads(base, {"n_samples": args.n, "load_scale_low": 0.93,
                               "load_scale_high": 1.07, "pf_scale_jitter": 0.03,
                               "correlated": True, "seed": args.seed}, rng)

    a_sec, c_sec, a_cost, c_cost = [], [], [], []
    for _, s in scen.iterrows():
        n = load_grid(args.grid); apply_scenario(n, s)
        if _solve_one(n):
            n.gen["p_mw"] = n.res_gen["p_mw"].to_numpy()
            n.gen["vm_pu"] = n.res_gen["vm_pu"].to_numpy()
            a_sec.append(ac_n1_thermal(n, island)); a_cost.append(generation_cost(n))
        n2 = load_grid(args.grid); apply_scenario(n2, s)
        r = solve_scdcopf(n2, enforce_n1=True, island_set=island,
                          margin=args.margin, soft=True, penalty=args.penalty)
        if r["success"]:
            c_sec.append(ac_n1_thermal(n2, island)); c_cost.append(generation_cost(n2))

    dcost = 100 * (np.nanmean(c_cost) / np.nanmean(a_cost) - 1)
    print(f"[scdcopf] {args.grid} ({args.n} samples, margin={args.margin})")
    print(f"  base AC-OPF   N-1 thermal security : {100*np.nanmean(a_sec):.0f}%")
    print(f"  SC-DCOPF      N-1 thermal security : {100*np.nanmean(c_sec):.0f}%")
    print(f"  cost premium of security           : {dcost:+.1f}%")


if __name__ == "__main__":
    main()
