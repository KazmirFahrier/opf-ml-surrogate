#!/usr/bin/env python
"""Step 7 -- security-constrained DC-OPF (SC-DCOPF) demonstration.

Compares the AC N-1 (thermal) security of the base AC-OPF dispatch against the
LODF-constrained SC-DCOPF dispatch (opfml/scdcopf.py) on sampled operating
points, and reports the security improvement and cost premium. Demand is drawn
within 7% of nominal, a narrower range than the datasets' 20%. Only overloads are
counted here; scripts/14_security_ladder.py adds the voltage limits.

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
from opfml.contingency import islanding_lines, n1_thermal_rate
from opfml.feasibility import generation_cost


def security(net, island):
    """AC N-1 security of the dispatch in ``net``: overloads of lines or transformers."""
    pp.runpp(net, calculate_voltage_angles=True, init="flat")
    return n1_thermal_rate(net, island), generation_cost(net)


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

    base_rows, sc_rows, no_opf, no_qp = [], [], 0, 0
    for _, s in scen.iterrows():
        n = load_grid(args.grid); apply_scenario(n, s)
        if not _solve_one(n):
            no_opf += 1
            continue
        n.gen["p_mw"] = n.res_gen["p_mw"].to_numpy()
        n.gen["vm_pu"] = n.res_gen["vm_pu"].to_numpy()

        n2 = load_grid(args.grid); apply_scenario(n2, s)
        r = solve_scdcopf(n2, enforce_n1=True, island_set=island,
                          margin=args.margin, soft=True, penalty=args.penalty)
        if not r["success"]:
            no_qp += 1
            continue
        base_rows.append(security(n, island))     # both rows on the same operating point
        sc_rows.append(security(n2, island))

    if not base_rows:
        raise SystemExit("No operating point was solved by both methods.")
    (a_sec, a_cost), (c_sec, c_cost) = np.mean(base_rows, axis=0), np.mean(sc_rows, axis=0)
    print(f"[scdcopf] {args.grid}: {len(base_rows)} of {args.n} operating points "
          f"(no AC-OPF {no_opf}, no QP solution {no_qp}), margin={args.margin}, "
          f"{r['n_contingencies']} branch outages in the QP")
    print(f"  base AC-OPF   N-1 thermal security : {100 * a_sec:.1f}%")
    print(f"  SC-DCOPF      N-1 thermal security : {100 * c_sec:.1f}%")
    print(f"  cost premium of security           : {100 * (c_cost / a_cost - 1):+.1f}%")


if __name__ == "__main__":
    main()
