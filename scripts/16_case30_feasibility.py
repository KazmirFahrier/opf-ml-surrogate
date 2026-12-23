#!/usr/bin/env python
"""Step 16 -- can case30 be made N-1 secure?

Earlier versions of this project called case30 "provably unsecurable". That result
came from the DC model with a 10% margin on every rating. This script asks the
question exactly, with linear programs instead of an iterative QP, and then with
the AC model:

1. DC, preventive: the lowest worst-case loading any single dispatch can reach
   over the intact grid and every outage of a line or transformer that does not
   split the grid. case30 has no transformers, so there these are line outages.
2. AC, corrective: for each line outage, does any dispatch and voltage plan keep
   every limit? (One AC-OPF per outage, no ramp limits.)

    python scripts/16_case30_feasibility.py --grid case30

An AC-OPF that does not solve is strong evidence that no solution exists, not a
proof: the interior-point solver can fail on a problem that has one.
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np
import pandapower as pp
from pandapower.pypower.idx_brch import RATE_A
from pandapower.pypower.idx_bus import PD
from pandapower.pypower.idx_gen import GEN_BUS
from pandapower.pypower.makeLODF import makeLODF
from pandapower.pypower.makePTDF import makePTDF
from scipy.optimize import linprog

from opfml.contingency import islanding_lines
from opfml.datagen import _solve_one
from opfml.grids import load_grid
from opfml.scdcopf import generator_limits, redispatchable_outages
from opfml.utils import save_json


def lowest_worst_loading(net, island_set) -> float:
    """min over dispatch of max loading (share of rating) over base case and outages."""
    pp.rundcpp(net)
    ppc = net["_ppc"]
    bus, branch, gen = ppc["bus"], ppc["branch"], ppc["gen"]
    H = makePTDF(ppc["baseMVA"], bus, branch)
    LODF = makeLODF(branch, H)
    rate = branch[:, RATE_A].real.copy()
    rate[rate <= 0] = 1e6
    demand = bus[:, PD].real
    place = np.zeros((len(bus), len(gen)))
    place[gen[:, GEN_BUS].real.astype(int), np.arange(len(gen))] = 1.0
    A, f0 = H @ place, -H @ demand

    rows, rhs = [], []

    def limit(coef, const, keep):              # |coef @ P + const| <= t * rate
        rows.extend([np.c_[coef, -rate][keep], np.c_[-coef, -rate][keep]])
        rhs.extend([-const[keep], const[keep]])

    everything = np.ones(len(rate), dtype=bool)
    limit(A, f0, everything)
    for k in redispatchable_outages(branch, H, LODF, island_set):
        keep = everything.copy()
        keep[k] = False
        limit(A + np.outer(LODF[:, k], A[k]), f0 + LODF[:, k] * f0[k], keep)

    n = len(gen)
    s = linprog(np.r_[np.zeros(n), 1.0], A_ub=np.vstack(rows), b_ub=np.concatenate(rhs),
                A_eq=[np.r_[np.ones(n), 0.0]], b_eq=[demand.sum()],
                bounds=[*zip(*generator_limits(net, gen)), (None, None)],
                method="highs")
    return float(s.x[-1]) if s.success else float("inf")


def outages_without_ac_solution(net, island) -> list:
    failed = []
    for ln in net.line.index:
        if ln in island:
            continue
        net.line.at[ln, "in_service"] = False
        if _solve_one(net) is None:
            failed.append([int(net.line.at[ln, "from_bus"]), int(net.line.at[ln, "to_bus"])])
        net.line.at[ln, "in_service"] = True
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="case30")
    ap.add_argument("--demand", type=float, nargs="+", default=[0.8, 0.9, 1.0, 1.1])
    ap.add_argument("--out", default="artifacts/results")
    args = ap.parse_args()

    island = islanding_lines(load_grid(args.grid))
    rows = []
    for level in args.demand:
        net = load_grid(args.grid)
        net.load[["p_mw", "q_mvar"]] *= level
        worst = lowest_worst_loading(net, island)
        failed = outages_without_ac_solution(net, island)
        n = len(net.line) - len(island)
        rows.append({"demand": level, "dc_lowest_worst_loading": round(worst, 4),
                     "dc_secure_at_full_rating": worst <= 1, "dc_secure_at_margin_0.9": worst <= 0.9,
                     "outages": n, "ac_no_solution": failed})
        print(f"[{args.grid}] demand x{level}: best preventive dispatch loads its worst line to "
              f"{100 * worst:.1f}% (DC); {n - len(failed)} of {n} outages have an AC solution, "
              f"none found for {failed}")
    save_json({"grid": args.grid, "rows": rows}, f"{args.grid}_feasibility", args.out)


if __name__ == "__main__":
    main()
