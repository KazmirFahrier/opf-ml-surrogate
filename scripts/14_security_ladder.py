#!/usr/bin/env python
"""Step 14 -- every security method on the same operating points.

For each sampled demand, the script screens every non-islanding line outage with a
full AC power flow under five plans:

optimum        plain AC-OPF dispatch and voltages
secure_dc      preventive SC-DCOPF dispatch, voltage setpoints as shipped
secure_dc_v    the same dispatch, voltage setpoints clipped into the bus limits
corrective     corrective SC-DCOPF, clipped voltages; the planned redispatch is
               applied after each outage
secure_dc_vq   secure_dc_v, and after an outage with a voltage problem the
               generator voltages are optimised again with active power held

Two more rows split the extra cost of the preventive plan and are not screened:
``dc_only`` is the DC program without outages and with full ratings, ``dc_margin`` the
same with the margin on the ratings.

``thermal`` counts outages without an overload, ``network`` those that also keep
every voltage in its band, ``all_limits`` those that also keep the generators'
reactive power and the slack generator within limits. The ``base_*`` values describe
the grid before any outage: the DC programs do not see reactive power, so their plans
can break a reactive limit there already. Operating points that any method cannot
solve are left out of all rows and counted.

    python scripts/14_security_ladder.py --grid case39 --n 12 --workers 4
"""
import argparse
from multiprocessing import get_context

import _bootstrap  # noqa: F401
import numpy as np

from opfml.acsecurity import ac_n1_security
from opfml.contingency import islanding_lines, outage_shares
from opfml.corrective import corrective_n1, solve_corrective_scdcopf
from opfml.datagen import _solve_one
from opfml.feasibility import (TOLERANCES, clip_voltage_setpoints, constraint_report, generation_cost,
                               reconstruct)
from opfml.grids import load_grid
from opfml.sampling import apply_scenario, sample_loads
from opfml.scdcopf import solve_scdcopf
from opfml.utils import save_json


def _base_case(net):
    reconstruct(net)
    rep = constraint_report(net)
    return {"cost": generation_cost(net), "base_voltage_violations": rep["v_violations"],
            "base_reactive_mvar": rep["q_max_mvar"], "base_slack_mw": rep["slack_p_max_mw"],
            "slack_output_mw": float(net.res_ext_grid["p_mw"].sum())}


def _screen(net, island):
    base = _base_case(net)
    return {**base, **outage_shares(net, island)}


def one_point(job):
    grid, scenario, margin = job
    island = islanding_lines(load_grid(grid))

    def fresh():
        net = load_grid(grid)
        apply_scenario(net, scenario)
        return net

    out = {}
    net = fresh()
    demand = float(net.load["p_mw"].sum() / load_grid(grid).load["p_mw"].sum())
    if _solve_one(net) is None:
        return "no AC-OPF solution"
    net.gen["p_mw"] = net.res_gen["p_mw"].to_numpy()
    net.gen["vm_pu"] = net.res_gen["vm_pu"].to_numpy()
    out["optimum"] = _screen(net, island)

    net = fresh()
    if not solve_scdcopf(net, island_set=island, margin=margin)["success"]:
        return "preventive QP not solved"
    out["secure_dc"] = _screen(net, island)
    clip_voltage_setpoints(net)
    out["secure_dc_v"] = _screen(net, island)
    again = ac_n1_security(net, island, corrective_voltage=True)
    out["secure_dc_vq"] = {**out["secure_dc_v"], "network": again["secure"],
                           "all_limits": None}       # not screened for generator limits

    net = fresh()
    plan = solve_corrective_scdcopf(net, island_set=island, margin=margin)
    if not plan["success"]:
        return "corrective QP not solved"
    clip_voltage_setpoints(net)
    base = _base_case(net)
    out["corrective"] = {**base, **corrective_n1(net, plan, island)}

    for name, m in (("dc_only", 1.0), ("dc_margin", margin)):
        net = fresh()
        if not solve_scdcopf(net, enforce_n1=False, margin=m)["success"]:
            return f"{name} QP not solved"
        clip_voltage_setpoints(net)
        out[name] = _base_case(net)
    return {"demand": demand, **out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="case39")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--margin", type=float, default=0.9)
    ap.add_argument("--spread", type=float, default=0.07, help="demand range around nominal")
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="artifacts/results")
    args = ap.parse_args()

    scen = sample_loads(load_grid(args.grid),
                        {"n_samples": args.n, "load_scale_low": 1 - args.spread,
                         "load_scale_high": 1 + args.spread, "pf_scale_jitter": 0.03,
                         "correlated": True}, np.random.default_rng(args.seed))
    jobs = [(args.grid, s, args.margin) for s in scen.to_dict("records")]
    with get_context("spawn").Pool(args.workers) as pool:
        points = pool.map(one_point, jobs, chunksize=1)
    kept = [p for p in points if isinstance(p, dict)]
    skipped = [p for p in points if not isinstance(p, dict)]
    if not kept:
        raise SystemExit(f"No operating point was solved by every method: {skipped}")

    rows = {}
    for name in ("optimum", "secure_dc", "secure_dc_v", "corrective", "secure_dc_vq", "dc_only", "dc_margin"):
        rows[name] = {k: None if kept[0][name][k] is None else float(np.mean([p[name][k] for p in kept]))
                      for k in kept[0][name]}
        rows[name]["extra_cost_pct"] = 100 * (rows[name]["cost"] / rows["optimum"]["cost"] - 1)
        rows[name]["points_over_reactive_limit"] = sum(
            p[name]["base_reactive_mvar"] > TOLERANCES["q_mvar"] for p in kept)
    out = {"grid": args.grid, "margin": args.margin, "spread": args.spread, "seed": args.seed,
           "operating_points": len(kept), "skipped": skipped, "rows": rows, "points": kept}
    print(f"[ladder] {args.grid}: {len(kept)} of {args.n} operating points, skipped {skipped}")
    for name, r in rows.items():
        if "thermal" not in r:
            print(f"  {name:13s} no outages planned or screened, cost {r['extra_cost_pct']:+5.1f}%")
            continue
        limits = "  n/a" if r["all_limits"] is None else f"{100 * r['all_limits']:5.1f}%"
        print(f"  {name:13s} thermal {100 * r['thermal']:5.1f}%  with voltage {100 * r['network']:5.1f}%  "
              f"all limits {limits}  cost {r['extra_cost_pct']:+5.1f}%  "
              f"before any outage: {r['base_voltage_violations']:.1f} buses out of band, "
              f"{r['base_slack_mw']:.0f} MW over the slack's limit, "
              f"{r['points_over_reactive_limit']} points over a reactive limit")
    save_json(out, f"{args.grid}_security_ladder", args.out)


if __name__ == "__main__":
    main()
