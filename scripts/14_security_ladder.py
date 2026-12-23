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

``thermal`` counts outages without an overload, ``network`` those that also keep
every voltage in its band. Operating points that any method cannot solve are left
out of all rows and counted.

    python scripts/14_security_ladder.py --grid case39 --n 12 --workers 4
"""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from opfml.acsecurity import ac_n1_security
from opfml.contingency import islanding_lines, n1_security_rate, n1_thermal_rate
from opfml.corrective import corrective_n1, solve_corrective_scdcopf
from opfml.datagen import _solve_one
from opfml.feasibility import constraint_report, generation_cost, reconstruct
from opfml.grids import load_grid
from opfml.sampling import apply_scenario, sample_loads
from opfml.scdcopf import solve_scdcopf


def _base_case(net):
    reconstruct(net)
    rep = constraint_report(net)
    return {"cost": generation_cost(net), "base_voltage_violations": rep["v_violations"],
            "base_violation": rep["any_violation"]}


def _screen(net, island):
    base = _base_case(net)
    return {**base, "thermal": n1_thermal_rate(net, island),
            "network": n1_security_rate(net, island_set=island)[0]}


def _clip_voltages(net):
    limits = net.bus.loc[net.gen["bus"], ["min_vm_pu", "max_vm_pu"]].to_numpy()
    net.gen["vm_pu"] = np.clip(net.gen["vm_pu"].to_numpy(), limits[:, 0], limits[:, 1])


def one_point(job):
    grid, scenario, margin = job
    island = islanding_lines(load_grid(grid))

    def fresh():
        net = load_grid(grid)
        apply_scenario(net, scenario)
        return net

    out = {}
    net = fresh()
    if _solve_one(net) is None:
        return "no AC-OPF solution"
    net.gen["p_mw"] = net.res_gen["p_mw"].to_numpy()
    net.gen["vm_pu"] = net.res_gen["vm_pu"].to_numpy()
    out["optimum"] = _screen(net, island)

    net = fresh()
    if not solve_scdcopf(net, island_set=island, margin=margin)["success"]:
        return "preventive QP not solved"
    out["secure_dc"] = _screen(net, island)
    _clip_voltages(net)
    out["secure_dc_v"] = _screen(net, island)
    again = ac_n1_security(net, island, corrective_voltage=True)
    out["secure_dc_vq"] = {**out["secure_dc_v"], "network": again["secure"],
                           "thermal": 1 - again["thermal_fail"]}

    net = fresh()
    plan = solve_corrective_scdcopf(net, island_set=island, margin=margin)
    if not plan["success"]:
        return "corrective QP not solved"
    _clip_voltages(net)
    base = _base_case(net)
    c = corrective_n1(net, plan, island)
    out["corrective"] = {**base, "thermal": c["thermal"], "network": c["network"]}
    return out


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
    for name in ("optimum", "secure_dc", "secure_dc_v", "corrective", "secure_dc_vq"):
        rows[name] = {k: float(np.mean([p[name][k] for p in kept])) for k in kept[0][name]}
        rows[name]["extra_cost_pct"] = 100 * (rows[name]["cost"] / rows["optimum"]["cost"] - 1)
    out = {"grid": args.grid, "margin": args.margin, "spread": args.spread, "seed": args.seed,
           "operating_points": len(kept), "skipped": skipped, "rows": rows, "points": kept}
    path = Path(args.out) / f"{args.grid}_security_ladder.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")

    print(f"[ladder] {args.grid}: {len(kept)} of {args.n} operating points, skipped {skipped}")
    for name, r in rows.items():
        print(f"  {name:13s} thermal {100 * r['thermal']:5.1f}%  with voltage {100 * r['network']:5.1f}%  "
              f"cost {r['extra_cost_pct']:+5.1f}%  buses out of band before any outage "
              f"{r['base_voltage_violations']:.1f}")
    print(f"[save] {path}")


if __name__ == "__main__":
    main()
