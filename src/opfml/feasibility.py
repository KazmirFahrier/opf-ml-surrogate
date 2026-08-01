"""Physics layer: turn a raw ML prediction into a real grid operating point.

An ML surrogate outputs numbers; a *power engineer* needs a physically
consistent, constraint-checked operating point. This module:

1. writes the predicted control variables into a pandapower net,
2. runs an AC power flow so the state satisfies Kirchhoff's laws exactly,
3. scores the point against operating limits (voltage, thermal, gen), and
4. optionally *restores feasibility* by warm-starting the OPF from the
   prediction -- the standard DeepOPF-style recovery step.

The cost of the reconstructed point is the number the optimality gap is
computed from, so a surrogate is never credited for a physically impossible
dispatch.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandapower as pp

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- #
# Cost
# --------------------------------------------------------------------------- #
def generation_cost(net) -> float:
    """Polynomial generation cost of the *current* res_* dispatch."""
    cost = 0.0
    if not hasattr(net, "poly_cost") or len(net.poly_cost) == 0:
        return float("nan")
    for _, row in net.poly_cost.iterrows():
        et, idx = row["et"], int(row["element"])
        res = getattr(net, f"res_{et}")
        if idx not in res.index:
            continue
        p = float(res.at[idx, "p_mw"])
        cost += row["cp0_eur"] + row["cp1_eur_per_mw"] * p + row["cp2_eur_per_mw2"] * p * p
    return float(cost)


# --------------------------------------------------------------------------- #
# Apply a prediction + reconstruct the physical state
# --------------------------------------------------------------------------- #
def apply_gen_setpoints(net, pred: dict, clip: bool = True) -> None:
    """Write predicted Pg / Vg setpoints into the net (optionally clipped)."""
    for g in net.gen.index:
        p = pred.get(f"pg_{g}")
        v = pred.get(f"vg_{g}")
        if p is not None:
            if clip:
                p = float(np.clip(p, net.gen.at[g, "min_p_mw"], net.gen.at[g, "max_p_mw"]))
            net.gen.at[g, "p_mw"] = p
        if v is not None:
            if clip:
                lo = net.bus.at[net.gen.at[g, "bus"], "min_vm_pu"]
                hi = net.bus.at[net.gen.at[g, "bus"], "max_vm_pu"]
                v = float(np.clip(v, lo, hi))
            net.gen.at[g, "vm_pu"] = v


def reconstruct(net) -> bool:
    """Run AC power flow. Returns True if it converged."""
    try:
        pp.runpp(net, calculate_voltage_angles=True, init="flat")
        return bool(net.converged)
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Constraint scoring
# --------------------------------------------------------------------------- #
def constraint_report(net) -> dict:
    """Quantify limit violations of the current power-flow solution."""
    vm = net.res_bus["vm_pu"].to_numpy()
    vmin = net.bus["min_vm_pu"].to_numpy()
    vmax = net.bus["max_vm_pu"].to_numpy()
    v_over = np.maximum(0.0, vm - vmax)
    v_under = np.maximum(0.0, vmin - vm)
    v_viol = v_over + v_under

    line_load = net.res_line["loading_percent"].to_numpy() if len(net.res_line) else np.array([])
    line_max = net.line["max_loading_percent"].to_numpy() if len(net.line) else np.array([])
    line_over = np.maximum(0.0, line_load - line_max)

    if len(net.res_trafo):
        tr_load = net.res_trafo["loading_percent"].to_numpy()
        tr_max = net.trafo["max_loading_percent"].to_numpy()
        tr_over = np.maximum(0.0, tr_load - tr_max)
    else:
        tr_over = np.array([])

    return {
        "v_violations": int((v_viol > 1e-4).sum()),
        "v_max_pu": float(v_viol.max()) if len(v_viol) else 0.0,
        "thermal_violations": int((line_over > 1e-3).sum() + (tr_over > 1e-3).sum()),
        "thermal_max_pct": float(
            max(line_over.max() if len(line_over) else 0.0,
                tr_over.max() if len(tr_over) else 0.0)
        ),
        "any_violation": bool(
            (v_viol > 1e-4).any()
            or (line_over > 1e-3).any()
            or (len(tr_over) and (tr_over > 1e-3).any())
        ),
    }


# --------------------------------------------------------------------------- #
# Feasibility restoration (warm-started OPF)
# --------------------------------------------------------------------------- #
def restore_feasibility(net) -> dict:
    """Run OPF warm-started from the current (predicted) state.

    Returns the restored cost and solve time. In practice this is the
    'safety net': the surrogate proposes, a short OPF disposes.
    """
    t0 = time.perf_counter()
    try:
        pp.runopp(net, init="pf")  # warm start from the reconstructed power flow
        dt = time.perf_counter() - t0
        return {"restored_cost": float(net.res_cost), "restore_time_s": dt,
                "restored": bool(net.OPF_converged)}
    except Exception:
        return {"restored_cost": float("nan"), "restore_time_s": float("nan"),
                "restored": False}
