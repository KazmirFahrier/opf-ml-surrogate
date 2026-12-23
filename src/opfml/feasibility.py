"""Physics layer: turn a raw ML prediction into a real grid operating point.

An ML surrogate outputs numbers; a *power engineer* needs a physically
consistent, constraint-checked operating point. This module:

1. writes the predicted control variables into a pandapower net,
2. runs an AC power flow so the state satisfies Kirchhoff's laws exactly,
3. scores the point against operating limits: bus voltages, line and
   transformer loading, generator reactive power, and the slack generator's
   active and reactive power, and
4. optionally *restores feasibility* by solving the OPF again, started from
   the prediction. This is a full solve of the original problem, so it returns
   the true optimum, and its answer does not depend on the prediction.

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
    """Write predicted Pg / Vg setpoints into the net (optionally clipped).

    Raises ValueError if ``pred`` holds no setpoint. The net would keep the setpoints
    of the grid file, and every metric after that would describe them.
    """
    if not any(k.startswith(("pg_", "vg_")) for k in pred):
        raise ValueError("The prediction has no pg_* or vg_* column, so there is no dispatch "
                         "to apply. Use target: gen_setpoints in the config.")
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


def clip_voltage_setpoints(net) -> None:
    """Move generator voltage setpoints into the limits of their bus.

    Some shipped setpoints lie outside: one on case39 is 1.0636 with a limit of 1.06.
    """
    limits = net.bus.loc[net.gen["bus"], ["min_vm_pu", "max_vm_pu"]].to_numpy()
    net.gen["vm_pu"] = np.clip(net.gen["vm_pu"].to_numpy(), limits[:, 0], limits[:, 1])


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
# An optimal dispatch sits exactly on its active limits, so a check with no
# slack flags the optimum itself. These tolerances are small in engineering
# terms and large next to solver rounding.
TOLERANCES = {"v_pu": 1e-3, "loading_pct": 0.5, "p_mw": 1.0, "q_mvar": 1.0}
# Tolerances used for the results published in July 2026 (voltage and loading
# only). Kept so that the old numbers can be compared with the new ones.
STRICT_TOLERANCES = {"v_pu": 1e-4, "loading_pct": 1e-3}


def _excess(value, low, high) -> np.ndarray:
    """How far each value lies outside [low, high]. A missing limit is no limit."""
    value = np.asarray(value, dtype=float)
    low = np.nan_to_num(np.asarray(low, dtype=float), nan=-np.inf)
    high = np.nan_to_num(np.asarray(high, dtype=float), nan=np.inf)
    return np.nan_to_num(np.maximum(0.0, np.maximum(value - high, low - value)))


def _limits(table, quantity):
    """(min, max) columns of a pandapower table, NaN where a column is missing."""
    missing = np.full(len(table), np.nan)
    return tuple(table[c].to_numpy(dtype=float) if c in table else missing
                 for c in (f"min_{quantity}", f"max_{quantity}"))


def _largest(a) -> float:
    return float(a.max()) if len(a) else 0.0


def constraint_report(net, tol: dict | None = None) -> dict:
    """Quantify limit violations of the current power-flow solution.

    ``network_violation`` covers bus voltages and line and transformer loading.
    ``generator_violation`` covers what the power flow decides for the machines:
    the reactive power of every generator, and the active power of the slack.
    ``any_violation`` is either of the two. ``strict_violation`` repeats the
    check behind the July 2026 results: network limits only, almost no slack.
    """
    tol = {**TOLERANCES, **(tol or {})}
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

    v_viol = np.nan_to_num(v_viol)
    over = np.nan_to_num(np.concatenate([line_over, tr_over]))

    gen_on = net.gen["in_service"].to_numpy(dtype=bool)
    gen_q = _excess(net.res_gen["q_mvar"], *_limits(net.gen, "q_mvar"))[gen_on]
    slack_q = _excess(net.res_ext_grid["q_mvar"], *_limits(net.ext_grid, "q_mvar"))
    slack_p = _excess(net.res_ext_grid["p_mw"], *_limits(net.ext_grid, "p_mw"))

    network = bool((v_viol > tol["v_pu"]).any() or (over > tol["loading_pct"]).any())
    q_bad = bool((gen_q > tol["q_mvar"]).any() or (slack_q > tol["q_mvar"]).any())
    p_bad = bool((slack_p > tol["p_mw"]).any())
    strict = bool((v_viol > STRICT_TOLERANCES["v_pu"]).any()
                  or (over > STRICT_TOLERANCES["loading_pct"]).any())
    return {
        "v_violations": int((v_viol > tol["v_pu"]).sum()),
        "v_max_pu": _largest(v_viol),
        "thermal_violations": int((over > tol["loading_pct"]).sum()),
        "thermal_max_pct": _largest(over),
        "q_max_mvar": max(_largest(gen_q), _largest(slack_q)),
        "slack_p_max_mw": _largest(slack_p),
        "reactive_violation": q_bad,
        "slack_p_violation": p_bad,
        "network_violation": network,
        "generator_violation": q_bad or p_bad,
        "any_violation": network or q_bad or p_bad,
        "strict_violation": strict,
    }


# --------------------------------------------------------------------------- #
# Feasibility restoration (a second OPF solve)
# --------------------------------------------------------------------------- #
def restore_feasibility(net) -> dict:
    """Solve the OPF again, started from the current (predicted) state.

    Returns the restored cost and solve time. This is the safety net: the
    surrogate proposes, and where its point breaks a limit the solver decides.
    It is the original problem, so a restored case costs about as much time as
    not using the surrogate at all, and its cost gap is zero by construction.
    """
    t0 = time.perf_counter()
    try:
        pp.runopp(net, init="pf")  # warm start from the reconstructed power flow
        dt = time.perf_counter() - t0
        return {"restored_cost": float(net.res_cost), "restore_time_s": dt,
                "restored": bool(net.OPF_converged)}
    except Exception:
        return {"restored_cost": float("nan"), "restore_time_s": time.perf_counter() - t0,
                "restored": False}
