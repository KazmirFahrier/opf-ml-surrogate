"""Full AC N-1 security (thermal AND voltage) with corrective voltage control.

The DC/LODF machinery secures thermal flows but ignores voltage, which is
nonlinear. Here we measure the *full* AC N-1 security of a dispatch -- counting
a contingency insecure if it violates a thermal OR a voltage limit -- and add a
corrective AC voltage scheme: for each voltage-violated contingency we hold the
active dispatch fixed and re-optimise generator voltage setpoints and reactive
power (a per-contingency AC-OPF over reactive resources only). If a feasible
voltage profile exists, the contingency is correctively secure.

This complements the corrective SC-DCOPF (active-power / thermal) with the
reactive-power / voltage half of the security problem.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandapower as pp

warnings.filterwarnings("ignore")


def _violations(net):
    """(thermal_violation, voltage_violation) booleans for the current PF."""
    vm = net.res_bus["vm_pu"].to_numpy()
    v = ((vm < net.bus["min_vm_pu"].to_numpy() - 1e-4) |
         (vm > net.bus["max_vm_pu"].to_numpy() + 1e-4)).any()
    ll = net.res_line["loading_percent"].to_numpy()
    th = (ll > 100.5).any()
    if len(net.res_trafo):
        th = th or (net.res_trafo["loading_percent"].to_numpy() > 100.5).any()
    return bool(th), bool(v)


def _corrective_voltage_ok(net):
    """Try to fix voltages post-contingency by re-optimising reactive/voltage
    with the active dispatch frozen. Returns True if a feasible profile exists.

    Snapshots and restores the full generator dispatch (p_mw, vm_pu, limits) so
    the caller's base operating point is untouched for subsequent contingencies.
    """
    snap = {g: (net.gen.at[g, "p_mw"], net.gen.at[g, "vm_pu"],
                net.gen.at[g, "min_p_mw"], net.gen.at[g, "max_p_mw"])
            for g in net.gen.index}
    try:
        for g in net.gen.index:                      # freeze active power
            p = float(net.gen.at[g, "p_mw"])
            net.gen.at[g, "min_p_mw"] = p - 1e-3
            net.gen.at[g, "max_p_mw"] = p + 1e-3
        pp.runopp(net, init="pf")
        ok = bool(net.OPF_converged)
        if ok:
            th, v = _violations(net)
            ok = not (th or v)
        return ok
    except Exception:
        return False
    finally:
        for g in net.gen.index:                       # restore full dispatch
            net.gen.at[g, "p_mw"], net.gen.at[g, "vm_pu"], \
                net.gen.at[g, "min_p_mw"], net.gen.at[g, "max_p_mw"] = snap[g]


def ac_n1_security(net, island_set, corrective_voltage=False):
    """Full AC N-1 security over non-islanding single-line outages.

    Returns dict with the secure fraction and the thermal / voltage breakdown.
    With ``corrective_voltage`` the voltage-only failures are retried with a
    reactive re-optimisation before being counted insecure.
    """
    try:
        pp.runpp(net, init="flat")
    except Exception:
        return {"secure": float("nan")}
    secure = thermal_fail = voltage_fail = considered = 0
    for l in net.line.index:
        if l in island_set:
            continue
        net.line.at[l, "in_service"] = False
        conv = False
        try:
            pp.runpp(net, init="flat"); conv = bool(net.converged)
        except Exception:
            conv = False
        considered += 1
        ok = False
        if conv:
            th, v = _violations(net)
            if not th and not v:
                ok = True
            elif corrective_voltage and v and not th:
                ok = _corrective_voltage_ok(net)     # try reactive re-dispatch
            if not ok:
                if th: thermal_fail += 1
                elif v: voltage_fail += 1
        net.line.at[l, "in_service"] = True
        secure += int(ok)
    return {
        "secure": secure / considered if considered else float("nan"),
        "thermal_fail": thermal_fail / considered if considered else float("nan"),
        "voltage_fail": voltage_fail / considered if considered else float("nan"),
        "n": considered,
    }
