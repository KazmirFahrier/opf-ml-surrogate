"""A tractable preventive security-constrained OPF (SC-OPF) by iterative,
targeted branch derating.

Full SC-OPF adds post-contingency flow constraints for every credible outage,
which is heavy and not directly exposed by pandapower. We instead approximate a
*preventive* SC-OPF with a cutting-plane-style loop that constrains only the
branches that actually overload:

  1. solve the base AC-OPF;
  2. screen single-line (N-1) outages and record, for each monitored branch,
     its worst-case post-contingency loading;
  3. for every branch whose worst-case loading exceeds 100%, tighten *its* base
     loading limit so that the offending contingency would sit at ~100%;
  4. re-solve and repeat until every screened outage solves and overloads no
     line, the problem is infeasible, or a maximum number of iterations is
     reached.

The returned dispatch (generator setpoints) is a best effort, not a proof of N-1
security: each round screens a random draw of the lines unless all are asked
for, and voltages and transformer loading are not checked. Uniform derating
fails here---tight systems (case30) become infeasible and slack systems (case118)
are unaffected---which is precisely why the derating must be *targeted*.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandapower as pp
from pandapower.topology import unsupplied_buses

warnings.filterwarnings("ignore")


def _worst_post_contingency_loading(net, max_contingencies=None, rng=None):
    """Worst-case post-contingency loading% per line over *non-islanding* outages.

    Returns (worst, n_screened, n_failed). An outage whose power flow does not
    solve gives no loading, so it is counted in ``n_failed``.
    """
    n_line = len(net.line)
    worst = np.zeros(n_line)
    n_screened = n_failed = 0
    lines = list(net.line.index)
    if max_contingencies is not None and len(lines) > max_contingencies:
        rng = rng or np.random.default_rng(0)
        lines = list(rng.choice(lines, size=max_contingencies, replace=False))
    for out in lines:
        net.line.at[out, "in_service"] = False
        try:
            if len(unsupplied_buses(net)) > 0:            # islanding: skip, unfixable by redispatch
                net.line.at[out, "in_service"] = True
                continue
            n_screened += 1
            pp.runpp(net, init="flat")
            load = net.res_line["loading_percent"].to_numpy()
            load[net.line.index.get_loc(out)] = 0.0        # the outaged line carries nothing
            worst = np.maximum(worst, np.nan_to_num(load))
        except Exception:
            n_failed += 1
        net.line.at[out, "in_service"] = True
    return worst, n_screened, n_failed


def solve_scopf(net, max_iter=4, max_contingencies=20, rng=None):
    """Iterative preventive SC-OPF. Mutates ``net`` limits; returns a dict.

    Returns {converged, screened_secure, n_screened, cost, n_iter} and leaves the
    SC dispatch in the net's res_* tables (or None on failure).
    ``screened_secure`` covers only the ``n_screened`` non-islanding line outages
    of the last round: each of them solves and overloads no line. For all lines,
    set ``max_contingencies=None``.
    """
    rng = rng or np.random.default_rng(0)
    base_limits = net.line["max_loading_percent"].to_numpy().copy()
    result = {"converged": False, "screened_secure": False, "n_screened": 0,
              "cost": float("nan"), "n_iter": 0}

    try:
        for it in range(max_iter):
            try:
                pp.runopp(net, init="pf")
            except Exception:
                try:
                    pp.runopp(net, init="flat")
                except Exception:
                    return result
            if not net.OPF_converged:
                return result
            result.update(converged=True, cost=float(net.res_cost), n_iter=it + 1)

            # runopp leaves the optimal dispatch in res_gen, not gen; write it
            # back so the contingency power flows screen the *optimal* point.
            if len(net.gen):
                net.gen["p_mw"] = net.res_gen["p_mw"].to_numpy()
                net.gen["vm_pu"] = net.res_gen["vm_pu"].to_numpy()

            try:
                pp.runpp(net, init="flat")
            except Exception:
                return result
            worst, n_screened, n_failed = _worst_post_contingency_loading(
                net, max_contingencies, rng)
            result["n_screened"] = n_screened

            over = worst > 100.5
            if not over.any():                 # nothing left to tighten
                result["screened_secure"] = n_screened > 0 and n_failed == 0
                return result
            # tighten only the offending branches so the worst contingency ~100%
            cur = net.line["max_loading_percent"].to_numpy()
            new = cur.copy()
            for i in np.where(over)[0]:
                new[i] = max(20.0, cur[i] * (100.0 / worst[i]) * 0.98)
            net.line["max_loading_percent"] = new
        return result
    finally:
        # ALWAYS restore true thermal limits so downstream evaluation scores the
        # dispatch against real (not derated) limits, on every return path.
        net.line["max_loading_percent"] = base_limits
