"""N-1 contingency screening for a given operating point.

A dispatch that is optimal for the intact grid may still be insecure: the loss
of a single line can overload others or push voltages out of bounds. The N-1
criterion requires the system to remain within limits after any single credible
outage.

**Two kinds of insecurity must be separated.** Some single-line outages
*island* part of the network (disconnect load from every source); these are a
structural property of the topology that generation redispatch cannot fix, and
they make the post-outage power flow unsolvable. Others keep the grid connected
but drive a limit violation; these are *operational* and are what a
security-constrained dispatch can address. We therefore detect islanding first
(via ``unsupplied_buses``) and report the security rate over the
**non-islanding** contingencies, plus the islanding fraction separately.

An earlier version of this module conflated the two: it ran a power flow on
every outage, warm-started from the previous result, and counted any
non-convergence as insecure. Islanding outages then both counted as insecure and
corrupted the warm-start for subsequent outages, cascading into massive spurious
divergence and badly understated security. Islanding outages are now detected
up front, and every outage is solved from a flat start, so no result depends on
the outage before it.

Only line outages are screened. Losing a transformer or a generator is not
simulated here, although transformer *loading* is checked after every outage.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandapower as pp
from pandapower.topology import unsupplied_buses

from .feasibility import constraint_report

warnings.filterwarnings("ignore")


def islanding_lines(net) -> set:
    """Lines whose single outage disconnects buses (a fixed topology property).

    Computed once per grid so per-sample screening need not rebuild the network
    graph for every contingency.
    """
    out = set()
    for ln in net.line.index:
        net.line.at[ln, "in_service"] = False
        try:
            if len(unsupplied_buses(net)) > 0:
                out.add(ln)
        except Exception:
            out.add(ln)
        net.line.at[ln, "in_service"] = True
    return out


def draw_outages(net, max_contingencies: int | None = None,
                 rng: np.random.Generator | None = None) -> list:
    """The line outages to screen: all lines, or a random draw of them.

    To compare two dispatches, draw once and pass the same list to both.
    """
    lines = [int(ln) for ln in net.line.index[net.line["in_service"]]]
    if max_contingencies is None or len(lines) <= max_contingencies:
        return lines
    rng = rng or np.random.default_rng(0)
    return [int(ln) for ln in rng.choice(lines, size=max_contingencies, replace=False)]


def solve_outage(net, ln) -> bool:
    """AC power flow without line ``ln``, from a flat start. True if it solves."""
    net.line.at[ln, "in_service"] = False
    try:
        pp.runpp(net, calculate_voltage_angles=True, init="flat")
        return bool(net.converged)
    except Exception:
        return False
    finally:
        net.line.at[ln, "in_service"] = True


def outage_shares(net, island_set: set, before=None) -> dict:
    """What the grid survives, over every non-islanding line outage.

    ``thermal``: no line or transformer overloaded. ``network``: no voltage limit
    broken either. ``all_limits``: generator reactive limits and the slack
    generator's active power hold as well. ``before(ln)`` may change the dispatch
    before outage ``ln`` is solved, for a redispatch after the fault.
    """
    kept = {"thermal": 0, "network": 0, "all_limits": 0}
    lines = [ln for ln in draw_outages(net) if ln not in island_set]
    for ln in lines:
        if before is not None:
            before(ln)
        if solve_outage(net, ln):
            rep = constraint_report(net)
            kept["thermal"] += rep["thermal_violations"] == 0
            kept["network"] += not rep["network_violation"]
            kept["all_limits"] += not rep["any_violation"]
    n = len(lines)
    return {**{k: v / n if n else float("nan") for k, v in kept.items()}, "n": n}


def n1_thermal_rate(net, island_set: set, limit_pct: float = 100.5,
                    lines: list | None = None) -> float:
    """Share of non-islanding line outages that overload no line or transformer.

    The measure used for the DC security study (scripts 07, 08 and 14), where
    voltages are outside the model. Loading is compared with the nominal rating.
    """
    lines = draw_outages(net) if lines is None else lines
    secure = considered = 0
    for ln in lines:
        if ln in island_set:
            continue
        considered += 1
        if solve_outage(net, ln):
            loading = np.concatenate([net.res_line["loading_percent"].to_numpy(),
                                      net.res_trafo["loading_percent"].to_numpy()])
            secure += bool((np.nan_to_num(loading) <= limit_pct).all())
    return secure / considered if considered else float("nan")


def n1_security_rate(net, max_contingencies: int | None = None,
                     rng: np.random.Generator | None = None,
                     island_set: set | None = None,
                     lines: list | None = None):
    """Security of the current dispatch against single-line outages.

    An outage counts as survived when the power flow solves and every bus
    voltage and every line and transformer loading stays within its limit
    (``network_violation`` in feasibility.py). Generator reactive limits are
    not part of this test. ``lines`` fixes the outages to screen.

    Returns
    -------
    (secure_fraction, n_considered, islanding_fraction)
        secure_fraction    : fraction of *non-islanding* outages that stay
                             within all limits (the operationally meaningful
                             N-1 security rate).
        n_considered       : number of non-islanding outages screened.
        islanding_fraction : fraction of screened outages that island the grid.
    """
    if lines is None:
        lines = draw_outages(net, max_contingencies, rng)
    if island_set is None:
        island_set = islanding_lines(net)

    secure, considered, islanding = 0, 0, 0
    for ln in lines:
        if ln in island_set:
            islanding += 1
            continue
        considered += 1
        if solve_outage(net, ln) and not constraint_report(net)["network_violation"]:
            secure += 1

    n_screened = len(lines)
    rate = (secure / considered) if considered else float("nan")
    isl_frac = islanding / n_screened if n_screened else float("nan")
    return rate, considered, isl_frac
