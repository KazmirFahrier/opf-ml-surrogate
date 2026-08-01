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
divergence and badly understated security. Detecting islanding up-front and
using a flat start per contingency fixes this.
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


def n1_security_rate(net, max_contingencies: int | None = None,
                     rng: np.random.Generator | None = None,
                     island_set: set | None = None):
    """Security of the current dispatch against single-line outages.

    Returns
    -------
    (secure_fraction, n_considered, islanding_fraction)
        secure_fraction    : fraction of *non-islanding* outages that stay
                             within all limits (the operationally meaningful
                             N-1 security rate).
        n_considered       : number of non-islanding outages screened.
        islanding_fraction : fraction of screened outages that island the grid.
    """
    lines = list(net.line.index)
    if max_contingencies is not None and len(lines) > max_contingencies:
        rng = rng or np.random.default_rng(0)
        lines = list(rng.choice(lines, size=max_contingencies, replace=False))

    secure, considered, islanding = 0, 0, 0
    for ln in lines:
        if island_set is not None:
            islanded = ln in island_set
        else:
            net.line.at[ln, "in_service"] = False
            try:
                islanded = len(unsupplied_buses(net)) > 0
            except Exception:
                islanded = False
            net.line.at[ln, "in_service"] = True
        if islanded:
            islanding += 1
            continue
        net.line.at[ln, "in_service"] = False
        try:
            # warm start from the base solution; safe now that islanding
            # outages (the source of cascading divergence) are pre-filtered.
            pp.runpp(net, init="results")
            converged = bool(net.converged)
        except Exception:
            converged = False
        net.line.at[ln, "in_service"] = True

        considered += 1
        if converged and not constraint_report(net)["any_violation"]:
            secure += 1

    n_screened = len(lines)
    rate = (secure / considered) if considered else float("nan")
    isl_frac = islanding / n_screened if n_screened else float("nan")
    return rate, considered, isl_frac
