"""N-1 contingency screening for a given operating point.

A dispatch that is optimal for the intact grid may still be insecure: the loss
of a single line can overload others or push voltages out of bounds. The N-1
criterion requires the system to remain within limits after any single credible
outage. Here we ask a sharper question than "is the base case feasible?"---we
ask whether an *ML-predicted* dispatch is as N-1 secure as the true OPF
dispatch.

Given a pandapower net whose generator setpoints are already fixed (by a
prediction or by the optimal solution) and whose base-case power flow has
solved, ``n1_security_rate`` sweeps single-line outages, re-solves the power
flow for each, and reports the fraction of contingencies under which the system
stays within all limits. Islanding or divergence counts as insecure.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandapower as pp

from .feasibility import constraint_report

warnings.filterwarnings("ignore")


def n1_security_rate(net, max_contingencies: int | None = None,
                     rng: np.random.Generator | None = None) -> tuple[float, int]:
    """Fraction of single-line outages the current dispatch survives.

    Parameters
    ----------
    net : pandapower net with a fixed dispatch and a solved base-case power flow.
    max_contingencies : cap the number of screened lines (random subset) for
        speed on large grids; ``None`` screens every line.
    rng : numpy Generator used when subsampling contingencies.

    Returns
    -------
    (secure_fraction, n_screened)
    """
    lines = list(net.line.index)
    if max_contingencies is not None and len(lines) > max_contingencies:
        rng = rng or np.random.default_rng(0)
        lines = list(rng.choice(lines, size=max_contingencies, replace=False))

    secure, total = 0, 0
    for ln in lines:
        net.line.at[ln, "in_service"] = False
        try:
            pp.runpp(net, init="results")   # warm start from the intact solution
            converged = bool(net.converged)
        except Exception:
            converged = False
        net.line.at[ln, "in_service"] = True   # restore for the next screen

        total += 1
        if not converged:
            continue                          # islanding / divergence = insecure
        if not constraint_report(net)["any_violation"]:
            secure += 1
    return (secure / total if total else float("nan")), total
