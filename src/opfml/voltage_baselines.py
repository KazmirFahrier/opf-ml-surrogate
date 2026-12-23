"""Training-free reference rules for the bus-voltage task of the graph networks.

The graph networks receive Vg, the optimal voltage setpoint of every generator,
as an input. At those buses the input is the answer. A reference that ignores Vg
(the role mean) is therefore too easy to beat. The last two of these rules use Vg
as well:

role_mean      average optimal voltage of slack, generator and load buses in the
               training grids. Uses no input of the test case.
copy_vg        role mean, with Vg copied in at the generator buses.
interpolate_vg Vg at the generator buses, and every other bus set to the weighted
               average of its neighbours (weights 1/reactance): what a network
               without reactive load would settle to. It also uses the voltage
               of the slack bus. That is a fixed setpoint from the grid file,
               and the graph networks do not see it.
"""
from __future__ import annotations

import numpy as np

from .gnn2 import role_prior

VG = 3   # column of Vg in GridGraph.features


def copy_vg(g, X: np.ndarray, role_means: dict) -> np.ndarray:
    """X: [N, F] features of one case. Returns the predicted voltage per bus."""
    pred = role_prior(g, role_means).copy()
    known = g.is_gen > 0
    pred[known] = X[known, VG]
    return pred


def interpolate_vg(g, X: np.ndarray, slack_vm: float) -> np.ndarray:
    """Harmonic interpolation between the buses whose voltage is known."""
    # A_phys is row-normalised with a unit self loop, so w_ij = A_ij / A_ii.
    W = g.A_phys / np.diag(g.A_phys)[:, None]
    W = W.astype(float)
    np.fill_diagonal(W, 0.0)
    L = np.diag(W.sum(1)) - W

    gen, slack = g.is_gen > 0, g.is_slack > 0
    v = np.zeros(len(g.buses))
    v[slack] = slack_vm
    v[gen] = X[gen, VG]
    known = gen | slack
    v[~known] = np.linalg.solve(L[np.ix_(~known, ~known)], -L[np.ix_(~known, known)] @ v[known])
    return v


def reference_errors(g, F: list, Y: list, role_means: dict) -> dict:
    """Mean absolute error (per unit) of every rule on the cases (F, Y)."""
    from .grids import load_grid

    slack_vm = float(load_grid(g.grid).ext_grid["vm_pu"].iloc[0])
    prior = role_prior(g, role_means)

    def error(predict):
        return float(np.mean([np.abs(predict(X) - y).mean() for X, y in zip(F, Y)]))

    return {"role_mean": error(lambda X: prior),
            "copy_vg": error(lambda X: copy_vg(g, X, role_means)),
            "interpolate_vg": error(lambda X: interpolate_vg(g, X, slack_vm))}
