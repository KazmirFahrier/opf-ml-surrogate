"""Sample load scenarios around a benchmark grid's nominal point.

A test grid comes with one operating point, but training needs thousands. This sampler
scales the nominal loads, in one of two modes:

* independent   -- each load scaled by its own U(low, high) factor.
* correlated    -- one system load level is drawn for all loads, then a small random
                   factor per load. This is the default. All loads rise and fall
                   together, more than real demand does, so the data are easy: on
                   case39 a rule that sees only total demand beats every model
                   (scripts/13_dispatch_baselines.py).

This is not the method of OPF-Learn (Joswig-Jones et al., 2021), which samples loads
from a convex set that contains the feasible ones. Nothing here checks that a scenario
can be solved. The ones that cannot are dropped after the AC-OPF (datagen.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sample_loads(net, cfg_data: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Return a DataFrame of load scenarios.

    Columns: p_<i> and q_<i> for each load index i in net.load.
    Rows: one scenario each.
    """
    n = cfg_data["n_samples"]
    low, high = cfg_data["load_scale_low"], cfg_data["load_scale_high"]
    jitter = cfg_data["pf_scale_jitter"]

    p0 = net.load["p_mw"].to_numpy(dtype=float)          # nominal active load
    q0 = net.load["q_mvar"].to_numpy(dtype=float)        # nominal reactive load
    n_load = len(p0)

    if cfg_data.get("correlated", True):
        global_level = rng.uniform(low, high, size=(n, 1))
        per_bus = rng.uniform(1.0 - jitter, 1.0 + jitter, size=(n, n_load))
        scale = global_level * per_bus
    else:
        scale = rng.uniform(low, high, size=(n, n_load))

    # Reactive load gets an extra independent jitter to vary the power factor.
    q_scale = scale * rng.uniform(1.0 - jitter, 1.0 + jitter, size=(n, n_load))

    p = scale * p0
    q = q_scale * q0

    cols = {f"p_{i}": p[:, k] for k, i in enumerate(net.load.index)}
    cols.update({f"q_{i}": q[:, k] for k, i in enumerate(net.load.index)})
    return pd.DataFrame(cols)


def apply_scenario(net, scenario: pd.Series) -> None:
    """Write a single sampled load scenario into the pandapower net in place."""
    for i in net.load.index:
        net.load.at[i, "p_mw"] = float(scenario[f"p_{i}"])
        net.load.at[i, "q_mvar"] = float(scenario[f"q_{i}"])
