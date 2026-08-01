"""Evaluate a surrogate on three axes: accuracy, feasibility, and speed.

Accuracy   -- MAE / RMSE on the predicted setpoints (scaled back to units).
Feasibility-- run each prediction through an AC power flow, then score the
              optimality gap vs the true OPF cost and count constraint
              violations. Optionally restore feasibility with a warm-started
              OPF and record its cost + time.
Speed      -- surrogate inference time vs the recorded OPF solve time.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .feasibility import (
    apply_gen_setpoints,
    constraint_report,
    generation_cost,
    reconstruct,
    restore_feasibility,
)
from .grids import load_grid
from .sampling import apply_scenario


# --------------------------------------------------------------------------- #
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, cols: list[str]) -> dict:
    err = y_pred - y_true
    out = {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
    }
    for prefix in ("pg_", "vg_", "vm_", "va_"):
        idx = [i for i, c in enumerate(cols) if c.startswith(prefix)]
        if idx:
            out[f"mae_{prefix.rstrip('_')}"] = float(np.mean(np.abs(err[:, idx])))
    return out


def predict_physical(bundle, split) -> np.ndarray:
    """Predict on the test split and inverse-transform to physical units."""
    y_scaled = bundle["model"].predict(split.X_test)
    return bundle["y_scaler"].inverse_transform(y_scaled)


# --------------------------------------------------------------------------- #
def physics_metrics(bundle, split, cfg, max_samples: int | None = None) -> dict:
    """Reconstruct each prediction with a power flow and score it."""
    y_pred = predict_physical(bundle, split)
    target_cols = bundle["target_cols"]
    df_test = split.df_test
    n = len(df_test) if max_samples is None else min(max_samples, len(df_test))

    gaps, viol_flags, v_max, th_max = [], [], [], []
    restored_gaps, restore_times = [], []
    pf_fail = 0
    restore = cfg["eval"]["restore_feasibility"]

    net = load_grid(cfg["grid"])          # build once, reuse across samples
    for i in range(n):
        apply_scenario(net, df_test.iloc[i])
        pred = {c: float(y_pred[i, j]) for j, c in enumerate(target_cols)}
        apply_gen_setpoints(net, pred, clip=True)

        if not reconstruct(net):
            pf_fail += 1
            continue

        cost_ml = generation_cost(net)
        cost_opf = float(df_test.iloc[i]["opf_cost"])
        if cost_opf > 0:
            gaps.append(100.0 * (cost_ml - cost_opf) / cost_opf)

        rep = constraint_report(net)
        viol_flags.append(1.0 if rep["any_violation"] else 0.0)
        v_max.append(rep["v_max_pu"])
        th_max.append(rep["thermal_max_pct"])

        if restore and rep["any_violation"]:
            r = restore_feasibility(net)
            if r["restored"] and cost_opf > 0:
                restored_gaps.append(100.0 * (r["restored_cost"] - cost_opf) / cost_opf)
                restore_times.append(r["restore_time_s"])

    def _stat(a, f):
        return float(f(a)) if len(a) else float("nan")

    return {
        "n_eval": n,
        "pf_fail_rate": pf_fail / max(1, n),
        "opt_gap_mean_pct": _stat(gaps, np.mean),
        "opt_gap_median_pct": _stat(gaps, np.median),
        "opt_gap_p95_pct": _stat(gaps, lambda a: np.percentile(a, 95)),
        "violation_rate": _stat(viol_flags, np.mean),
        "v_viol_max_pu": _stat(v_max, np.max),
        "thermal_viol_max_pct": _stat(th_max, np.max),
        "restored_gap_mean_pct": _stat(restored_gaps, np.mean),
        "restore_time_mean_s": _stat(restore_times, np.mean),
    }


# --------------------------------------------------------------------------- #
def timing_metrics(bundle, split, cfg, repeats: int = 5) -> dict:
    """Batched inference throughput vs the OPF solver time.

    Inference is timed over the *entire* test set and repeated several times;
    the median wall-clock is used so the per-sample figure is not dominated by
    one-off overheads. OPF time is the mean single-solve time recorded during
    dataset generation (PYPOWER interior point).
    """
    X = split.X_test
    n = len(X)
    _ = bundle["model"].predict(X[: min(8, n)])   # warm up caches / lazy init

    times = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        bundle["model"].predict(X)
        times.append(time.perf_counter() - t0)
    infer_total = float(np.median(times))
    infer_per = infer_total / max(1, n)

    opf_per = float(np.nanmean(split.df_test["opf_time_s"].to_numpy()))
    return {
        "infer_time_per_sample_s": infer_per,
        "infer_throughput_per_s": (1.0 / infer_per) if infer_per > 0 else float("nan"),
        "opf_time_per_sample_s": opf_per,
        "speedup_x": opf_per / infer_per if infer_per > 0 else float("nan"),
    }


def true_setpoints(df_row, target_cols) -> dict:
    """Extract the optimal (ground-truth) setpoints from a stored test row."""
    return {c: float(df_row[c]) for c in target_cols if c in df_row}


def n1_metrics(bundle, split, cfg, m_samples: int = 40, k_contingencies: int = 20) -> dict:
    """N-1 security of the ML dispatch vs. the true OPF dispatch.

    For up to ``m_samples`` test cases we reconstruct both the predicted and the
    optimal dispatch, then screen up to ``k_contingencies`` single-line outages
    on each (see contingency.py). We report the mean fraction of outages each
    dispatch survives---answering whether the surrogate is as secure as the
    solver.
    """
    from .contingency import n1_security_rate, islanding_lines
    from .feasibility import apply_gen_setpoints, reconstruct
    from .grids import load_grid
    from .sampling import apply_scenario

    rng = np.random.default_rng(0)
    y_pred = predict_physical(bundle, split)
    target_cols = bundle["target_cols"]
    df_test = split.df_test
    n = min(m_samples, len(df_test))

    net = load_grid(cfg["grid"])          # reused for the ML dispatch
    net2 = load_grid(cfg["grid"])         # reused for the optimal dispatch
    island_set = islanding_lines(net)     # fixed topology property, computed once
    ml_rates, opf_rates, isl_fracs = [], [], []
    for i in range(n):
        # ML dispatch
        apply_scenario(net, df_test.iloc[i])
        apply_gen_setpoints(net, {c: float(y_pred[i, j]) for j, c in enumerate(target_cols)}, clip=True)
        if reconstruct(net):
            r, _, _ = n1_security_rate(net, max_contingencies=k_contingencies, rng=rng, island_set=island_set)
            if not np.isnan(r):
                ml_rates.append(r)
        # true OPF dispatch
        apply_scenario(net2, df_test.iloc[i])
        apply_gen_setpoints(net2, true_setpoints(df_test.iloc[i], target_cols), clip=True)
        if reconstruct(net2):
            r2, _, isl = n1_security_rate(net2, max_contingencies=k_contingencies, rng=rng)
            if not np.isnan(r2):
                opf_rates.append(r2)
            if not np.isnan(isl):
                isl_fracs.append(isl)

    def m(a):
        return float(np.mean(a)) if a else float("nan")

    return {
        "n1_n_eval": n,
        "n1_secure_ml": m(ml_rates),      # over non-islanding contingencies
        "n1_secure_opf": m(opf_rates),
        "n1_islanding_frac": m(isl_fracs),
        "n1_gap": m(opf_rates) - m(ml_rates) if ml_rates and opf_rates else float("nan"),
    }


# --------------------------------------------------------------------------- #
def evaluate_bundle(bundle, split, cfg, max_physics: int | None = None) -> dict:
    y_pred = predict_physical(bundle, split)
    y_true = split.y_scaler.inverse_transform(split.y_test)
    row = {"model": bundle["name"]}
    row.update(regression_metrics(y_true, y_pred, bundle["target_cols"]))
    row.update(physics_metrics(bundle, split, cfg, max_samples=max_physics))
    row.update(timing_metrics(bundle, split, cfg))
    return row


def results_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)
