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

    for i in range(n):
        net = load_grid(cfg["grid"])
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
def timing_metrics(bundle, split, cfg) -> dict:
    """Amortised inference time vs the OPF solver time recorded at data-gen."""
    n = min(cfg["eval"]["n_timing_runs"], len(split.X_test))
    X = split.X_test[:n]

    t0 = time.perf_counter()
    _ = bundle["model"].predict(X)
    infer_total = time.perf_counter() - t0
    infer_per = infer_total / max(1, n)

    opf_per = float(np.nanmean(split.df_test["opf_time_s"].to_numpy()[:n]))
    return {
        "infer_time_per_sample_s": infer_per,
        "opf_time_per_sample_s": opf_per,
        "speedup_x": opf_per / infer_per if infer_per > 0 else float("nan"),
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
