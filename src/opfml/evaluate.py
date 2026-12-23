"""Evaluate a surrogate on three axes: accuracy, feasibility, and speed.

Accuracy   -- MAE / RMSE on the predicted setpoints (scaled back to units).
Feasibility-- run each prediction through an AC power flow, then score the
              optimality gap vs the true OPF cost and count constraint
              violations. Optionally restore feasibility with a warm-started
              OPF and record its cost + time.
Speed      -- two figures, both against the OPF solver on the same machine:
              the bare prediction in a large batch, and the whole chain for one
              case (predict, power flow, and a new OPF where a limit is broken).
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
def physics_metrics(bundle, split, cfg, max_samples: int | None = None,
                    n_reference: int = 100) -> dict:
    """Reconstruct each prediction with a power flow and score it.

    Three times are measured on the way: the power flow with the limit check, the
    repair where a limit is broken, and a plain AC-OPF on about ``n_reference`` of the
    same cases. The plain solves are spread over the loop, so a machine that gets
    slower or faster affects both sides of the speed-up. The solve times stored in
    the dataset are not used: they may come from another machine.
    """
    y_pred = predict_physical(bundle, split)
    target_cols = bundle["target_cols"]
    df_test = split.df_test
    n = len(df_test) if max_samples is None else min(max_samples, len(df_test))

    gaps, viol_flags, v_max, th_max = [], [], [], []
    restored_gaps, restore_times, pf_times = [], [], []
    q_flags, p_flags, net_flags, strict_flags, q_max, p_max = [], [], [], [], [], []
    opf_times = []
    pf_fail = unrepaired = 0
    restore = cfg["eval"]["restore_feasibility"]
    every = max(1, n // n_reference)

    net = load_grid(cfg["grid"])          # build once, reuse across samples
    plain = load_grid(cfg["grid"])        # for the solves without a surrogate
    if n:
        _timed_opf(plain, df_test.iloc[0])  # the first solve loads code: not counted
    for i in range(n):
        if i % every == 0:
            opf_times.append(_timed_opf(plain, df_test.iloc[i]))
        apply_scenario(net, df_test.iloc[i])
        pred = {c: float(y_pred[i, j]) for j, c in enumerate(target_cols)}

        t0 = time.perf_counter()
        apply_gen_setpoints(net, pred, clip=True)
        solved = reconstruct(net)
        rep = constraint_report(net) if solved else None
        pf_times.append(time.perf_counter() - t0)
        if not solved:
            pf_fail += 1
            continue

        cost_ml = generation_cost(net)
        cost_opf = float(df_test.iloc[i]["opf_cost"])
        if cost_opf > 0:
            gaps.append(100.0 * (cost_ml - cost_opf) / cost_opf)

        viol_flags.append(1.0 if rep["any_violation"] else 0.0)
        v_max.append(rep["v_max_pu"])
        th_max.append(rep["thermal_max_pct"])
        net_flags.append(float(rep["network_violation"]))
        q_flags.append(float(rep["reactive_violation"]))
        p_flags.append(float(rep["slack_p_violation"]))
        strict_flags.append(float(rep["strict_violation"]))
        q_max.append(rep["q_max_mvar"])
        p_max.append(rep["slack_p_max_mw"])

        if restore and rep["any_violation"]:
            r = restore_feasibility(net)
            restore_times.append(r["restore_time_s"])
            if not r["restored"]:
                unrepaired += 1
            elif cost_opf > 0:
                restored_gaps.append(100.0 * (r["restored_cost"] - cost_opf) / cost_opf)

    def _stat(a, f):
        return float(f(a)) if len(a) else float("nan")

    # A dispatch can only be cheaper than the optimum by breaking a limit, so
    # the gap is also given for the cases that respect every limit.
    legal_gaps = [g for g, v in zip(gaps, viol_flags) if not v] if len(gaps) == len(viol_flags) else []

    return {
        "n_eval": n,
        "pf_fail_rate": pf_fail / max(1, n),
        "opt_gap_mean_pct": _stat(gaps, np.mean),
        "opt_gap_median_pct": _stat(gaps, np.median),
        "opt_gap_p95_pct": _stat(gaps, lambda a: np.percentile(a, 95)),
        "opt_gap_legal_mean_pct": _stat(legal_gaps, np.mean),
        "violation_rate": _stat(viol_flags, np.mean),
        "violation_rate_network": _stat(net_flags, np.mean),
        "violation_rate_reactive": _stat(q_flags, np.mean),
        "violation_rate_slack_p": _stat(p_flags, np.mean),
        "violation_rate_strict": _stat(strict_flags, np.mean),
        "v_viol_max_pu": _stat(v_max, np.max),
        "thermal_viol_max_pct": _stat(th_max, np.max),
        "q_viol_max_mvar": _stat(q_max, np.max),
        "slack_p_viol_max_mw": _stat(p_max, np.max),
        "restored_gap_mean_pct": _stat(restored_gaps, np.mean),
        "restore_time_mean_s": _stat(restore_times, np.mean),
        "restore_fail_rate": unrepaired / max(1, n),
        # per case of the whole test set: repairs, and a plain solve where there was no
        # power flow to start from or the repair failed
        "repair_time_per_case_s": (sum(restore_times) + (pf_fail + unrepaired) * _stat(opf_times, np.mean))
                                  / n if restore and n else 0.0,
        "pf_time_mean_s": _stat(pf_times, np.mean),
        "opf_time_per_sample_s": _stat(opf_times, np.mean),
    }


# --------------------------------------------------------------------------- #
def _timed_opf(net, scenario) -> float:
    """Time of one AC-OPF solve from the shipped setpoints, without a surrogate."""
    from .datagen import _solve_one

    apply_scenario(net, scenario)
    t0 = time.perf_counter()
    _solve_one(net)
    return time.perf_counter() - t0


def timing_metrics(bundle, split, cfg, opf_time: float, repeats: int = 5) -> dict:
    """Time of the prediction alone, in a batch and one case at a time.

    Each figure is a median over repeats, so one-off overheads do not dominate.
    ``speedup_batch_x`` compares the bare batched prediction with the solver. It
    leaves out the power flow and the repair, so it is not the speed-up a user
    would see. ``evaluate_bundle`` adds that one (``speedup_chain_x``).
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

    n_single = min(int(cfg["eval"].get("n_timing_runs", 50)), n)
    singles = []
    for i in range(n_single):
        t0 = time.perf_counter()
        bundle["model"].predict(X[i:i + 1])
        singles.append(time.perf_counter() - t0)

    return {
        "infer_time_per_sample_s": infer_per,
        "infer_time_single_s": float(np.median(singles)),
        "infer_throughput_per_s": (1.0 / infer_per) if infer_per > 0 else float("nan"),
        "speedup_batch_x": opf_time / infer_per if infer_per > 0 else float("nan"),
    }


def true_setpoints(df_row, target_cols) -> dict:
    """Extract the optimal (ground-truth) setpoints from a stored test row."""
    return {c: float(df_row[c]) for c in target_cols if c in df_row}


def n1_metrics(bundle, split, cfg, m_samples: int = 40,
               k_contingencies: int | None = 20) -> dict:
    """N-1 security of the ML dispatch vs. the true OPF dispatch.

    For up to ``m_samples`` test cases we reconstruct both the predicted and the
    optimal dispatch, then screen the *same* single-line outages on each: up to
    ``k_contingencies`` drawn per case, or every line if it is None (see
    contingency.py). We report the mean fraction of outages each dispatch
    survives, and their paired difference with a 95% bootstrap interval over
    the operating points. ``n1_points`` lists every point with its demand.
    """
    from .contingency import draw_outages, islanding_lines, n1_security_rate

    rng = np.random.default_rng(0)
    y_pred = predict_physical(bundle, split)
    target_cols = bundle["target_cols"]
    df_test = split.df_test
    n = min(m_samples, len(df_test))

    net = load_grid(cfg["grid"])          # reused for the ML dispatch
    net2 = load_grid(cfg["grid"])         # reused for the optimal dispatch
    island_set = islanding_lines(net)     # fixed topology property, computed once
    nominal = float(net.load["p_mw"].sum())
    ml_rates, opf_rates, isl_fracs, points = [], [], [], []
    for i in range(n):
        lines = draw_outages(net, k_contingencies, rng)   # one draw, used for both
        # ML dispatch
        apply_scenario(net, df_test.iloc[i])
        apply_gen_setpoints(net, {c: float(y_pred[i, j]) for j, c in enumerate(target_cols)}, clip=True)
        if not reconstruct(net):
            continue
        r, _, isl = n1_security_rate(net, island_set=island_set, lines=lines)
        # true OPF dispatch
        apply_scenario(net2, df_test.iloc[i])
        apply_gen_setpoints(net2, true_setpoints(df_test.iloc[i], target_cols), clip=True)
        if not reconstruct(net2):
            continue
        r2, _, _ = n1_security_rate(net2, island_set=island_set, lines=lines)
        if not (np.isnan(r) or np.isnan(r2)):
            ml_rates.append(r)
            opf_rates.append(r2)
            isl_fracs.append(isl)
            points.append({"test_case": i, "demand": float(net.load["p_mw"].sum()) / nominal,
                           "predicted": r, "optimum": r2})

    def m(a):
        return float(np.mean(a)) if a else float("nan")

    low = high = float("nan")
    if ml_rates:
        diff = np.array(opf_rates) - np.array(ml_rates)
        boot = np.random.default_rng(0).choice(diff, size=(2000, len(diff))).mean(axis=1)
        low, high = np.percentile(boot, [2.5, 97.5])

    return {
        "n1_n_eval": len(ml_rates),
        "n1_secure_ml": m(ml_rates),      # over non-islanding contingencies
        "n1_secure_opf": m(opf_rates),
        "n1_islanding_frac": m(isl_fracs),
        "n1_gap": m(opf_rates) - m(ml_rates),   # positive: the optimum is more secure
        "n1_gap_low": float(low),
        "n1_gap_high": float(high),
        "n1_points": points,
    }


# --------------------------------------------------------------------------- #
def evaluate_bundle(bundle, split, cfg, max_physics: int | None = None) -> dict:
    y_pred = predict_physical(bundle, split)
    y_true = split.y_scaler.inverse_transform(split.y_test)
    row = {"model": bundle["name"]}
    row.update(regression_metrics(y_true, y_pred, bundle["target_cols"]))
    row.update(physics_metrics(bundle, split, cfg, max_samples=max_physics))
    row.update(timing_metrics(bundle, split, cfg, row["opf_time_per_sample_s"]))
    # One case through the whole chain: predict, solve the power flow and check the
    # limits, and solve the OPF after all when a limit is broken.
    row["chain_time_s"] = (row["infer_time_single_s"] + row["pf_time_mean_s"]
                           + row["repair_time_per_case_s"])
    row["speedup_chain_x"] = row["opf_time_per_sample_s"] / row["chain_time_s"]
    return row


def results_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)
