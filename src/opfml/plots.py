"""Publication-quality figures (matplotlib + seaborn).

Every figure is saved as both PNG (300 dpi, for slides/README) and PDF
(vector, for the paper). Colours use a colour-blind-safe palette.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / server-safe
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_theme(context="paper", style="whitegrid", palette="colorblind", font_scale=1.2)
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight"})


def _save(fig, figures_dir, name):
    d = Path(figures_dir)
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    return d / f"{name}.png"


def learning_curve(history: dict, figures_dir, name="fig_learning_curve"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["train"], label="train")
    ax.plot(history["val"], label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE loss (scaled)")
    ax.set_yscale("log")
    ax.set_title("MLP surrogate learning curve")
    ax.legend()
    return _save(fig, figures_dir, name)


def optimality_gap_bars(results_df, figures_dir, name="fig_optimality_gap"):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    d = results_df.sort_values("opt_gap_mean_pct")
    ax.bar(d["model"], d["opt_gap_mean_pct"])
    ax.set_ylabel("mean optimality gap (%)")
    ax.set_xlabel("surrogate model")
    ax.set_title("Cost sub-optimality vs AC-OPF solver")
    for i, v in enumerate(d["opt_gap_mean_pct"]):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    return _save(fig, figures_dir, name)


def violation_bars(results_df, figures_dir, name="fig_violation_rate"):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    d = results_df.sort_values("violation_rate")
    ax.bar(d["model"], 100 * d["violation_rate"], color=sns.color_palette("colorblind")[3])
    ax.set_ylabel("test cases with any violation (%)")
    ax.set_xlabel("surrogate model")
    ax.set_title("Constraint-violation rate (before restoration)")
    return _save(fig, figures_dir, name)


def speedup_vs_accuracy(results_df, figures_dir, name="fig_speed_accuracy"):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for _, r in results_df.iterrows():
        ax.scatter(r["speedup_x"], r["opt_gap_mean_pct"], s=90)
        ax.annotate(r["model"], (r["speedup_x"], r["opt_gap_mean_pct"]),
                    xytext=(5, 5), textcoords="offset points", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("speed-up over OPF solver (x, log)")
    ax.set_ylabel("mean optimality gap (%)")
    ax.set_title("Speed / accuracy trade-off")
    return _save(fig, figures_dir, name)


def pred_vs_true_scatter(y_true, y_pred, cols, figures_dir, name="fig_pred_vs_true"):
    """Scatter of predicted vs true for the first Pg target column."""
    pg_idx = [i for i, c in enumerate(cols) if c.startswith("pg_")]
    j = pg_idx[0] if pg_idx else 0
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true[:, j], y_pred[:, j], s=8, alpha=0.4)
    lims = [min(y_true[:, j].min(), y_pred[:, j].min()),
            max(y_true[:, j].max(), y_pred[:, j].max())]
    ax.plot(lims, lims, "k--", lw=1)
    ax.set_xlabel(f"true {cols[j]} (MW)")
    ax.set_ylabel(f"predicted {cols[j]} (MW)")
    ax.set_title("Predicted vs. optimal setpoint")
    return _save(fig, figures_dir, name)
