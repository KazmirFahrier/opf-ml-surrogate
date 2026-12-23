#!/usr/bin/env python
"""Step 5 -- cross-grid figures for the paper.

Reads every artifacts/results/<grid>_<target>_results.csv produced by
03_evaluate.py, concatenates them, and renders the grouped-bar and
speed/accuracy figures used in the paper. Run after evaluating each grid.

    python scripts/05_paper_figures.py
"""
import argparse
import glob
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from opfml.utils import load_config

sns.set_theme(context="paper", style="whitegrid", palette="colorblind", font_scale=1.15)
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight"})

MODEL_ORDER = ["linear", "random_forest", "xgboost", "mlp"]
LABEL = {"linear": "Linear", "random_forest": "Random Forest", "xgboost": "XGBoost", "mlp": "MLP"}


def _save(fig, out_dir, name):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(Path(out_dir) / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    res_dir = cfg["paths"]["results_dir"]
    out_dir = str(Path(cfg["paths"]["figures_dir"]) / "paper")

    files = sorted(glob.glob(str(Path(res_dir) / f"*_{cfg['target']}_results.csv")))
    if not files:
        raise SystemExit(f"No per-grid results in {res_dir}. Run 03_evaluate.py for each grid first.")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "grid" not in df.columns:
        # infer grid from filename order if the column is absent
        raise SystemExit("results CSVs missing a 'grid' column; re-run 03_evaluate.py.")
    grids = [g for g in ["case14", "case30", "case39", "case57", "case118"] if g in set(df["grid"])]
    df["grid"] = pd.Categorical(df["grid"], categories=grids, ordered=True)
    df["model_l"] = df["model"].map(LABEL)
    hue_order = [LABEL[m] for m in MODEL_ORDER if m in set(df["model"])]

    # accuracy
    fig, ax = plt.subplots(figsize=(6.6, 4))
    sns.barplot(data=df, x="grid", y="mae_pg", hue="model_l", hue_order=hue_order, ax=ax)
    ax.set_xlabel("benchmark grid"); ax.set_ylabel("generator setpoint MAE (MW)")
    ax.set_title("Prediction accuracy by grid and model"); ax.legend(title="", ncol=2, fontsize=9)
    _save(fig, out_dir, "fig2_accuracy")

    # optimality gap
    fig, ax = plt.subplots(figsize=(6.6, 4))
    sns.barplot(data=df, x="grid", y="opt_gap_mean_pct", hue="model_l", hue_order=hue_order, ax=ax)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("benchmark grid"); ax.set_ylabel("mean optimality gap (%)")
    ax.set_title("Cost gap vs. AC-OPF (negative = constraint overstep)")
    ax.legend(title="", ncol=2, fontsize=9)
    _save(fig, out_dir, "fig3_optimality_gap")

    # violation rate: network limits, and generator limits on top
    panels = [("violation_rate_network", "Voltage or loading"),
              ("violation_rate", "Any limit, generators included")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4), sharey=True)
    for ax, (col, title) in zip(axes, panels):
        d = df.assign(vr=100 * df[col])
        sns.barplot(data=d, x="grid", y="vr", hue="model_l", hue_order=hue_order, ax=ax,
                    legend=ax is axes[0])
        ax.set_xlabel("benchmark grid"); ax.set_ylabel("test cases with a violation (%)")
        ax.set_title(title); ax.set_ylim(0, 105)
    axes[0].legend(title="", ncol=2, fontsize=9)
    _save(fig, out_dir, "fig4_violation_rate")

    # speed / accuracy
    markers = {"case14": "o", "case30": "s", "case39": "P", "case57": "D", "case118": "^"}
    palette = dict(zip(MODEL_ORDER, sns.color_palette("colorblind", 4)))
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for _, r in df.iterrows():
        ax.scatter(r["speedup_chain_x"], r["mae_pg"], marker=markers.get(r["grid"], "o"),
                   color=palette[r["model"]], s=110, edgecolor="k", linewidth=0.5, zorder=3)
    ax.set_xlabel("speed-up over the AC-OPF solver, whole chain (×)")
    ax.set_ylabel("generator setpoint MAE (MW)")
    ax.set_title("Speed / accuracy trade-off across grids")
    mh = [Line2D([0], [0], marker=markers[g], color="w", markerfacecolor="#555",
                 markeredgecolor="k", markersize=9, label=g) for g in grids]
    ch = [Line2D([0], [0], marker="o", color="w", markerfacecolor=palette[m],
                 markeredgecolor="k", markersize=9, label=LABEL[m]) for m in MODEL_ORDER if m in set(df["model"])]
    leg1 = ax.legend(handles=mh, title="grid", loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5)
    ax.add_artist(leg1)
    ax.legend(handles=ch, title="model", loc="upper left", bbox_to_anchor=(1.01, 0.55), fontsize=8.5)
    _save(fig, out_dir, "fig5_speed_accuracy")

    print(f"[paper-figs] wrote cross-grid figures to {out_dir}")


if __name__ == "__main__":
    main()
