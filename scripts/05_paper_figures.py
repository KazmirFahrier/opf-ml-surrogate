#!/usr/bin/env python
"""Step 5 -- the figures of the README and the papers.

Reads what the other scripts wrote to artifacts/results and draws every figure
whose input is there. Figures without input are skipped, and named.

    python scripts/05_paper_figures.py

fig2_accuracy           models and simple references   (03, and 13 if its files are there)
fig3_optimality_gap     cost gap                       (03)
fig4_violation_rate     network limits, all limits     (03)
fig5_speed_accuracy     whole-chain speed-up           (03)
fig8_n1_security        paired N-1 difference          (06)
fig9_security_ladder    every security method          (14)
fig10_mlsc              learned secure dispatch        (08)
fig13_gnn               first network, voltage rules   (09)
fig14_scale             networks and voltage rules     (10, 11)
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from opfml.utils import load_config

sns.set_theme(context="paper", style="whitegrid", palette="colorblind", font_scale=1.1)
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight"})

GRIDS = ["case14", "case30", "case39", "case57", "case118"]
LABEL = {"linear": "Linear", "random_forest": "Random forest", "xgboost": "XGBoost", "mlp": "Neural network",
         "total_demand": "Total demand only", "xgboost_total": "XGBoost + total demand"}
MODELS = ["linear", "random_forest", "xgboost", "mlp"]
COLOR = dict(zip([*MODELS, "total_demand", "xgboost_total"], sns.color_palette("colorblind", 6)))
MARKER = {"case14": "o", "case30": "s", "case39": "P", "case57": "D", "case118": "^"}


def _tables(folder, target, kind):
    """All <grid>_<target>_<kind>.csv files as one table, or None."""
    files = [folder / f"{g}_{target}_{kind}.csv" for g in GRIDS]
    parts = [pd.read_csv(f).assign(grid=f.name.split("_")[0]) for f in files if f.exists()]
    return pd.concat(parts, ignore_index=True) if parts else None


def _json(folder, name):
    path = folder / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _bars(ax, d, value, models, label=True):
    """Grouped bars: one group per grid, one colour per model."""
    grids = [g for g in GRIDS if g in set(d["grid"])]
    width = 0.8 / len(models)
    for k, m in enumerate(models):
        y = [d.loc[(d["grid"] == g) & (d["model"] == m), value].mean() for g in grids]
        x = [i + (k - (len(models) - 1) / 2) * width for i in range(len(grids))]
        ax.bar(x, y, width * 0.92, color=COLOR[m], label=LABEL[m] if label else None)
    ax.set_xticks(range(len(grids)), grids)
    ax.grid(axis="x", visible=False)


def _legend_above(ax, ncol, y=1.0, **kw):
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=9, frameon=False, **kw)


def accuracy(res, base=None):
    """Error of every model, with the simple references of script 13 if given."""
    models = MODELS
    if base is not None:
        res = pd.concat([res, base], ignore_index=True)
        models = [*MODELS, "total_demand", "xgboost_total"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    _bars(ax, res, "mae_pg", models)
    ax.set_yscale("log")
    ax.set_ylabel("error of generator power (MW, log scale)")
    _legend_above(ax, 3)
    return fig


def optimality_gap(res):
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    _bars(ax, res, "opt_gap_mean_pct", MODELS)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("mean cost gap to AC-OPF (%)")
    ax.set_xlabel("below zero means that a limit was broken")
    _legend_above(ax, 4, columnspacing=1.0)
    return fig


def violation_rate(res):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
    for ax, (col, title) in zip(axes, [("violation_rate_network", "Voltage or loading"),
                                       ("violation_rate", "Any limit, generators included")]):
        _bars(ax, res.assign(**{col: 100 * res[col]}), col, MODELS, label=ax is axes[0])
        ax.set_title(title)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("test cases with a violation (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.97),
               ncol=4, fontsize=9, frameon=False)
    return fig


def speed_accuracy(res):
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for _, r in res.iterrows():
        ax.scatter(r["speedup_chain_x"], r["mae_pg"], marker=MARKER[r["grid"]], color=COLOR[r["model"]],
                   s=95, edgecolor="k", linewidth=0.5, zorder=3)
    ax.axvline(1, color="k", lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("speed-up of the whole chain over the AC-OPF solver (x)")
    ax.set_ylabel("error of generator power (MW, log scale)")
    grids = [g for g in GRIDS if g in set(res["grid"])]
    first = ax.legend(handles=[Line2D([], [], marker=MARKER[g], ls="", color="#555", label=g) for g in grids],
                      title="grid", loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    ax.add_artist(first)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=COLOR[m], label=LABEL[m]) for m in MODELS],
              title="model", loc="upper left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    return fig


def n1_security(n1):
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    grids = [g for g in GRIDS if g in set(n1["grid"])]
    for k, m in enumerate(MODELS):
        for i, g in enumerate(grids):
            r = n1[(n1["grid"] == g) & (n1["model"] == m)]
            if len(r):
                r = 100 * r.iloc[0][["n1_gap", "n1_gap_low", "n1_gap_high"]].astype(float)
                x = i + (k - 1.5) * 0.18
                ax.plot([x, x], [-r["n1_gap_high"], -r["n1_gap_low"]], color=COLOR[m], lw=2)
                ax.plot(x, -r["n1_gap"], "o", color=COLOR[m], label=LABEL[m] if i == 0 else None)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(grids)),
                  [f"{g}\noptimum {100 * n1.loc[n1['grid'] == g, 'n1_secure_opf'].mean():.0f}%" for g in grids])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("survived outages, model minus optimum\n(percentage points, 95% interval)")
    _legend_above(ax, 4, columnspacing=1.0)
    return fig


def _survived(ax, names, thermal, network):
    """Two bars per method: outages without an overload, and with voltages in band."""
    for k, (values, label) in enumerate([(thermal, "no overload"), (network, "and voltages in band")]):
        y = [i + (k - 0.5) * 0.36 for i in range(len(names))]
        v = [100 * values[n] for n in names]
        ax.barh(y, v, 0.33, label=label, color=sns.color_palette("colorblind")[k])
        for a, b in zip(y, v):
            ax.text(b + 1, a, f"{b:.0f}", va="center", fontsize=8.5)
    ax.set_yticks(range(len(names)), names.values())
    ax.set_xlim(0, 112)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("line outages survived (%)")


def security_ladder(ladders):
    names = {"optimum": "AC optimum", "secure_dc": "Preventive,\nshipped voltages",
             "secure_dc_v": "Preventive,\nvoltages within limits",
             "secure_dc_vq": "Preventive\n+ voltage control", "corrective": "Corrective"}
    fig, axes = plt.subplots(1, len(ladders), figsize=(5.4 * len(ladders), 3.8), sharey=True, squeeze=False)
    for ax, lad in zip(axes[0], ladders):
        _survived(ax, names, *({n: lad["rows"][n][c] for n in names} for c in ("thermal", "network")))
        ax.set_title(f"{lad['grid']}, {lad['operating_points']} operating points")
    axes[0][0].invert_yaxis()
    axes[0][0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.09), ncol=2, fontsize=8.5)
    return fig


def learned_security(d):
    names = {"base AC-OPF": "AC-OPF", "surrogate(base)": "Model trained on it",
             "SC-DCOPF solver": "Secure DC-OPF", "surrogate(SC)": "Model trained on it"}
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    _survived(ax, names, d["thermal_n1"], d["network_n1"])
    ax.invert_yaxis()
    ax.set_title(f"{d['grid']}, {d['test_points']} test scenarios")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5)
    return fig


RULES = {"role_mean": "Role mean (no input)", "copy_vg": "Copy generator voltages",
         "interpolate_vg": "Copy and interpolate", "bus_mean": "Usual voltage of each bus"}
RULE_COLOR = "#8a8a8a"


def _voltage_bars(panels, network_label):
    """One panel per study. Each has (title, errors of the rules, [(network, error, spread)])."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.4), squeeze=False)
    for ax, (title, rules, nets) in zip(axes[0], panels):
        rows = [(label, rules[k], 0, RULE_COLOR) for k, label in RULES.items() if k in rules]
        rows += [(*net, COLOR["linear"]) for net in nets]
        for i, (_, error, spread, color) in enumerate(rows):
            ax.barh(i, error, 0.6, color=color, xerr=spread or None, error_kw={"ecolor": "#222222", "capsize": 3})
            ax.text(error + spread, i, f" {error:.1f}", va="center", fontsize=9)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.15 * max(r[1] + r[2] for r in rows))
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("voltage error (0.001 pu)")
        ax.set_title(title)
    fig.tight_layout()
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=RULE_COLOR, label="no network"),
                        plt.Rectangle((0, 0), 1, 1, color=COLOR["linear"], label=network_label)],
               loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, fontsize=9, frameon=False)
    return fig


def small_network(d):
    """The first, three-layer network: on a new grid and on its own grid (script 09)."""
    new, own = d["transfer"], d["in_grid"]
    return _voltage_bars(
        [(f"New grid: {new['test']}", new["references"],
          [(label, new[k]["mean"], new[k]["std"]) for k, label in
           (("plain_gcn", "Plain GCN"), ("physics_gcn", "Physics GCN"))]),
         (f"Own grid: {own['grid']}", own["references"],
          [("Physics GCN", own["gnn"]["mean"], own["gnn"]["std"])])],
        f"one network, average and spread of {d['seeds']} trainings")


def voltage_transfer(studies):
    return _voltage_bars([(title, s["references"], [(label, s["rows"][k]["ensemble"], 0)
                                                    for k, label in nets.items() if k in s["rows"]])
                          for title, s, nets in studies], "network, average of 5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--results", default=None, help="folder with the result files")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    folder = Path(args.results or cfg["paths"]["results_dir"])
    out = Path(args.out or Path(cfg["paths"]["figures_dir"]) / "paper")
    out.mkdir(parents=True, exist_ok=True)

    res, base, n1 = (_tables(folder, cfg["target"], k) for k in ("results", "baselines", "n1"))
    ladders = [x for x in (_json(folder, f"{g}_security_ladder") for g in GRIDS) if x]
    learned = _json(folder, "case39_learned_security")
    studies = []
    small, large = _json(folder, "out_of_scale_case118_headline"), _json(folder, "edge_scale_case300_from_case_illinois200")
    if small:
        studies.append(("Train on 14, 30, 39 buses, test on 118", small,
                        {"plain GCN": "Plain GCN", "scale-robust + pos.enc.": "Scale-robust GNN"}))
    if large:
        studies.append(("Train on up to 200 buses, test on 300", large, {"scale-robust": "Scale-robust GNN"}))

    first = _json(folder, "gnn_transfer_case39")
    models = res is not None
    plan = [("fig2_accuracy", models, lambda: accuracy(res, base)),
            ("fig3_optimality_gap", models, lambda: optimality_gap(res)),
            ("fig4_violation_rate", models, lambda: violation_rate(res)),
            ("fig5_speed_accuracy", models, lambda: speed_accuracy(res)),
            ("fig8_n1_security", n1 is not None, lambda: n1_security(n1)),
            ("fig9_security_ladder", bool(ladders), lambda: security_ladder(ladders)),
            ("fig10_mlsc", learned is not None, lambda: learned_security(learned)),
            ("fig13_gnn", first is not None, lambda: small_network(first)),
            ("fig14_scale", bool(studies), lambda: voltage_transfer(studies))]
    for name, ready, draw in plan:
        if not ready:
            print(f"[paper-figs] {name}: skipped, its result files are not in {folder}")
            continue
        fig = draw()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=200)
        plt.close(fig)
        print(f"[paper-figs] {name}")


if __name__ == "__main__":
    main()
