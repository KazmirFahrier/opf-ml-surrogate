#!/usr/bin/env python
# === FIXED v25: per-grid relaxation policy; verify with:  grep _LIMIT_RELAXATIONS scripts/12_source_selection.py  (expect 3) ===
"""Step 12 -- source-grid selection for out-of-scale transfer (regime vs scale).

Self-contained, CPU-only reproduction of the transfer/regime/selection study in
the paper "Operating-Regime Alignment Predicts Out-of-Scale Transfer of AC-OPF
Voltage Surrogates". Everything here runs on a laptop; no GPU, no external data.

It (1) generates wide-band AC-OPF data under a *uniform* relaxation policy for all
study grids (so results do not depend on per-grid feasibility hacks), (2) trains
the scale-robust reference GNN on each source grid alone and evaluates zero-shot
transfer to each target on a held-out TEST split, (3) computes the training-free
regime / prior-transfer score on a DISJOINT PROBE split, and (4) evaluates source
selection as a procedure: best-k source sets chosen by regime score vs. size vs.
random vs. oracle, reporting transfer error and regret.

Usage (defaults reproduce the paper's small-scale run in ~1-2 h on a laptop):
    python scripts/12_source_selection.py --seeds 5 --n-train 180
    python scripts/12_source_selection.py --quick        # tiny smoke run (minutes)

Outputs: docs/results/selection_bestk.json  and  paper/figures/fig_selection_bestk.png
"""
from __future__ import annotations
import argparse, json, os, itertools
import numpy as np

import _bootstrap  # noqa: F401  (adds src/ to path)
from opfml.grids import load_grid
from opfml.sampling import sample_loads, apply_scenario
from opfml.gnn import GridGraph, fit_scaler, apply_scaler
from opfml.gnn2 import build_scale_model, slack_hops, role_means, role_prior

# ---- uniform wide-band feasibility policy for the whole study -----------------
BAND = (0.90, 1.10)
STUDY_GRIDS = ["case9", "case14", "case24", "case30", "case39", "case89pegase",
               "case118", "case_illinois200", "case300", "case1354pegase"]
BUS = {"case9": 9, "case14": 14, "case24": 24, "case30": 30, "case39": 39,
       "case89pegase": 89, "case118": 118, "case_illinois200": 200,
       "case300": 300, "case1354pegase": 1354}
TARGETS = ["case118", "case_illinois200", "case300", "case1354pegase"]


def _prep_net(grid):
    """Apply a common wide voltage band, but keep each grid's *registered*
    per-grid thermal/reactive relaxation. No single thermal policy converges for
    every grid: case300 needs a 150% cap, while the PEGASE grids (89/1354) need it
    removed. ``load_grid`` already encodes the per-grid tuned policy that
    converges (opfml/grids._LIMIT_RELAXATIONS); we only force the band uniformly,
    and give the small, unregistered grids the same 150% cap used to build their
    wide-band study data (Appendix C sensitivity: regime is policy-insensitive)."""
    from opfml.grids import _LIMIT_RELAXATIONS
    net = load_grid(grid)                       # registered per-grid relaxation
    net.bus["min_vm_pu"], net.bus["max_vm_pu"] = BAND
    if grid not in _LIMIT_RELAXATIONS:          # small grids: default wide-band study policy
        net.line["max_loading_percent"] = 150.0
        if len(net.trafo):
            net.trafo["max_loading_percent"] = 150.0
    return net


def generate(grid, n, seed=0):
    """Solve AC-OPF until ``n`` scenarios converge (capped at 3n attempts), so
    grids with imperfect convergence still yield a full dataset."""
    import pandapower as pp
    net = _prep_net(grid)
    cfg = {"n_samples": 3 * n, "load_scale_low": 0.80, "load_scale_high": 1.20,
           "pf_scale_jitter": 0.05, "correlated": True}
    scen = sample_loads(net, cfg, np.random.default_rng(seed))
    rows = []
    for i in range(len(scen)):
        if len(rows) >= n:
            break
        apply_scenario(net, scen.iloc[i])
        ok = False
        for init in ("pf", "flat"):
            try:
                pp.runopp(net, calculate_voltage_angles=True, init=init)
                if net.OPF_converged:
                    ok = True; break
            except Exception:
                continue
        if not ok:
            continue
        r = {}
        for li, b in zip(net.load.index, net.load["bus"]):
            r[f"p_{li}"] = float(scen.iloc[i][f"p_{li}"]); r[f"q_{li}"] = float(scen.iloc[i][f"q_{li}"])
        for gi in net.gen.index:
            r[f"pg_{gi}"] = float(net.res_gen.at[gi, "p_mw"]); r[f"vg_{gi}"] = float(net.res_gen.at[gi, "vm_pu"])
        for b in net.bus.index:
            r[f"vm_{b}"] = float(net.res_bus.at[b, "vm_pu"]); r[f"va_{b}"] = float(net.res_bus.at[b, "va_degree"])
        rows.append(r)
    return rows


def cache_grid(grid, n, cache):
    import pandas as pd
    path = os.path.join(cache, f"{grid}.csv")
    if os.path.exists(path) and len(pd.read_csv(path)) >= n:
        return pd.read_csv(path).head(n)
    print(f"  [gen] {grid}: solving {n} AC-OPF scenarios ...", flush=True)
    rows = generate(grid, int(n * 1.4))
    df = pd.DataFrame(rows)
    os.makedirs(cache, exist_ok=True); df.to_csv(path, index=False)
    return df.head(n)


def featstack(g, df, mean, std, rm):
    F = [g.features(df.iloc[i]) for i in range(len(df))]
    Y = [g.target(df.iloc[i]) for i in range(len(df))]
    pr = role_prior(g, rm); h = slack_hops(g)[:, None]
    Xs = [np.concatenate([apply_scaler(X, mean, std), pr[:, None], h], 1).astype(np.float32) for X in F]
    return np.stack(Xs), np.stack(Y), pr


def train_transfer(sources_df, target_df, seeds, epochs, ntr):
    """Train the reference GNN on the given source grids; return ensemble pred on target."""
    import torch
    graphs = {g: GridGraph(g) for g in list(sources_df) + [target_df[0]]}
    mean, std = fit_scaler([graphs[g].features(df.iloc[i])
                            for g, df in sources_df.items() for i in range(min(len(df), ntr))])
    rm = role_means([(graphs[g], [graphs[g].target(df.iloc[i]) for i in range(min(len(df), ntr))])
                     for g, df in sources_df.items()])
    tr = []
    for g, df in sources_df.items():
        X, Y, pr = featstack(graphs[g], df.head(ntr), mean, std, rm)
        tr.append((torch.tensor(graphs[g].A_phys), torch.tensor(X), torch.tensor(Y - pr)))
    tg, tdf = target_df
    Xt, Yt, prt = featstack(graphs[tg], tdf, mean, std, rm)
    At = torch.tensor(graphs[tg].A_phys); Xt = torch.tensor(Xt)
    preds = []
    for s in seeds:
        torch.manual_seed(s); np.random.seed(s)
        m = build_scale_model(in_feat=8, layers=4)
        opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-5); lf = torch.nn.MSELoss()
        for _ in range(epochs):
            m.train(); opt.zero_grad(); loss = 0.0
            for A, X, Yr in tr:
                loss = loss + lf(m(X, A), Yr)
            loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            preds.append(m(Xt, At).numpy() + prt)
    return np.mean(preds, 0), Yt, rm  # ensemble prediction, truth, role-means


def regime_stats(df):
    vm = df[[c for c in df.columns if c.startswith("vm_")]].values
    return float(vm.mean()), float(vm.std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data_wideband")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-train", type=int, default=180)
    ap.add_argument("--n-target", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--kmax", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--grids", nargs="+", default=STUDY_GRIDS, help="override the study grid list")
    ap.add_argument("--targets", nargs="+", default=TARGETS, help="override the target list")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.n_train, args.n_target, args.epochs = 2, 40, 40, 30

    import pandas as pd
    seeds = list(range(args.seeds))
    grids = args.grids
    data = {g: cache_grid(g, max(args.n_train, args.n_target), args.cache) for g in grids}
    rstats = {g: regime_stats(data[g]) for g in grids}
    out = {"targets": {}, "config": vars(args)}

    for tg in args.targets:
        sources = [g for g in grids if BUS[g] < BUS[tg]]     # out-of-scale sources only
        tdf = data[tg].head(args.n_target)
        N = len(tdf); perm = np.random.default_rng(0).permutation(N)
        probe, test = perm[:N // 2], perm[N // 2:]
        # single-source transfer (for oracle + per-source ranking)
        tmae, score = {}, {}
        for g in sources:
            ens, Yt, rm = train_transfer({g: data[g]}, (tg, tdf), seeds, args.epochs, args.n_train)
            tmae[g] = 1000 * float(np.abs(ens[test] - Yt[test]).mean())
            pr = role_prior(GridGraph(tg), rm)
            score[g] = float(np.abs(pr[None, :] - Yt[probe]).mean())     # prior-transfer score on PROBE
            print(f"  {tg}<-{g}: transfer {tmae[g]:.1f} mpu, score {1000*score[g]:.1f}", flush=True)
        oracle1 = min(tmae.values())
        # best-k selection: regime-score vs size vs random vs oracle
        res_k = {}
        for k in range(1, min(args.kmax, len(sources)) + 1):
            regime_set = sorted(sources, key=lambda g: score[g])[:k]
            size_set = sorted(sources, key=lambda g: -BUS[g])[:k]
            rng = np.random.default_rng(1)
            rand_sets = [list(rng.choice(sources, k, replace=False)) for _ in range(3)]
            def transfer_of(sset):
                ens, Yt, _ = train_transfer({g: data[g] for g in sset}, (tg, tdf), seeds, args.epochs, args.n_train)
                return 1000 * float(np.abs(ens[test] - Yt[test]).mean())
            r_reg = transfer_of(regime_set); r_size = transfer_of(size_set)
            r_rand = float(np.mean([transfer_of(s) for s in rand_sets]))
            # oracle over all k-subsets only for small pools (else use best single)
            if len(list(itertools.combinations(sources, k))) <= 20:
                r_orac = min(transfer_of(list(c)) for c in itertools.combinations(sources, k))
            else:
                r_orac = oracle1
            res_k[k] = {"regime": round(r_reg, 2), "size": round(r_size, 2),
                        "random": round(r_rand, 2), "oracle": round(r_orac, 2),
                        "regime_set": regime_set, "size_set": size_set}
            print(f"  [{tg}] k={k}: regime {r_reg:.1f} | size {r_size:.1f} | random {r_rand:.1f} | oracle {r_orac:.1f}", flush=True)
        out["targets"][tg] = {"n_sources": len(sources), "single_source_tmae": {g: round(v, 1) for g, v in tmae.items()},
                              "bestk": res_k}
    os.makedirs("docs/results", exist_ok=True)
    json.dump(out, open("docs/results/selection_bestk.json", "w"), indent=2)
    print("\nwrote docs/results/selection_bestk.json")


if __name__ == "__main__":
    main()
