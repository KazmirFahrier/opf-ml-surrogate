#!/usr/bin/env python
"""Step 12 -- source-grid selection for out-of-scale transfer (regime vs scale).

CPU-only study behind the paper in paper/tmlr (which training grid transfers best).
No GPU, no external data.

It (1) generates wide-band AC-OPF data for all study grids (one voltage band,
each grid's own registered thermal and reactive limits, see
opfml/grids.load_wide_band_grid), (2) trains the scale-robust reference GNN on
each smaller grid alone and evaluates zero-shot transfer to each target on a
held-out TEST split, (3) computes the prior-transfer score on a DISJOINT PROBE
split, and (4) evaluates source selection as a procedure: the source chosen by
score vs. size vs. random, reporting transfer error and regret. ``--kmax 3`` also
trains on combinations of two and three source grids, 81 more trainings. The
training-free voltage rules of opfml/voltage_baselines.py are reported next to it.

The score needs no training of the network, but it does need solved OPF cases of
the target grid.

Usage:
    python scripts/12_source_selection.py --workers 4       # full run, one source grid at a time
    python scripts/12_source_selection.py --workers 4 --kmax 3   # and combinations of grids
    python scripts/12_source_selection.py --quick           # smoke run, minutes

Writes docs/results/selection_bestk.json. A quick run writes selection_bestk_quick.json,
whose numbers are for testing the script only, and a run with other grids, targets,
seeds or case numbers writes selection_bestk_custom.json. Finished trainings are
kept in the cache folder, so an interrupted run continues where it stopped. Empty that
folder after a change to the network, the limits or the data.
"""
from __future__ import annotations
import argparse, hashlib, itertools, json, os
from multiprocessing import get_context

import numpy as np

import _bootstrap  # noqa: F401  (adds src/ to path)
from opfml.datagen import _solve_one
from opfml.grids import load_wide_band_grid
from opfml.sampling import sample_loads, apply_scenario
from opfml.gnn import GridGraph, fit_scaler, apply_scaler
from opfml.gnn2 import build_scale_model, slack_hops, role_means, role_prior
from opfml.voltage_baselines import reference_errors

STUDY_GRIDS = ["case9", "case14", "case24", "case30", "case39", "case89pegase",
               "case118", "case_illinois200", "case300", "case1354pegase"]
BUS = {"case9": 9, "case14": 14, "case24": 24, "case30": 30, "case39": 39,
       "case89pegase": 89, "case118": 118, "case_illinois200": 200,
       "case300": 300, "case1354pegase": 1354}
TARGETS = ["case118", "case_illinois200", "case300", "case1354pegase"]
MAX_ORACLE_SETS = 21      # train every k-subset only when there are at most this many

_W: dict = {}


def _start_generation(grid):
    _W["net"] = load_wide_band_grid(grid)


def _solve(scenario):
    apply_scenario(_W["net"], scenario)
    row = _solve_one(_W["net"])
    return None if row is None else {**scenario, **row}


def generate(grid, n, pool_size, seed=0):
    """Solve AC-OPF until ``n`` scenarios converge (capped at 3n attempts)."""
    net = load_wide_band_grid(grid)
    cfg = {"n_samples": 3 * n, "load_scale_low": 0.80, "load_scale_high": 1.20,
           "pf_scale_jitter": 0.05, "correlated": True}
    scenarios = sample_loads(net, cfg, np.random.default_rng(seed)).to_dict("records")
    rows, tried = [], 0
    with get_context("spawn").Pool(pool_size, _start_generation, (grid,)) as pool:
        for row in pool.imap(_solve, scenarios):          # in order, so the pool size
            tried += 1                                    # does not change the data
            if row is not None:
                rows.append(row)
            if len(rows) == n:
                pool.terminate()
                break
    return rows, tried


def cache_grid(grid, n, cache, pool_size):
    import pandas as pd
    path = os.path.join(cache, f"{grid}.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        if len(df) >= n:
            return df.head(n)
    print(f"  [gen] {grid}: solving {n} AC-OPF scenarios ...", flush=True)
    rows, tried = generate(grid, n, pool_size)
    print(f"  [gen] {grid}: {len(rows)} solved of {tried} tried", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(cache, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def featstack(g, df, mean, std, rm):
    F = [g.features(df.iloc[i]) for i in range(len(df))]
    Y = [g.target(df.iloc[i]) for i in range(len(df))]
    pr = role_prior(g, rm); h = slack_hops(g)[:, None]
    Xs = [np.concatenate([apply_scaler(X, mean, std), pr[:, None], h], 1).astype(np.float32) for X in F]
    return np.stack(Xs), np.stack(Y), pr


def train_transfer(sources_df, target_df, seeds, epochs, ntr):
    """Train the reference GNN on the given source grids; return ensemble pred on target."""
    import torch
    torch.set_num_threads(1)                    # one core per run; runs go side by side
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


def _start_training(cache, args):
    _W.update(cache=cache, args=args, data={})


def _data(grid):
    import pandas as pd
    if grid not in _W["data"]:
        _W["data"][grid] = pd.read_csv(os.path.join(_W["cache"], f"{grid}.csv"))
    return _W["data"][grid]


def _split(n):
    """Probe half (for the score) and test half (for the transfer error)."""
    perm = np.random.default_rng(0).permutation(n)
    return perm[:n // 2], perm[n // 2:]


def _transfer(job):
    """Train on one source set and score it on one target. Returns errors in mpu."""
    target, sources = job
    a = _W["args"]
    tdf = _data(target).head(a["n_target"])
    pred, Y, rm = train_transfer({g: _data(g) for g in sources}, (target, tdf),
                                 range(a["seeds"]), a["epochs"], a["n_train"])
    probe, test = _split(len(tdf))
    prior = role_prior(GridGraph(target), rm)
    return job, {"error": 1000 * float(np.abs(pred[test] - Y[test]).mean()),
                 "score": 1000 * float(np.abs(prior - Y[probe]).mean()),
                 "prior_error": 1000 * float(np.abs(prior - Y[test]).mean())}


def references(target, sources, data, n_target, n_train):
    """Errors (mpu) of the training-free voltage rules on the target's test half. The
    role means come from all source grids together."""
    def cases(grid, rows):
        g = GridGraph(grid)
        df = data[grid]
        return g, [g.features(df.iloc[i]) for i in rows], [g.target(df.iloc[i]) for i in rows]

    rm = role_means([(g, Y) for g, _, Y in
                     (cases(s, range(min(len(data[s]), n_train))) for s in sources)])
    _, test = _split(min(len(data[target]), n_target))
    errors = reference_errors(*cases(target, test), rm)
    return {k: round(1000 * v, 2) for k, v in errors.items()}


class Runner:
    """Runs trainings side by side and remembers the finished ones on disk."""

    def __init__(self, pool, cache, settings):
        tag = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
        self.pool, self.path, self.done = pool, os.path.join(cache, f"runs_{tag}.jsonl"), {}
        if os.path.exists(self.path):
            for line in open(self.path):
                r = json.loads(line)
                self.done[(r["target"], tuple(r["sources"]))] = r

    def __call__(self, target, sets):
        """Results for several source sets of one target. Order in a set is irrelevant."""
        keys = [(target, tuple(sorted(s, key=BUS.get))) for s in sets]
        todo = sorted({k for k in keys if k not in self.done}, key=lambda k: -sum(BUS[g] for g in k[1]))
        for job, r in self.pool.imap_unordered(_transfer, todo):
            self.done[job] = {"target": job[0], "sources": list(job[1]), **r}
            with open(self.path, "a") as fh:
                fh.write(json.dumps(self.done[job]) + "\n")
            print(f"  {job[0]} <- {'+'.join(job[1])}: {r['error']:.1f} mpu", flush=True)
        return [self.done[k] for k in keys]


def study_target(target, sources, run, kmax):
    singles = dict(zip(sources, run(target, [[g] for g in sources])))
    best_single = min(r["error"] for r in singles.values())
    by_score = sorted(sources, key=lambda g: singles[g]["score"])
    by_size = sorted(sources, key=lambda g: -BUS[g])
    bestk = {}
    for k in range(1, min(kmax, len(sources)) + 1):
        subsets = [list(c) for c in itertools.combinations(sources, k)]
        enumerate_all = len(subsets) <= MAX_ORACLE_SETS
        # a random choice: the average over all subsets, or over three drawn ones
        rng = np.random.default_rng(1)
        rand = subsets if enumerate_all else [
            [str(g) for g in rng.choice(sources, k, replace=False)] for _ in range(3)]
        res = run(target, [by_score[:k], by_size[:k]] + rand)
        err = [r["error"] for r in res]
        bestk[k] = {"score": round(err[0], 2), "size": round(err[1], 2),
                    "random": round(float(np.mean(err[2:])), 2),
                    # best k-subset; null when there are too many to train them all
                    "oracle": round(min(err[2:]), 2) if enumerate_all else None,
                    "regret_score": round(err[0] - best_single, 2),
                    "regret_size": round(err[1] - best_single, 2),
                    "score_set": by_score[:k], "size_set": by_size[:k]}
        print(f"  [{target}] k={k}: {bestk[k]}", flush=True)
    return {"n_sources": len(sources), "best_single": round(best_single, 2),
            "single_source_error": {g: round(r["error"], 2) for g, r in singles.items()},
            "single_source_score": {g: round(r["score"], 2) for g, r in singles.items()},
            "single_source_prior_error": {g: round(r["prior_error"], 2) for g, r in singles.items()},
            "bestk": bestk}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data_wideband")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-train", type=int, default=180)
    ap.add_argument("--n-target", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--kmax", type=int, default=1, help="largest number of source grids trained on together")
    ap.add_argument("--workers", type=int, default=1, help="solves and trainings run side by side")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--grids", nargs="+", default=STUDY_GRIDS, help="override the study grid list")
    ap.add_argument("--targets", nargs="+", default=TARGETS, help="override the target list")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.n_train, args.n_target, args.epochs = 2, 40, 40, 30

    n = max(args.n_train, args.n_target)
    data = {g: cache_grid(g, n, args.cache, args.workers) for g in args.grids}
    settings = {"seeds": args.seeds, "n_train": args.n_train, "n_target": args.n_target,
                "epochs": args.epochs}
    out = {"config": {**settings, "kmax": args.kmax, "quick": args.quick, "grids": args.grids},
           "regime": {g: dict(zip(("vm_mean", "vm_std"), np.round(regime_stats(df), 4).tolist()))
                      for g, df in data.items()},
           "targets": {}}

    with get_context("spawn").Pool(args.workers, _start_training, (args.cache, settings)) as pool:
        run = Runner(pool, args.cache, settings)
        for target in args.targets:
            sources = [g for g in args.grids if BUS[g] < BUS[target]]     # smaller grids only
            out["targets"][target] = {
                "references": references(target, sources, data, args.n_target, args.n_train),
                **study_target(target, sources, run, args.kmax)}

    defaults = {k: ap.get_default(k) for k in ("seeds", "n_train", "n_target", "epochs", "grids", "targets")}
    custom = any(getattr(args, k) != v for k, v in defaults.items())
    path = f"docs/results/selection_bestk{'_quick' if args.quick else '_custom' if custom else ''}.json"
    os.makedirs("docs/results", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
