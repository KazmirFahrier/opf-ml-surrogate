#!/usr/bin/env python
"""Step 9 -- GNN voltage surrogate: in-grid accuracy and cross-topology transfer.

Trains a graph neural network (opfml/gnn.py) to predict optimal bus voltages
from per-bus features + the network graph. Reports (1) in-grid accuracy on a
held-out split of a large grid and (2) zero-shot transfer to an unseen grid.

The network receives the optimal generator voltages Vg as an input. It is compared
with three training-free rules (opfml/voltage_baselines.py): the per-role mean, which
ignores Vg, and two rules that use it. ``--no_vg`` hides Vg from the network. Every
network is trained ``--seeds`` times, because one run can differ a lot from the next.

    python scripts/09_gnn_transfer.py --ingrid case118 \
        --train case14 case30 case118 --test case39

Writes gnn_transfer_<test>.json, with _no_vg if Vg is hidden, and with _custom if any
other setting (seeds, epochs, grids, data) differs from its default.

Requires datasets from 01_generate_data.py (rows carry vm_* and pg_/vg_*).
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np

from opfml.datagen import load_table
from opfml.gnn import GridGraph, build_model, fit_scaler, apply_scaler
from opfml.gnn2 import role_means
from opfml.utils import save_json
from opfml.voltage_baselines import reference_errors


def _load(grid, n, data_tmpl, use_vg=True):
    df = load_table(data_tmpl.format(grid=grid)).head(n)
    g = GridGraph(grid)
    F = [g.features(df.iloc[i], use_vg) for i in range(len(df))]
    Y = [g.target(df.iloc[i]) for i in range(len(df))]
    return g, F, Y


def _references(train_sets, grid, cases, n, data_tmpl):
    """Errors in mpu of the training-free rules. They always see Vg."""
    g, F, Y = _load(grid, n, data_tmpl)
    F, Y = ([a[i] for i in cases] for a in (F, Y))
    r = reference_errors(g, F, Y, role_means([(tg, tY) for tg, _, tY in train_sets]))
    return {k: 1000 * v for k, v in r.items()}


def _pm(r):
    return f"{r['mean']:.1f} +/- {r['std']:.1f}"


def _show(refs):
    return "  ".join(f"{k} {v:.1f}" for k, v in refs.items())


def _train_eval(train_sets, test_set, epochs, seed, adj="A_phys"):
    """Mean absolute voltage error (mpu) on the test set after one training."""
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    mean, std = fit_scaler([f for g, F, Y in train_sets for f in F])

    def pack(g, F, Y):
        A = torch.tensor(getattr(g, adj))       # A_norm (topology) or A_phys (susceptance)
        return [(torch.tensor(apply_scaler(X, mean, std)), A, torch.tensor(y)) for X, y in zip(F, Y)]
    items = [it for g, F, Y in train_sets for it in pack(g, F, Y)]
    g_te, F_te, Y_te = test_set
    tests = pack(g_te, F_te, Y_te)
    model = build_model(); opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    lf = torch.nn.MSELoss()
    for _ in range(epochs):
        model.train(); np.random.shuffle(items)
        for X, A, y in items:
            opt.zero_grad(); lf(model(X, A), y).backward(); opt.step()
    model.eval(); e = []
    with torch.no_grad():
        for X, A, y in tests:
            e.append(np.abs(model(X, A).numpy() - y.numpy()).mean())
    return 1000 * float(np.mean(e))


def _over_seeds(seeds, *args, **kwargs):
    runs = [_train_eval(*args, seed=s, **kwargs) for s in range(seeds)]
    return {"mean": float(np.mean(runs)), "std": float(np.std(runs)), "runs": runs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ingrid", default="case118")
    ap.add_argument("--train", nargs="+", default=["case14", "case30", "case118"])
    ap.add_argument("--test", default="case39")
    ap.add_argument("--data", default="data/{grid}_raw.parquet")
    ap.add_argument("--epochs", type=int, default=110)
    ap.add_argument("--seeds", type=int, default=5, help="trainings per network")
    ap.add_argument("--no_vg", action="store_true", help="hide the generator voltages from the network")
    args = ap.parse_args()
    use_vg = not args.no_vg
    # Settings that are not part of the file name. Other values get their own file, so
    # that they do not replace the published run.
    custom = any(v != ap.get_default(k) for k, v in vars(args).items() if k not in {"test", "no_vg"})

    g, F, Y = _load(args.ingrid, 400, args.data, use_vg)
    idx = np.arange(len(F)); np.random.default_rng(0).shuffle(idx)
    tr, te = idx[:int(0.75 * len(idx))], idx[int(0.75 * len(idx)):]
    train_part = [(g, [F[i] for i in tr], [Y[i] for i in tr])]
    ig_g = _over_seeds(args.seeds, train_part, (g, [F[i] for i in te], [Y[i] for i in te]), args.epochs)
    # On its own grid the average voltage of every bus is the reference to beat.
    bus_mean = np.mean([Y[i] for i in tr], axis=0)
    ig_m = float(np.mean([np.abs(bus_mean - Y[i]).mean() for i in te]))
    ig_refs = {"bus_mean": 1000 * ig_m, **_references(train_part, args.ingrid, te, 400, args.data)}
    print(f"[gnn] in-grid {args.ingrid} (mpu): GNN {_pm(ig_g)} | " + _show(ig_refs))

    trains = [_load(x, 180, args.data, use_vg) for x in args.train]
    test = _load(args.test, 150, args.data, use_vg)
    ep = max(70, args.epochs // 2)
    pl = _over_seeds(args.seeds, trains, test, ep, adj="A_norm")     # plain topology GCN
    ph = _over_seeds(args.seeds, trains, test, ep, adj="A_phys")     # physics (susceptance) GCN
    refs = _references(trains, args.test, range(len(test[2])), 150, args.data)
    print(f"[gnn] transfer ->{args.test} (mpu): plain GCN {_pm(pl)}  physics GCN {_pm(ph)} | "
          + _show(refs))
    save_json({"uses_vg": use_vg, "seeds": args.seeds,
               "in_grid": {"grid": args.ingrid, "gnn": ig_g, "references": ig_refs},
               "transfer": {"train": args.train, "test": args.test, "plain_gcn": pl,
                            "physics_gcn": ph, "references": refs}},
              f"gnn_transfer_{args.test}{'' if use_vg else '_no_vg'}{'_custom' if custom else ''}")


if __name__ == "__main__":
    main()
