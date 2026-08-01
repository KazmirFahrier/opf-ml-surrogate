#!/usr/bin/env python
"""Step 9 -- GNN voltage surrogate: in-grid accuracy and cross-topology transfer.

Trains a graph neural network (opfml/gnn.py) to predict optimal bus voltages
from per-bus features + the network graph. Reports (1) in-grid accuracy on a
held-out split of a large grid and (2) zero-shot transfer to an unseen grid,
each versus a per-bus-role mean baseline.

    python scripts/09_gnn_transfer.py --ingrid case118 \
        --train case14 case30 case118 --test case39

Requires datasets from 01_generate_data.py (rows carry vm_* and pg_/vg_*).
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np

from opfml.datagen import load_table
from opfml.gnn import GridGraph, build_model, fit_scaler, apply_scaler


def _load(grid, n, data_tmpl):
    df = load_table(data_tmpl.format(grid=grid)).head(n)
    g = GridGraph(grid)
    F = [g.features(df.iloc[i]) for i in range(len(df))]
    Y = [g.target(df.iloc[i]) for i in range(len(df))]
    return g, F, Y


def _baseline(train_pairs, g_te, Y_te):
    roles = {"s": [], "g": [], "l": []}
    for g, Y in train_pairs:
        for y in Y:
            for b in range(len(g.buses)):
                r = "s" if g.is_slack[b] else ("g" if g.is_gen[b] else "l")
                roles[r].append(y[b])
    rm = {k: float(np.mean(v)) for k, v in roles.items() if v}
    e = []
    for y in Y_te:
        yb = np.array([rm["s"] if g_te.is_slack[b] else (rm["g"] if g_te.is_gen[b] else rm["l"])
                       for b in range(len(g_te.buses))])
        e.append(np.abs(yb - y).mean())
    return float(np.mean(e))


def _train_eval(train_sets, test_set, epochs, adj="A_phys"):
    import torch
    torch.manual_seed(0); np.random.seed(0)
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
    return float(np.mean(e)), _baseline([(g, Y) for g, F, Y in train_sets], g_te, Y_te)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ingrid", default="case118")
    ap.add_argument("--train", nargs="+", default=["case14", "case30", "case118"])
    ap.add_argument("--test", default="case39")
    ap.add_argument("--data", default="data/{grid}_raw.parquet")
    ap.add_argument("--epochs", type=int, default=110)
    args = ap.parse_args()

    g, F, Y = _load(args.ingrid, 400, args.data)
    idx = np.arange(len(F)); np.random.default_rng(0).shuffle(idx)
    tr, te = idx[:int(0.75 * len(idx))], idx[int(0.75 * len(idx)):]
    ig_g, ig_b = _train_eval([(g, [F[i] for i in tr], [Y[i] for i in tr])],
                             (g, [F[i] for i in te], [Y[i] for i in te]), args.epochs)
    print(f"[gnn] in-grid {args.ingrid}: GNN {1000*ig_g:.1f} mV-pu  vs baseline {1000*ig_b:.1f}  "
          f"({100*(1-ig_g/ig_b):.0f}% better)")

    trains = [_load(x, 180, args.data) for x in args.train]
    test = _load(args.test, 150, args.data)
    ep = max(70, args.epochs // 2)
    pl, base = _train_eval(trains, test, ep, adj="A_norm")     # plain topology GCN
    ph, _ = _train_eval(trains, test, ep, adj="A_phys")        # physics (susceptance) GCN
    print(f"[gnn] transfer ->{args.test}: plain GCN {1000*pl:.1f}  physics GCN {1000*ph:.1f}  "
          f"baseline {1000*base:.1f} mV-pu  "
          f"(physics {'beats' if ph < base else 'below'} baseline)")


if __name__ == "__main__":
    main()
