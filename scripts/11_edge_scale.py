#!/usr/bin/env python
"""Step 11 -- second large target (case300) and an edge-conditioned GNN.

Extends the out-of-scale study of script 10 in two ways:

1. A second, much larger target. Train only on {case14, case30, case39} and test
   zero-shot on the IEEE 300-bus system (8x the 39-bus training ceiling; a
   stressed, heterogeneous grid). The 300-bus AC-OPF needs a wider 0.90-1.10
   voltage band for feasibility (see opfml/grids._LIMIT_RELAXATIONS); to isolate
   *scale* from *regime* we regenerate the small training grids at the SAME band
   (pass --data pointing at wide-band datasets). Finding: the scale-robust GNN
   cuts naive-GNN error by a third but does NOT beat the strong role-mean
   baseline -- the residual frontier.

2. An edge-conditioned model (opfml/gnn2.build_edge_model) that aggregates over
   both a susceptance-weighted (A_phys) and a resistance-weighted (A_res)
   operator (LinDistFlow says dV ~ rP + xQ, so voltage needs an r-channel too)
   with an optional per-operator attention gate. Finding: it does not improve
   on the single-operator scale-robust model, on either case118 or case300 --
   evidence that the barrier is data scale/diversity, not model capacity.

    python scripts/11_edge_scale.py --test case300 \
        --train case14 case30 case39 --data data/{grid}_wb.parquet --seeds 5

Requires wide-band datasets: 01_generate_data.py --grid <grid> --wide_band.
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np

from opfml.datagen import load_table
from opfml.gnn import GridGraph, fit_scaler, apply_scaler
from opfml.gnn2 import (build_scale_model, build_edge_model,
                        slack_hops, role_means, role_prior)
from opfml.voltage_baselines import reference_errors


def _load(grid, n, tmpl, use_vg=True):
    df = load_table(tmpl.format(grid=grid)).head(n)
    g = GridGraph(grid)
    F = [g.features(df.iloc[i], use_vg) for i in range(len(df))]
    Y = [g.target(df.iloc[i]) for i in range(len(df))]
    return g, F, Y


def _prep(trains, test, ops):
    import torch
    mean, std = fit_scaler([f for g, F, Y in trains for f in F])
    rm = role_means([(g, Y) for g, F, Y in trains])

    def pack(g, F, Y):
        pr = role_prior(g, rm)                                  # residual-over-baseline
        h = slack_hops(g)[:, None]                             # positional encoding
        Xs = [np.concatenate([apply_scaler(X, mean, std), pr[:, None], h], 1).astype(np.float32) for X in F]
        As = [torch.tensor(getattr(g, o)) for o in ops]
        return As, torch.tensor(np.stack(Xs)), torch.tensor(np.stack(Y)), torch.tensor(pr)
    return [pack(g, F, Y) for g, F, Y in trains], pack(*test), rm


def _train_pred(make_model, tr, te, epochs, seed, multiop):
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    m = make_model(); opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-5)
    lf = torch.nn.MSELoss()
    for _ in range(epochs):
        m.train(); opt.zero_grad(); loss = 0.0
        for As, Xb, tgt, prt in tr:
            pred = m(Xb, As) if multiop else m(Xb, As[0])
            loss = loss + lf(pred, tgt - prt)
        loss.backward(); opt.step()
    As, Xb, tgt, prt = te; m.eval()
    with torch.no_grad():
        out = (m(Xb, As) if multiop else m(Xb, As[0])).numpy()
    return out + prt.numpy()


def _mae(pred, te):
    As, Xb, tgt, prt = te
    return float(np.abs(pred - tgt.numpy()).mean())


def _run(label, mk, trains, test, ops, seeds, epochs, multiop):
    tr, te, rm = _prep(trains, test, ops)
    preds = [_train_pred(mk, tr, te, epochs, s, multiop) for s in seeds]
    maes = np.array([1000 * _mae(p, te) for p in preds])
    ens = 1000 * _mae(np.mean(preds, 0), te)
    print(f"  {label:26s} {maes.mean():5.1f} +/- {maes.std():4.1f}   ensemble {ens:5.1f}")
    return ens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["case14", "case30", "case39"])
    ap.add_argument("--test", default="case300")
    ap.add_argument("--data", default="data/{grid}_wb.parquet")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--ntrain", type=int, default=180)
    ap.add_argument("--ntest", type=int, default=200)
    ap.add_argument("--no_vg", action="store_true", help="hide the generator voltages from the network")
    args = ap.parse_args()
    seeds = list(range(args.seeds))

    trains = [_load(x, args.ntrain, args.data, not args.no_vg) for x in args.train]
    test = _load(args.test, args.ntest, args.data, not args.no_vg)
    refs = reference_errors(*_load(args.test, args.ntest, args.data),      # these always see Vg
                            role_means([(g, Y) for g, F, Y in trains]))
    print(f"[edge] {'+'.join(args.train)} -> {args.test} | no training (mpu): "
          + "  ".join(f"{k} {1000 * v:.1f}" for k, v in refs.items()))

    _run("scale-robust +pe (x only)", lambda: build_scale_model(in_feat=8, layers=4),
         trains, test, ["A_phys"], seeds, args.epochs, multiop=False)
    _run("edge r+x + attention", lambda: build_edge_model(in_feat=8, layers=4, n_ops=2, attn=True),
         trains, test, ["A_phys", "A_res"], seeds, args.epochs, multiop=True)
    _run("edge r+x, no attention", lambda: build_edge_model(in_feat=8, layers=4, n_ops=2, attn=False),
         trains, test, ["A_phys", "A_res"], seeds, args.epochs, multiop=True)


if __name__ == "__main__":
    main()
