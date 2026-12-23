#!/usr/bin/env python
"""Step 11 -- second large target (case300) and an edge-conditioned GNN.

Extends the out-of-scale study of script 10 in two ways:

1. A second, larger target. Train only on {case14, case30, case39} and test
   zero-shot on the IEEE 300-bus system, about 8 times the largest training grid.
   The 300-bus AC-OPF needs a wider 0.90-1.10 voltage band for feasibility (see
   opfml/grids._LIMIT_RELAXATIONS), so the training grids are solved again with the
   SAME band (the wide-band datasets). December 2026, in 0.001 pu: the scale-robust
   GNN does not beat the role mean (30.5 +/- 2.4 for one model, 28.9 for the average
   of five, role mean 26.5). With case118 and case_illinois200 added to the training
   grids it is slightly better (26.1 +/- 0.4 and 25.6 against 26.6). The rules that
   use the generator voltages (opfml/voltage_baselines.py) are better in both cases.

2. An edge-conditioned model (opfml/gnn2.build_edge_model) that aggregates over
   both a susceptance-weighted (A_phys) and a resistance-weighted (A_res)
   operator (LinDistFlow says dV ~ rP + xQ, so the resistance may help) with an
   optional per-operator attention gate. It is no better on case300 with the three
   small training grids: 30.8 +/- 1.3 with attention and 31.1 +/- 1.4 without for one
   model, 28.8 and 28.3 for the average of five.

    python scripts/11_edge_scale.py --test case300 \
        --train case14 case30 case39 --seeds 5

Reads the wide-band cases that 12_source_selection.py solves and keeps in
data_wideband. Others can be made with 01_generate_data.py --grid <grid> --wide_band
and read with --data 'data/{grid}_wb.parquet'.
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np

from opfml.datagen import load_table
from opfml.gnn import GridGraph, fit_scaler, apply_scaler
from opfml.gnn2 import (build_scale_model, build_edge_model,
                        slack_hops, role_means, role_prior)
from opfml.utils import save_json
from opfml.voltage_baselines import reference_errors


def _load(grid, n, tmpl, use_vg=True):
    df = load_table(tmpl.format(grid=grid))
    if len(df) < n:
        raise SystemExit(f"{grid}: {n} cases needed, {len(df)} in the dataset. Solve more, or lower "
                         "--ntrain and --ntest.")
    df = df.head(n)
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
    return {"mean": round(float(maes.mean()), 2), "std": round(float(maes.std()), 2),
            "ensemble": round(float(ens), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["case14", "case30", "case39"])
    ap.add_argument("--test", default="case300")
    ap.add_argument("--data", default="data_wideband/{grid}.parquet")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--ntrain", type=int, default=180)
    ap.add_argument("--ntest", type=int, default=200)
    ap.add_argument("--only_scale_robust", action="store_true", help="skip the two edge models")
    ap.add_argument("--no_vg", action="store_true", help="hide the generator voltages from the network")
    args = ap.parse_args()
    seeds = list(range(args.seeds))

    trains = [_load(x, args.ntrain, args.data, not args.no_vg) for x in args.train]
    test = _load(args.test, args.ntest, args.data, not args.no_vg)
    refs = reference_errors(*_load(args.test, args.ntest, args.data),      # these always see Vg
                            role_means([(g, Y) for g, F, Y in trains]))
    print(f"[edge] {'+'.join(args.train)} -> {args.test} | no training (mpu): "
          + "  ".join(f"{k} {1000 * v:.1f}" for k, v in refs.items()))

    models = {
        "scale-robust": (lambda: build_scale_model(in_feat=8, layers=4), ["A_phys"], False),
        "edge r+x + attention": (lambda: build_edge_model(in_feat=8, layers=4, n_ops=2, attn=True),
                                 ["A_phys", "A_res"], True),
        "edge r+x, no attention": (lambda: build_edge_model(in_feat=8, layers=4, n_ops=2, attn=False),
                                   ["A_phys", "A_res"], True),
    }
    rows = {}
    for name, (make, ops, multiop) in models.items():
        if args.only_scale_robust and name != "scale-robust":
            continue
        rows[name] = _run(name, make, trains, test, ops, seeds, args.epochs, multiop)
    save_json({"train": args.train, "test": args.test, "seeds": args.seeds, "uses_vg": not args.no_vg,
               "cases": {"train_per_grid": args.ntrain, "test": args.ntest}, "epochs": args.epochs,
               "references": {k: round(1000 * v, 2) for k, v in refs.items()}, "rows": rows},
              f"edge_scale_{args.test}_from_{args.train[-1]}{'_no_vg' if args.no_vg else ''}")


if __name__ == "__main__":
    main()
