#!/usr/bin/env python
"""Step 10 -- OUT-OF-SCALE topology transfer for the GNN voltage surrogate.

Script 09 trains on 14, 30 and 118 buses and applies the network to the unseen
39-bus grid, so a larger grid is in the training set. This script studies the
harder *out-of-scale* regime: train only on small grids {case14, case30,
case39} and apply the model zero-shot to case118, 3 to 8 times the size of the
training grids. There, the plain and physics GCNs both do much worse than a per-role
mean baseline.

A larger configuration (opfml/gnn2.py) narrows that gap:
    physics aggregation
  + depth (every layer lets a bus see two hops further)
  + a global-context channel (an average over the whole grid, sent to every bus)
  + a positional encoding (normalised hop-distance to the slack)
  + a residual-over-role-prior target (predict the correction to the baseline).
In the December 2026 run a single model is on average worse than the role mean
(17.1 +/- 3.9 against 14.2, in 0.001 pu), and the average of five models is better
(12.4). The role mean ignores the generator voltages Vg that the networks receive.
Two training-free rules that use them (opfml/voltage_baselines.py) are printed as
well, and both are better than the networks. ``--no_vg`` hides Vg. Ablations
(--mode ablation) remove one ingredient at a time.

    python scripts/10_gnn_scale.py --mode headline \
        --train case14 case30 case39 --test case118 --seeds 5

Writes out_of_scale_<test>_<mode>.json, with _no_vg if Vg is hidden, and with _custom
if any other setting (seeds, epochs, case numbers, grids, data) differs from its default.

Requires datasets from 01_generate_data.py (rows carry vm_* and pg_/vg_*).
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np

from opfml.datagen import load_table
from opfml.gnn import GridGraph, build_model, fit_scaler, apply_scaler
from opfml.gnn2 import build_scale_model, slack_hops, role_means, role_prior
from opfml.utils import save_json
from opfml.voltage_baselines import reference_errors


def _load(grid, n, tmpl, use_vg=True):
    df = load_table(tmpl.format(grid=grid)).head(n)
    g = GridGraph(grid)
    F = [g.features(df.iloc[i], use_vg) for i in range(len(df))]
    Y = [g.target(df.iloc[i]) for i in range(len(df))]
    return g, F, Y


def _references(trains, test_grid, n, tmpl):
    """Errors in mpu of the training-free rules. They always see Vg."""
    r = reference_errors(*_load(test_grid, n, tmpl), role_means([(g, Y) for g, F, Y in trains]))
    return {k: round(1000 * v, 2) for k, v in r.items()}


def _prep(trains, test, adj, resid, pe):
    import torch
    mean, std = fit_scaler([f for g, F, Y in trains for f in F])
    rm = role_means([(g, Y) for g, F, Y in trains])

    def pack(g, F, Y):
        pr = role_prior(g, rm) if resid else None
        A = torch.tensor(getattr(g, adj))
        Xs = [apply_scaler(X, mean, std) for X in F]
        if resid:
            c = pr[:, None]; Xs = [np.concatenate([X, c], 1).astype(np.float32) for X in Xs]
        if pe:
            h = slack_hops(g)[:, None]; Xs = [np.concatenate([X, h], 1).astype(np.float32) for X in Xs]
        Xb = torch.tensor(np.stack(Xs)); Yb = torch.tensor(np.stack(Y))
        prt = torch.tensor(pr) if resid else None
        return A, Xb, (Yb - prt if resid else Yb), prt
    return [pack(g, F, Y) for g, F, Y in trains], pack(*test)


def _train_pred(make_model, tr, te, epochs, seed):
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    m = make_model(); opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-5)
    lf = torch.nn.MSELoss()
    for _ in range(epochs):
        m.train(); opt.zero_grad(); loss = 0.0
        for A, Xb, tgt, prt in tr:
            loss = loss + lf(m(Xb, A), tgt)
        loss.backward(); opt.step()
    A, X, tgt, prt = te; m.eval()
    with torch.no_grad():
        return m(X, A).numpy()


def _mae(out, te, resid):
    A, X, tgt, prt = te
    pred = out + (prt.numpy() if resid else 0.0)
    tru = (tgt + (prt if resid else 0)).numpy()
    return float(np.abs(pred - tru).mean())


def _run(make_model, trains, test, adj, resid, pe, epochs, seeds):
    tr, te = _prep(trains, test, adj, resid, pe)
    preds = [_train_pred(make_model, tr, te, epochs, s) for s in seeds]
    maes = np.array([1000 * _mae(p, te, resid) for p in preds])
    ens = 1000 * _mae(np.mean(preds, 0), te, resid)
    return maes, ens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["headline", "ablation", "depth"], default="headline")
    ap.add_argument("--train", nargs="+", default=["case14", "case30", "case39"])
    ap.add_argument("--test", default="case118")
    ap.add_argument("--data", default="data/{grid}_raw.parquet")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--ntrain", type=int, default=180)
    ap.add_argument("--ntest", type=int, default=150)
    ap.add_argument("--no_vg", action="store_true", help="hide the generator voltages from the network")
    args = ap.parse_args()
    seeds = list(range(args.seeds))
    # Settings that are not part of the file name. Other values get their own file, so
    # that they do not replace the published run.
    custom = any(v != ap.get_default(k) for k, v in vars(args).items() if k not in {"mode", "test", "no_vg"})

    trains = [_load(x, args.ntrain, args.data, not args.no_vg) for x in args.train]
    test = _load(args.test, args.ntest, args.data, not args.no_vg)
    refs = _references(trains, args.test, args.ntest, args.data)
    base = refs["role_mean"]
    print(f"[scale] out-of-scale {'+'.join(args.train)} -> {args.test} | no training (mpu): "
          + "  ".join(f"{k} {v:.1f}" for k, v in refs.items()))

    sg = lambda **kw: (lambda: build_scale_model(**kw))
    gcn = lambda L, inf: (lambda: build_model(in_feat=inf, layers=L))

    if args.mode == "headline":
        cfgs = [
            ("plain GCN",             gcn(3, 6), "A_norm", False, False),
            ("physics GCN",           gcn(3, 6), "A_phys", False, False),
            ("physics GCN + prior",   gcn(3, 7), "A_phys", True,  False),
            ("scale-robust GNN",      sg(in_feat=7, layers=4), "A_phys", True, False),
            ("scale-robust + pos.enc.", sg(in_feat=8, layers=4), "A_phys", True, True),
        ]
    elif args.mode == "ablation":
        F = dict(use_global=True, use_multihop=True, residual=True)
        cfgs = [
            ("full",         sg(in_feat=8, layers=4, **F), "A_phys", True,  True),
            ("- pos.enc.",   sg(in_feat=7, layers=4, **F), "A_phys", True,  False),
            ("- global",     sg(in_feat=8, layers=4, **{**F, "use_global": False}), "A_phys", True, True),
            ("- multihop",   sg(in_feat=8, layers=4, **{**F, "use_multihop": False}), "A_phys", True, True),
            ("- prior",      sg(in_feat=7, layers=4, **F), "A_phys", False, True),
            ("- physics",    sg(in_feat=8, layers=4, **F), "A_norm", True,  True),
        ]
    else:  # depth
        cfgs = [(f"physics GCN L{L}", gcn(L, 6), "A_phys", False, False) for L in (2, 3, 5, 8)]
        cfgs += [(f"scale-robust L{L}", sg(in_feat=8, layers=L), "A_phys", True, True) for L in (2, 4, 6)]

    results = {"train": args.train, "test": args.test, "seeds": args.seeds, "uses_vg": not args.no_vg, "references": refs, "rows": {}}
    for name, mk, adj, resid, pe in cfgs:
        maes, ens = _run(mk, trains, test, adj, resid, pe, args.epochs, seeds)
        results["rows"][name] = {"mean": round(float(maes.mean()), 2),
                                 "std": round(float(maes.std()), 2), "ensemble": round(float(ens), 2)}
        tag = " ".join(f"<{k}" for k, v in refs.items() if ens < v)
        print(f"  {name:24s} {maes.mean():5.1f} +/- {maes.std():4.1f}   ensemble {ens:5.1f}   {tag}")
    save_json(results, f"out_of_scale_{args.test}_{args.mode}{'_no_vg' if args.no_vg else ''}"
                       f"{'_custom' if custom else ''}")


if __name__ == "__main__":
    main()
