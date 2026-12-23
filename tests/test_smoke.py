"""Smoke test of the pipeline, and checks of the physics the results rest on.

Runs the full pipeline (grid -> sample -> OPF -> split -> train -> physics
eval) on ~40 samples of case9. The other tests compare the security code and the
limit checks with direct calculations on small cases. Takes about a minute.

Run directly:   python tests/test_smoke.py
Run with pytest: pytest -q
"""
import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import numpy as np

from opfml.grids import load_grid, grid_summary
from opfml.sampling import sample_loads
from opfml.datagen import generate_dataset
from opfml.dataset import build_splits
from opfml.train import train_model
from opfml.evaluate import evaluate_bundle
from opfml.train import save_bundle, load_bundle


def _skip(reason):
    """Mark the running test as skipped, under pytest and in the runner below."""
    if "PYTEST_CURRENT_TEST" in os.environ:
        import pytest
        pytest.skip(reason)
    raise unittest.SkipTest(reason)


def _tiny_cfg(tmp="artifacts_test"):
    return {
        "grid": "case9",
        "target": "gen_setpoints",
        "data": {
            "n_samples": 40, "load_scale_low": 0.9, "load_scale_high": 1.1,
            "pf_scale_jitter": 0.03, "correlated": True, "seed": 0,
            "raw_path": f"{tmp}/case9_raw.parquet",
        },
        "split": {"test_size": 0.25, "val_size": 0.25, "seed": 0},
        "models": {
            "run": ["linear"],
            "mlp": {"hidden": [32], "dropout": 0.0, "lr": 1e-2, "weight_decay": 0.0,
                    "batch_size": 16, "epochs": 5, "patience": 5, "physics_weight": 0.0},
            "random_forest": {"n_estimators": 20, "max_depth": None},
            "xgboost": {"n_estimators": 50, "max_depth": 4, "learning_rate": 0.1},
        },
        "eval": {"restore_feasibility": True, "n_timing_runs": 5},
        "paths": {"data_dir": tmp, "models_dir": f"{tmp}/models",
                  "results_dir": f"{tmp}/results", "figures_dir": f"{tmp}/figures"},
    }


def test_grid_loads():
    net = load_grid("case9")
    s = grid_summary(net)
    assert s["n_bus"] == 9 and s["n_gen"] >= 1


def test_sampling_shapes():
    net = load_grid("case14")
    rng = np.random.default_rng(0)
    scen = sample_loads(net, _tiny_cfg()["data"], rng)
    assert len(scen) == 40
    assert any(c.startswith("p_") for c in scen.columns)


def test_end_to_end():
    cfg = _tiny_cfg()
    os.makedirs(cfg["paths"]["data_dir"], exist_ok=True)
    df = generate_dataset(cfg)
    # the demand levels in the summary refer to nominal demand, whatever was solved last
    summary = json.loads(Path(cfg["data"]["raw_path"]).with_name("case9_raw_summary.json").read_text())
    level = df[[c for c in df if c.startswith("p_")]].sum(axis=1).max() / load_grid("case9").load["p_mw"].sum()
    assert abs(summary["highest_solved_demand"] - level) < 1e-3
    assert len(df) > 10, "OPF should converge on most tiny-case samples"

    split = build_splits(df, cfg["target"], cfg["split"])
    assert split.n_in > 0 and split.n_out > 0

    rec = train_model("linear", split, cfg)
    path = save_bundle("linear", rec["model"], split, cfg)
    bundle = load_bundle(path)

    row = evaluate_bundle(bundle, split, cfg, max_physics=8)
    # sanity: a linear surrogate should be finite and not absurd
    assert np.isfinite(row["mae"])
    assert np.isfinite(row["opt_gap_mean_pct"])
    print("[smoke] metrics:", {k: round(v, 3) if isinstance(v, float) else v
                                for k, v in row.items()})


def test_scale_gnn_forward():
    """opfml/gnn2: scale-robust model forward + scale-transfer feature helpers."""
    import numpy as np
    from opfml.gnn import GridGraph
    from opfml.gnn2 import build_scale_model, slack_hops, role_means, role_prior
    try:
        import torch  # noqa: F401
    except Exception:
        _skip("torch is not installed")
    g = GridGraph("case14")
    n = len(g.buses)
    # positional encoding: normalised hop-distance to slack in [0, 1]
    h = slack_hops(g)
    assert h.shape == (n,) and float(h.min()) == 0.0 and float(h.max()) <= 1.0
    # role prior broadcasts a per-role scalar to every bus
    rm = {"s": 1.05, "g": 1.02, "l": 1.0}
    assert role_prior(g, rm).shape == (n,)
    # batched forward: [B, N, F] in, [B, N] out (weights shared across nodes/grids)
    import torch
    m = build_scale_model(in_feat=8, layers=4)
    X = torch.randn(3, n, 8)
    A = torch.tensor(g.A_phys)
    out = m(X, A)
    assert tuple(out.shape) == (3, n)
    # resistance-weighted operator + edge-conditioned multi-operator model
    from opfml.gnn2 import build_edge_model
    assert g.A_res.shape == (n, n)
    me = build_edge_model(in_feat=8, layers=4, n_ops=2, attn=True)
    As = [torch.tensor(g.A_phys), torch.tensor(g.A_res)]
    oute = me(X, As)
    assert tuple(oute.shape) == (3, n)


def test_case300_loads():
    """case300 is registered and its relaxed limits make AC-OPF well-posed."""
    from opfml.grids import load_grid, grid_summary
    net = load_grid("case300")
    s = grid_summary(net)
    assert s["n_bus"] == 300
    # relaxation applied so the OPF is feasible
    assert float(net.bus["min_vm_pu"].min()) <= 0.90 + 1e-9
    assert float(net.bus["max_vm_pu"].max()) >= 1.10 - 1e-9
    # intermediate out-of-scale training grids register and relax correctly
    n200 = load_grid("case_illinois200")
    assert grid_summary(n200)["n_bus"] == 200
    assert float(n200.line["max_loading_percent"].min()) >= 1e4  # thermal cap effectively removed
    assert float(n200.gen["max_q_mvar"].max()) >= 1e4 - 1  # reactive limits widened


def test_regime_selection_helpers():
    """opfml/gnn2: regime distance + training-free grid-selection score."""
    import numpy as np
    from opfml.gnn import GridGraph
    from opfml.gnn2 import regime_distance, prior_selection_score
    ga, gb = GridGraph("case14"), GridGraph("case30")
    # synthetic per-bus voltage targets in two regimes: gb sits lower than ga
    Ya = [np.full(len(ga.buses), 1.05, np.float32) for _ in range(5)]
    Yb = [np.full(len(gb.buses), 0.98, np.float32) for _ in range(5)]
    d_far = regime_distance(ga, Ya, gb, Yb)      # different means -> large
    d_near = regime_distance(ga, Ya, ga, Ya)     # identical -> ~0
    assert d_far > d_near and d_near < 1e-6
    # a prior from a regime-matched grid scores lower (better) on the target
    score_matched = prior_selection_score(ga, Ya, ga, Ya)
    score_mismatched = prior_selection_score(gb, Yb, ga, Ya)
    assert score_matched < score_mismatched


def _dc_matrices(grid):
    import pandapower as pp
    from pandapower.pypower.makeLODF import makeLODF
    from pandapower.pypower.makePTDF import makePTDF
    net = load_grid(grid)
    pp.rundcpp(net)
    ppc = net["_ppc"]
    ptdf = makePTDF(ppc["baseMVA"], ppc["bus"], ppc["branch"])
    return net, ppc["branch"], ptdf, makeLODF(ppc["branch"], ptdf)


def test_secure_dispatch_uses_real_outages_only():
    """The secure QP plans for every outage that keeps the grid whole, and no other.

    On case39 two outages that cut off a generator have a finite LODF column made
    of rounding noise. The graph decides here, independently of the PTDF arithmetic.
    The slack the program reports must equal the overload that DC power flows of
    its dispatch show after each planned outage.
    """
    import pandapower as pp
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from opfml.contingency import islanding_lines
    from opfml.scdcopf import redispatchable_outages, solve_scdcopf

    net, branch, ptdf, lodf = _dc_matrices("case39")
    island, margin = islanding_lines(net), 0.9
    f, t = branch[:, 0].real.astype(int), branch[:, 1].real.astype(int)
    n = ptdf.shape[1]
    connected = []
    for k in range(len(branch)):
        rest = np.arange(len(branch)) != k
        graph = coo_matrix((np.ones(rest.sum()), (f[rest], t[rest])), shape=(n, n))
        if connected_components(graph, directed=False)[0] == 1:
            connected.append(k)
    assert redispatchable_outages(branch, ptdf, lodf, island) == connected

    plan = solve_scdcopf(net, island_set=island, margin=margin)
    assert plan["success"] and plan["n_contingencies"] == len(connected) == 35
    limit = margin * branch[:, 5].real                      # RATE_A
    overload = []
    for k in connected:
        table, row = (net.line, k) if k < len(net.line) else (net.trafo, k - len(net.line))
        table.at[row, "in_service"] = False
        pp.rundcpp(net)
        table.at[row, "in_service"] = True
        flow = np.r_[net.res_line["p_from_mw"], net.res_trafo["p_hv_mw"]]
        overload.append(max(0.0, (np.abs(flow) - limit).max()))
    # The program returns only the sum of its slacks. Bounding every outage by that
    # sum would let a wrong LODF sign through, so the two sums must agree.
    assert abs(sum(overload) - plan["total_slack"]) < 1e-3


def test_secure_dispatch_keeps_the_slack_generator_in_range():
    """The secure programs must respect every generator limit, the slack's too."""
    from opfml.contingency import islanding_lines
    from opfml.corrective import solve_corrective_scdcopf
    from opfml.feasibility import constraint_report, reconstruct
    from opfml.scdcopf import solve_scdcopf
    island = islanding_lines(load_grid("case39"))
    for solve in (solve_scdcopf, solve_corrective_scdcopf):
        net = load_grid("case39")
        assert solve(net, island_set=island)["success"] and reconstruct(net)
        rep = constraint_report(net)
        assert not rep["slack_p_violation"] and rep["thermal_violations"] == 0


def test_lodf_matches_a_direct_solve():
    """Flows after an outage from the LODF equal a DC power flow without the line."""
    import pandapower as pp
    from opfml.scdcopf import redispatchable_outages
    net, branch, ptdf, lodf = _dc_matrices("case30")
    before = net.res_line["p_from_mw"].to_numpy(copy=True)
    for k in [k for k in redispatchable_outages(branch, ptdf, lodf) if k < len(net.line)][::6]:
        net.line.at[k, "in_service"] = False
        pp.rundcpp(net)
        after = net.res_line["p_from_mw"].to_numpy(copy=True)
        net.line.at[k, "in_service"] = True
        others = np.arange(len(before)) != k
        predicted = before + lodf[: len(before), k].real * before[k]
        assert np.abs(predicted - after)[others].max() < 1e-6


def test_limit_check_sees_generator_limits():
    """The optimum passes the check. A reactive or slack overload does not."""
    import pandapower as pp
    from opfml.datagen import _solve_one
    from opfml.feasibility import apply_gen_setpoints, constraint_report, reconstruct
    net = load_grid("case39")
    solution = _solve_one(net)
    apply_gen_setpoints(net, solution, clip=False)
    assert reconstruct(net) and not constraint_report(net)["any_violation"]

    g = net.gen.index[0]
    net.gen.at[g, "max_q_mvar"] = net.res_gen.at[g, "q_mvar"] - 5.0
    rep = constraint_report(net)
    assert rep["reactive_violation"] and not rep["network_violation"]
    assert abs(rep["q_max_mvar"] - 5.0) < 1e-6

    net = load_grid("case39")
    apply_gen_setpoints(net, solution, clip=False)
    net.ext_grid["max_p_mw"] = net.ext_grid["max_p_mw"].clip(upper=100.0)
    pp.runpp(net)
    assert constraint_report(net)["slack_p_violation"]


def test_n1_compares_the_same_outages():
    """A model that returns the optimum must score a gap of exactly zero.

    The optimum must fail some of the drawn outages, otherwise any draw agrees.
    """
    from opfml.dataset import build_splits
    from opfml.evaluate import n1_metrics

    class Optimum:
        def predict(self, X):
            return split.y_test[:len(X)]

    cfg = _tiny_cfg()
    cfg.update(grid="case39", data={**cfg["data"], "n_samples": 12, "load_scale_low": 0.95,
                                    "load_scale_high": 1.0, "raw_path": "artifacts_test/case39.parquet"})
    split = build_splits(generate_dataset(cfg), cfg["target"], cfg["split"])
    bundle = {"name": "optimum", "model": Optimum(), "y_scaler": split.y_scaler,
              "target_cols": split.target_cols}
    r = n1_metrics(bundle, split, cfg, m_samples=2, k_contingencies=6)
    assert r["n1_n_eval"] == 2 and abs(r["n1_gap"]) < 1e-9
    assert 0 < r["n1_secure_opf"] < 1


def test_generator_flag_and_voltage_references():
    """Static generators are not generator buses, and copying Vg uses the input."""
    from opfml.gnn import GridGraph
    from opfml.voltage_baselines import copy_vg, interpolate_vg
    net, g = load_grid("case300"), GridGraph("case300")
    static_only = set(net.sgen["bus"]) - set(net.gen["bus"]) - set(net.ext_grid["bus"])
    assert static_only and not any(g.is_gen[g.idx[b]] for b in static_only)
    row = {f"vg_{i}": 1.0 + 0.001 * k for k, i in enumerate(net.gen.index)}
    X = g.features(row)
    at_gen = g.is_gen > 0
    assert (X[at_gen, 3] > 0).all() and (g.features(row, use_vg=False)[:, 3] == 0).all()
    copied = copy_vg(g, X, {"s": 1.0, "g": 1.0, "l": 0.99})
    assert np.allclose(copied[at_gen], X[at_gen, 3]) and np.allclose(copied[~at_gen & (g.is_slack == 0)], 0.99)
    filled = interpolate_vg(g, X, 1.0)
    known = [1.0, *X[at_gen, 3]]
    assert min(known) - 1e-9 <= filled.min() and filled.max() <= max(known) + 1e-9


if __name__ == "__main__":
    passed = skipped = 0
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            try:
                test()
            except unittest.SkipTest as reason:
                skipped += 1
                print("skipped ", name, f"({reason})")
            else:
                passed += 1
                print("ok ", name)
    print(f"{passed} smoke tests passed, {skipped} skipped")
