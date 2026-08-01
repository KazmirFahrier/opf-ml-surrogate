"""End-to-end smoke test on a tiny dataset.

Runs the full pipeline (grid -> sample -> OPF -> split -> train -> physics
eval) on ~40 samples of case9 so CI finishes in seconds. Any structural
breakage in the pipeline fails here.

Run directly:   python tests/test_smoke.py
Run with pytest: pytest -q
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import numpy as np

from opfml.grids import load_grid, grid_summary
from opfml.sampling import sample_loads
from opfml.datagen import generate_dataset
from opfml.dataset import build_splits
from opfml.train import train_model
from opfml.evaluate import evaluate_bundle
from opfml.train import save_bundle, load_bundle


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
    assert len(df) > 10, "OPF should converge on most tiny-case samples"

    split = build_splits(df, cfg["target"], cfg["split"])
    assert split.n_in > 0 and split.n_out > 0

    rec = train_model("linear", split, cfg)
    path = save_bundle("linear", rec["model"], split, cfg)
    bundle = load_bundle(path)

    row = evaluate_bundle(bundle, split, cfg, max_physics=8)
    # sanity: a linear surrogate should be finite and not absurd
    assert np.isfinite(row["mae"])
    assert "opt_gap_mean_pct" in row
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
        return  # torch optional; skip if unavailable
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


if __name__ == "__main__":
    test_grid_loads(); test_sampling_shapes(); test_end_to_end()
    test_scale_gnn_forward(); test_case300_loads(); test_regime_selection_helpers()
    print("all smoke tests passed")
