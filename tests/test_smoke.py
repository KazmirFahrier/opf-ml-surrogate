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


if __name__ == "__main__":
    test_grid_loads()
    test_sampling_shapes()
    test_end_to_end()
    print("OK: smoke test passed.")
