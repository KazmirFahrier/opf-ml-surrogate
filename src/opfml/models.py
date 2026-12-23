"""Surrogate models: classical baselines + a PyTorch MLP.

All models expose the same tiny interface::

    model.fit(split)                 # trains on scaled train/val data
    y_scaled = model.predict(X_scaled)

so the training/evaluation scripts stay model-agnostic. Predictions are always
returned in *scaled* target space; the caller inverse-transforms with the
dataset's y_scaler.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor


# --------------------------------------------------------------------------- #
# Classical baselines
# --------------------------------------------------------------------------- #
class SklearnModel:
    """Thin wrapper so sklearn estimators share the common interface."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, split):
        self.estimator.fit(split.X_train, split.y_train)
        return self

    def predict(self, X):
        # Starting worker threads costs more than predicting a handful of rows.
        if hasattr(self.estimator, "n_jobs"):
            self.estimator.n_jobs = 1 if len(X) < 64 else -1
        return self.estimator.predict(X)


def make_linear(_cfg) -> SklearnModel:
    return SklearnModel(LinearRegression())


def make_random_forest(cfg) -> SklearnModel:
    p = cfg["models"]["random_forest"]
    return SklearnModel(
        RandomForestRegressor(
            n_estimators=p["n_estimators"],
            max_depth=p["max_depth"],
            n_jobs=-1,
            random_state=cfg["split"]["seed"],
        )
    )


def make_xgboost(cfg) -> SklearnModel:
    from xgboost import XGBRegressor

    p = cfg["models"]["xgboost"]
    base = XGBRegressor(
        n_estimators=p["n_estimators"],
        max_depth=p["max_depth"],
        learning_rate=p["learning_rate"],
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        n_jobs=1,
        random_state=cfg["split"]["seed"],
    )
    # MultiOutputRegressor fits one regressor per target; parallelise across
    # targets (important on large grids with 100+ generator setpoints).
    return SklearnModel(MultiOutputRegressor(base, n_jobs=-1))


# --------------------------------------------------------------------------- #
# PyTorch MLP surrogate
# --------------------------------------------------------------------------- #
class TorchMLP:
    """Feed-forward net with early stopping and an optional physics penalty."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.mlp = cfg["models"]["mlp"]
        self.net = None
        self.history = {"train": [], "val": []}

    def _build(self, n_in, n_out):
        import torch.nn as nn

        layers, prev = [], n_in
        for h in self.mlp["hidden"]:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.mlp["dropout"])]
            prev = h
        layers += [nn.Linear(prev, n_out)]
        return nn.Sequential(*layers)

    def fit(self, split):
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = self._build(split.n_in, split.n_out).to(device)

        opt = torch.optim.Adam(
            self.net.parameters(), lr=self.mlp["lr"], weight_decay=self.mlp["weight_decay"]
        )
        loss_fn = torch.nn.MSELoss()

        def to_t(a):
            return torch.tensor(a, dtype=torch.float32, device=device)

        train_ds = TensorDataset(to_t(split.X_train), to_t(split.y_train))
        loader = DataLoader(train_ds, batch_size=self.mlp["batch_size"], shuffle=True)
        Xv, yv = to_t(split.X_val), to_t(split.y_val)

        best_val, best_state, wait = np.inf, None, 0
        for epoch in range(self.mlp["epochs"]):
            self.net.train()
            epoch_loss = 0.0
            for xb, yb in loader:
                opt.zero_grad()
                pred = self.net(xb)
                loss = loss_fn(pred, yb)
                if self.mlp["physics_weight"] > 0:
                    loss = loss + self.mlp["physics_weight"] * _power_balance_penalty(
                        pred, xb, split
                    )
                loss.backward()
                opt.step()
                epoch_loss += loss.item() * len(xb)
            epoch_loss /= len(train_ds)

            self.net.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.net(Xv), yv).item()
            self.history["train"].append(epoch_loss)
            self.history["val"].append(val_loss)

            if val_loss < best_val - 1e-6:
                best_val, best_state, wait = val_loss, _clone_state(self.net), 0
            else:
                wait += 1
                if wait >= self.mlp["patience"]:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict(self, X):
        import torch

        device = next(self.net.parameters()).device
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.tensor(X, dtype=torch.float32, device=device))
        return out.cpu().numpy()


def _clone_state(net):
    import copy

    return copy.deepcopy(net.state_dict())


def _power_balance_penalty(pred_scaled, x_scaled, split):
    """Optional soft penalty: predicted total generation ~ total demand.

    Only meaningful for the 'gen_setpoints' target. It nudges the sum of
    predicted Pg toward the total active demand (a loss-free proxy of the power
    balance constraint). Returned as a torch scalar.

    Off by default (``physics_weight: 0``) and not used in any published result.
    Known weakness: the slack generator is not a target, so the penalty pushes
    the other machines to cover all of the demand by themselves.
    """
    import torch

    pg_idx = [i for i, c in enumerate(split.target_cols) if c.startswith("pg_")]
    p_in_idx = [i for i, c in enumerate(split.input_cols)
                if c.startswith("p_") and c != "p_total"]
    if not pg_idx or not p_in_idx:
        return torch.tensor(0.0, device=pred_scaled.device)

    y_mean = torch.tensor(split.y_scaler.mean_, dtype=torch.float32, device=pred_scaled.device)
    y_std = torch.tensor(split.y_scaler.scale_, dtype=torch.float32, device=pred_scaled.device)
    x_mean = torch.tensor(split.x_scaler.mean_, dtype=torch.float32, device=pred_scaled.device)
    x_std = torch.tensor(split.x_scaler.scale_, dtype=torch.float32, device=pred_scaled.device)

    pg = pred_scaled[:, pg_idx] * y_std[pg_idx] + y_mean[pg_idx]
    p_load = x_scaled[:, p_in_idx] * x_std[p_in_idx] + x_mean[p_in_idx]
    mismatch = pg.sum(dim=1) - p_load.sum(dim=1)
    return (mismatch**2).mean() / (p_load.sum(dim=1).mean() ** 2 + 1e-6)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def build_model(name: str, cfg):
    factory = {
        "linear": make_linear,
        "random_forest": make_random_forest,
        "xgboost": make_xgboost,
        "mlp": lambda c: TorchMLP(c),
    }
    if name not in factory:
        raise ValueError(f"Unknown model '{name}'. Options: {sorted(factory)}")
    return factory[name](cfg)
