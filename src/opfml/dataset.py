"""Turn the raw OPF table into scaled train/val/test tensors.

Column groups
-------------
inputs   : p_*, q_*        (demand), plus p_total and q_total when
                           split.total_demand_feature is on
targets  : pg_*, vg_*      when target == 'gen_setpoints'
           vm_*, va_*      when target == 'bus_voltages'

Standardisation is fit on the training split only (no leakage) and stored so
predictions can be inverse-transformed back to physical units.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def input_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(("p_", "q_"))]


def target_columns(df: pd.DataFrame, target: str) -> list[str]:
    if target == "gen_setpoints":
        cols = [c for c in df.columns if c.startswith(("pg_", "vg_"))]
    elif target == "bus_voltages":
        cols = [c for c in df.columns if c.startswith(("vm_", "va_"))]
    else:
        raise ValueError(f"Unknown target '{target}'")
    if not cols:
        raise ValueError(f"No target columns for '{target}' found in dataset.")
    return cols


@dataclass
class SplitData:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    x_scaler: StandardScaler
    y_scaler: StandardScaler
    input_cols: list[str]
    target_cols: list[str]
    # unscaled test frames kept for physics-based evaluation
    df_test: pd.DataFrame

    @property
    def n_in(self) -> int:
        return self.X_train.shape[1]

    @property
    def n_out(self) -> int:
        return self.y_train.shape[1]

    def inverse_y(self, y_scaled: np.ndarray) -> np.ndarray:
        return self.y_scaler.inverse_transform(y_scaled)


def add_total_demand(df: pd.DataFrame) -> pd.DataFrame:
    """Add total active and reactive demand, one column each."""
    p = [c for c in df.columns if c.startswith("p_")]
    q = [c for c in df.columns if c.startswith("q_")]
    return df.assign(p_total=df[p].sum(axis=1), q_total=df[q].sum(axis=1))


def build_splits(df: pd.DataFrame, target: str, split_cfg: dict) -> SplitData:
    if split_cfg.get("total_demand_feature", False):
        df = add_total_demand(df)
    in_cols = input_columns(df)
    out_cols = target_columns(df, target)

    X = df[in_cols].to_numpy(dtype=np.float32)
    y = df[out_cols].to_numpy(dtype=np.float32)

    idx = np.arange(len(df))
    test_size = split_cfg["test_size"]
    val_size = split_cfg["val_size"]
    seed = split_cfg["seed"]

    idx_train, idx_test = train_test_split(idx, test_size=test_size, random_state=seed)
    rel_val = val_size / (1.0 - test_size)
    idx_train, idx_val = train_test_split(idx_train, test_size=rel_val, random_state=seed)

    x_scaler = StandardScaler().fit(X[idx_train])
    y_scaler = StandardScaler().fit(y[idx_train])

    def sx(a):
        return x_scaler.transform(a).astype(np.float32)

    def sy(a):
        return y_scaler.transform(a).astype(np.float32)

    return SplitData(
        X_train=sx(X[idx_train]),
        X_val=sx(X[idx_val]),
        X_test=sx(X[idx_test]),
        y_train=sy(y[idx_train]),
        y_val=sy(y[idx_val]),
        y_test=sy(y[idx_test]),
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        input_cols=in_cols,
        target_cols=out_cols,
        df_test=df.iloc[idx_test].reset_index(drop=True),
    )
