"""Generate the supervised dataset by solving AC-OPF for each load scenario.

For every sampled demand vector we call pandapower's ``runopp`` (PYPOWER
interior-point solver) to obtain the *optimal* dispatch. We store:

  inputs   : p_<i>, q_<i>          -- the demand at each load bus
  targets  : pg_<g>, vg_<g>        -- optimal gen active power + voltage setpoint
             vm_<b>, va_<b>        -- optimal bus voltage magnitude + angle
  labels   : opf_cost, opf_time_s, converged

Both target families are stored so a single dataset supports the
``gen_setpoints`` and ``bus_voltages`` prediction modes without re-solving.
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp
from tqdm import tqdm

from .grids import load_grid
from .sampling import sample_loads, apply_scenario

warnings.filterwarnings("ignore")  # pandapower/PYPOWER are chatty on edge cases


def _solve_one(net) -> dict | None:
    """Run AC-OPF on the current net state; return a flat result dict or None.

    Warm-starting the OPF from a power-flow solution (``init="pf"``) converges
    far more reliably on medium/large systems than a flat start, so we try that
    first and fall back to a flat start only if needed.
    """
    t0 = time.perf_counter()
    solved = False
    for init in ("pf", "flat"):
        try:
            pp.runopp(net, calculate_voltage_angles=True, init=init)
            if net.OPF_converged:
                solved = True
                break
        except Exception:
            continue
    dt = time.perf_counter() - t0
    if not solved:
        return None

    row: dict[str, float] = {}
    # Generator setpoints (control variables).
    for g in net.gen.index:
        row[f"pg_{g}"] = float(net.res_gen.at[g, "p_mw"])
        row[f"vg_{g}"] = float(net.res_gen.at[g, "vm_pu"])
    # Bus voltages (full state).
    for b in net.bus.index:
        row[f"vm_{b}"] = float(net.res_bus.at[b, "vm_pu"])
        row[f"va_{b}"] = float(net.res_bus.at[b, "va_degree"])
    row["opf_cost"] = float(net.res_cost)
    row["opf_time_s"] = dt
    return row


def generate_dataset(cfg: dict) -> pd.DataFrame:
    """Build and persist the full (inputs, targets) table for one grid."""
    from .utils import set_seed

    set_seed(cfg["data"]["seed"])
    rng = np.random.default_rng(cfg["data"]["seed"])

    net = load_grid(cfg["grid"])
    scenarios = sample_loads(net, cfg["data"], rng)

    records = []
    n_fail = 0
    for _, scenario in tqdm(
        scenarios.iterrows(), total=len(scenarios), desc=f"OPF[{cfg['grid']}]"
    ):
        apply_scenario(net, scenario)
        res = _solve_one(net)
        if res is None:
            n_fail += 1
            continue
        records.append({**scenario.to_dict(), **res})

    df = pd.DataFrame.from_records(records)
    df["converged"] = True  # only convergent rows are stored

    out = Path(cfg["data"]["raw_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    _save_table(df, out)

    print(
        f"[datagen] grid={cfg['grid']} solved={len(df)} "
        f"failed={n_fail} ({100*n_fail/max(1,len(scenarios)):.1f}%) -> {out}"
    )
    return df


def _save_table(df: pd.DataFrame, path: Path) -> None:
    """Parquet if available (fast, typed); otherwise CSV fallback."""
    try:
        df.to_parquet(path, index=False)
    except Exception:
        csv = path.with_suffix(".csv")
        df.to_csv(csv, index=False)
        print(f"[datagen] parquet unavailable, wrote CSV -> {csv}")


def load_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.exists():
        return pd.read_parquet(path)
    csv = path.with_suffix(".csv")
    if csv.exists():
        return pd.read_csv(csv)
    raise FileNotFoundError(f"No dataset at {path} or {csv}. Run 01_generate_data.py first.")
