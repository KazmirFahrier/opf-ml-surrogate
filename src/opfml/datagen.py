"""Generate the supervised dataset by solving AC-OPF for each load scenario.

For every sampled demand vector we call pandapower's ``runopp`` (PYPOWER
interior-point solver) to obtain the *optimal* dispatch. We store:

  inputs   : p_<i>, q_<i>          -- the demand at each load bus
  targets  : pg_<g>, vg_<g>        -- optimal gen active power + voltage setpoint
             vm_<b>, va_<b>        -- optimal bus voltage magnitude + angle
  labels   : opf_cost, opf_time_s, converged

Both target families are stored so a single dataset supports the
``gen_setpoints`` and ``bus_voltages`` prediction modes without re-solving.

Scenarios without an OPF solution are dropped. A summary next to the dataset
(``*_summary.json``) says how many, and at which demand.
"""
from __future__ import annotations

import json
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp
from tqdm import tqdm

from .grids import load_grid, load_wide_band_grid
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
    # Static generators whose output the OPF chooses (case24 has 22). The fixed ones
    # are constants of the grid.
    for s in net.sgen.index[_dispatched(net.sgen)]:
        row[f"psg_{s}"] = float(net.res_sgen.at[s, "p_mw"])
        row[f"qsg_{s}"] = float(net.res_sgen.at[s, "q_mvar"])
    # Bus voltages (full state).
    for b in net.bus.index:
        row[f"vm_{b}"] = float(net.res_bus.at[b, "vm_pu"])
        row[f"va_{b}"] = float(net.res_bus.at[b, "va_degree"])
    row["opf_cost"] = float(net.res_cost)
    row["opf_time_s"] = dt
    return row


def _dispatched(sgen: pd.DataFrame) -> np.ndarray:
    """Mask of the static generators in service that the OPF may redispatch."""
    if "controllable" not in sgen:
        return np.zeros(len(sgen), dtype=bool)
    return (sgen["in_service"].astype(bool) & sgen["controllable"].eq(True)).to_numpy()


_WORKER: dict = {}


def _load_for(cfg: dict):
    """The grid with the limits this dataset asks for."""
    return (load_wide_band_grid if cfg["data"].get("wide_band") else load_grid)(cfg["grid"])


def _start_worker(cfg: dict) -> None:
    _WORKER["net"] = _load_for(cfg)


def _solve_scenario(scenario: dict) -> dict | None:
    """Solve one scenario. It depends only on the scenario, not on earlier ones."""
    apply_scenario(_WORKER["net"], scenario)
    return _solve_one(_WORKER["net"])


def generate_dataset(cfg: dict, workers: int = 1) -> pd.DataFrame:
    """Build and persist the full (inputs, targets) table for one grid.

    ``workers`` processes solve scenarios side by side. The table does not
    depend on their number, except for the recorded solve times.
    """
    from .utils import set_seed

    set_seed(cfg["data"]["seed"])
    rng = np.random.default_rng(cfg["data"]["seed"])

    _start_worker(cfg)
    net = _WORKER["net"]
    scenarios = sample_loads(net, cfg["data"], rng)
    rows = scenarios.to_dict("records")
    bar = {"total": len(rows), "desc": f"OPF[{cfg['grid']}]"}

    if workers > 1:
        with get_context("spawn").Pool(workers, _start_worker, (cfg,)) as pool:
            solved = list(tqdm(pool.imap(_solve_scenario, rows, chunksize=8), **bar))
    else:
        solved = [_solve_scenario(r) for r in tqdm(rows, **bar)]

    records = [{**r, **s} for r, s in zip(rows, solved) if s is not None]
    n_fail = len(rows) - len(records)
    df = pd.DataFrame.from_records(records)
    df["converged"] = True  # only convergent rows are stored

    out = Path(cfg["data"]["raw_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    _save_table(df, out)
    summary = solve_summary(_load_for(cfg), rows, [s is not None for s in solved])
    summary = {"grid": cfg["grid"], "wide_band": bool(cfg["data"].get("wide_band")), **summary}
    out.with_name(out.stem + "_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"[datagen] grid={cfg['grid']} solved={len(df)} "
        f"failed={n_fail} ({100*n_fail/max(1,len(rows)):.1f}%) -> {out}"
    )
    return df


def solve_summary(net, scenarios: list[dict], solved: list[bool]) -> dict:
    """How many scenarios had no OPF solution, and at which demand.

    ``net`` is the grid at nominal demand, which the demand levels refer to.

    Unsolved scenarios are missing from the dataset. When they all sit at high
    demand, the surrogate never sees that region and must not be used there.
    """
    p_cols = [f"p_{i}" for i in net.load.index]
    level = np.array([sum(s[c] for c in p_cols) for s in scenarios]) / net.load["p_mw"].sum()
    ok = np.array(solved, dtype=bool)
    edges = np.round(np.arange(np.floor(level.min() * 20) / 20, level.max() + 0.05, 0.05), 2)
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (level >= lo) & (level < hi)
        if inside.any():
            bands.append({"demand_from": float(lo), "demand_to": float(hi),
                          "scenarios": int(inside.sum()),
                          "unsolved_pct": round(100 * float((~ok[inside]).mean()), 1)})
    return {"scenarios": len(ok), "solved": int(ok.sum()),
            "unsolved_pct": round(100 * float((~ok).mean()), 1),
            "highest_solved_demand": round(float(level[ok].max()), 3) if ok.any() else None,
            "by_demand": bands}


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
