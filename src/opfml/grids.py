"""Load standard IEEE / PGLib-style benchmark grids via pandapower.

We deliberately use pandapower's built-in ``networks`` module so the project
runs with zero external data downloads. The networks (case14, case30, case57,
case118) share their topology and loads with the PGLib-OPF benchmarks and the
NREL OPF-Learn datasets, but the limits differ. pandapower ships case14 and
case118 with 9,900 MVA line ratings, which means no thermal limit at all, while
PGLib-OPF assigns real ones. Results on these two grids therefore say nothing
about thermal limits and are not directly comparable to PGLib-OPF results.
"""
from __future__ import annotations

import pandapower as pp
import pandapower.networks as nw

# Map friendly names -> pandapower factory functions.
_GRID_FACTORIES = {
    "case9": nw.case9,
    "case14": nw.case14,
    "case24": nw.case24_ieee_rts,
    "case30": nw.case30,
    "case39": nw.case39,      # New England 39-bus
    "case57": nw.case57,
    "case89pegase": nw.case89pegase,     # PEGASE 89-bus (extra transfer-study grid)
    "case118": nw.case118,
    "case145": nw.case145,               # 145-bus (intermediate out-of-scale training grid)
    "case_illinois200": nw.case_illinois200,  # ACTIVSg 200-bus (near-case300 training grid)
    "case300": nw.case300,               # IEEE 300-bus (large out-of-scale test target)
    "case1354pegase": nw.case1354pegase, # PEGASE 1354-bus (PEGASE-scale test target)
}

# Grids whose shipped limits leave AC-OPF infeasible at nominal load. A modestly
# wider voltage band (and, where the shipped thermal/reactive limits are the
# binding infeasibility, dropping the thermal cap or widening reactive limits)
# restores a well-posed, reproducibly convergent AC-OPF without changing the
# physics. ``max_loading_percent: None`` drops the thermal cap; ``relax_q: True``
# widens generator/ext-grid reactive limits (needed by the synthetic ACTIVSg200).
_LIMIT_RELAXATIONS = {
    "case9":            {"min_vm_pu": 0.90, "max_vm_pu": 1.10, "max_loading_percent": None, "relax_q": True},
    "case24":           {"min_vm_pu": 0.90, "max_vm_pu": 1.10, "max_loading_percent": None, "relax_q": True},
    "case89pegase":     {"min_vm_pu": 0.90, "max_vm_pu": 1.10, "max_loading_percent": None, "relax_q": True},
    "case300":          {"min_vm_pu": 0.90, "max_vm_pu": 1.10, "max_loading_percent": 150.0},
    "case145":          {"min_vm_pu": 0.90, "max_vm_pu": 1.10, "max_loading_percent": None},
    "case_illinois200": {"min_vm_pu": 0.90, "max_vm_pu": 1.10, "max_loading_percent": None, "relax_q": True},
    "case1354pegase":   {"min_vm_pu": 0.90, "max_vm_pu": 1.10, "max_loading_percent": None, "relax_q": True},
}


# Voltage band and loading cap of the wide-band transfer study (scripts 11, 12).
WIDE_BAND = (0.90, 1.10)
WIDE_BAND_LOADING_PCT = 150.0


def load_wide_band_grid(name: str):
    """The grid with the limits of the wide-band transfer study.

    Every grid gets the same 0.90-1.10 voltage band. Grids listed in
    ``_LIMIT_RELAXATIONS`` keep their own thermal and reactive limits, because
    no single thermal rule solves on all of them. The others get a 150% cap.
    """
    net = load_grid(name)
    net.bus["min_vm_pu"], net.bus["max_vm_pu"] = WIDE_BAND
    if name not in _LIMIT_RELAXATIONS:
        net.line["max_loading_percent"] = WIDE_BAND_LOADING_PCT
        if len(net.trafo):
            net.trafo["max_loading_percent"] = WIDE_BAND_LOADING_PCT
    return net


def load_grid(name: str):
    """Return a fresh pandapower net for the requested benchmark grid."""
    if name not in _GRID_FACTORIES:
        raise ValueError(
            f"Unknown grid '{name}'. Available: {sorted(_GRID_FACTORIES)}"
        )
    net = _GRID_FACTORIES[name]()
    _ensure_opf_costs_and_limits(net)
    rel = _LIMIT_RELAXATIONS.get(name)
    if rel:
        net.bus["min_vm_pu"] = rel["min_vm_pu"]
        net.bus["max_vm_pu"] = rel["max_vm_pu"]
        th = rel.get("max_loading_percent", 100.0)
        # ``None`` effectively removes the thermal cap; we set a very large value
        # rather than dropping the column so downstream code that reads
        # ``max_loading_percent`` (feasibility/evaluation) keeps working.
        th = 1e5 if th is None else th
        net.line["max_loading_percent"] = th
        if len(net.trafo):
            net.trafo["max_loading_percent"] = th
        if rel.get("relax_q"):
            for tbl in (net.gen, net.ext_grid):
                if len(tbl):
                    tbl["max_q_mvar"] = 1e4
                    tbl["min_q_mvar"] = -1e4
    return net


def _ensure_opf_costs_and_limits(net) -> None:
    """Guarantee the net has the cost + limit data an AC-OPF needs.

    Some pandapower benchmark cases ship without polynomial cost curves or with
    missing voltage/line limits. We fill sensible defaults so ``runopp`` is
    well-posed and reproducible across pandapower versions.
    """
    # --- Voltage magnitude limits (per unit) --------------------------------
    if "min_vm_pu" not in net.bus or net.bus["min_vm_pu"].isna().any():
        net.bus["min_vm_pu"] = 0.94
    if "max_vm_pu" not in net.bus or net.bus["max_vm_pu"].isna().any():
        net.bus["max_vm_pu"] = 1.06

    # --- Line / trafo thermal limits ---------------------------------------
    if "max_loading_percent" not in net.line or net.line["max_loading_percent"].isna().any():
        net.line["max_loading_percent"] = 100.0
    if len(net.trafo) and (
        "max_loading_percent" not in net.trafo
        or net.trafo["max_loading_percent"].isna().any()
    ):
        net.trafo["max_loading_percent"] = 100.0

    # --- Generator active/reactive limits ----------------------------------
    for tbl in (net.gen, net.sgen):
        if len(tbl) == 0:
            continue
        if "max_p_mw" not in tbl or tbl["max_p_mw"].isna().any():
            tbl["max_p_mw"] = tbl.get("p_mw", 0.0) * 1.5 + 1.0
        if "min_p_mw" not in tbl or tbl["min_p_mw"].isna().any():
            tbl["min_p_mw"] = 0.0

    # --- External grid limits (slack) --------------------------------------
    if len(net.ext_grid):
        if "max_p_mw" not in net.ext_grid or net.ext_grid["max_p_mw"].isna().any():
            net.ext_grid["max_p_mw"] = 1e4
        if "min_p_mw" not in net.ext_grid or net.ext_grid["min_p_mw"].isna().any():
            net.ext_grid["min_p_mw"] = -1e4

    # --- Cost curves --------------------------------------------------------
    # If no poly_cost / pwl_cost rows exist, add a simple quadratic cost so the
    # OPF minimises generation cost (this makes the problem non-trivial).
    has_costs = len(getattr(net, "poly_cost", [])) + len(getattr(net, "pwl_cost", []))
    if has_costs == 0:
        for idx in net.gen.index:
            pp.create_poly_cost(net, idx, "gen", cp1_eur_per_mw=1.0, cp2_eur_per_mw2=0.01)
        for idx in net.ext_grid.index:
            pp.create_poly_cost(net, idx, "ext_grid", cp1_eur_per_mw=1.0, cp2_eur_per_mw2=0.005)


def grid_summary(net) -> dict:
    """Compact description used in logs, reports and the paper's setup table."""
    return {
        "n_bus": len(net.bus),
        "n_line": len(net.line),
        "n_trafo": len(net.trafo),
        "n_gen": len(net.gen),
        "n_ext_grid": len(net.ext_grid),
        "n_load": len(net.load),
    }
