"""Security-constrained DC Optimal Power Flow (SC-DCOPF) via LODF constraints.

This is the *correct* preventive SC-OPF that the earlier derating heuristic only
approximated. In the DC approximation line flows are linear in the nodal
injections (PTDF), and the flow on line l after the outage of line k is exactly

    f_l^(k) = f_l + LODF[l, k] * f_k ,

itself linear in the dispatch. The N-1 requirement |f_l^(k)| <= rate_l therefore
becomes a set of *linear* constraints, and preventive SC-DCOPF is one quadratic
program (quadratic generation cost, linear constraints):

    min_Pg  sum_g (c2 Pg^2 + c1 Pg)
    s.t.    sum(Pg) = sum(Pd)                       (DC power balance)
            |f_l|        <= rate_l                   (base-case limits)
            |f_l^(k)|    <= rate_l   for all l, k     (N-1 limits)
            Pg^min <= Pg <= Pg^max

Two practicalities matter. (1) The DC model ignores reactive power and losses,
so a ``margin`` derates the thermal limits to leave headroom for the DC/AC gap.
(2) On standard grids a single dispatch that satisfies *every* single-line
contingency often does not exist (the strict N-1 problem is infeasible); the
default ``soft`` mode adds one non-negative slack per contingency, penalised in
the objective, so the solver minimises total N-1 violation. Setting
``enforce_n1=False`` recovers the ordinary DC-OPF.
"""
from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
import pandapower as pp

from pandapower.pypower.makePTDF import makePTDF
from pandapower.pypower.makeLODF import makeLODF
from pandapower.pypower.idx_brch import F_BUS, RATE_A, T_BUS
from pandapower.pypower.idx_bus import PD
from pandapower.pypower.idx_gen import PMAX, PMIN, GEN_BUS

warnings.filterwarnings("ignore")


def _quad_costs(net, ppc, gen_bus_internal):
    """(cp1, cp2) polynomial cost per ppc generator, matched through the bus."""
    lut = net["_pd2ppc_lookups"]["bus"]        # array: pp bus -> internal bus
    inv = {int(internal): int(pp_bus) for pp_bus, internal in enumerate(lut)}
    c1_by_bus, c2_by_bus = {}, {}
    for _, r in net.poly_cost.iterrows():
        et, el = r["et"], int(r["element"])
        tbl = net.ext_grid if et == "ext_grid" else getattr(net, et)
        if el in tbl.index:
            b = int(tbl.at[el, "bus"])
            c1_by_bus[b] = float(r["cp1_eur_per_mw"])
            c2_by_bus[b] = float(r.get("cp2_eur_per_mw2", 0.0))
    ng = len(gen_bus_internal)
    c1, c2 = np.ones(ng), np.zeros(ng)
    for i, ib in enumerate(gen_bus_internal):
        b = inv.get(int(ib), -1)
        c1[i] = c1_by_bus.get(b, 1.0)
        c2[i] = c2_by_bus.get(b, 0.0)
    return c1, c2


def generator_limits(net, gen, loss_share=0.015):
    """(Pmin, Pmax) of every generator, the slack generator included.

    ``pp.rundcpp`` builds a power-flow case, and there the slack generator has no
    limits (+-1e9 MW), so they are read from ``net.ext_grid``. In the AC power flow
    the slack also covers the losses, which the DC model leaves out. ``loss_share``
    of the demand is kept free below its maximum for them.
    """
    pmin, pmax = gen[:, PMIN].real.copy(), gen[:, PMAX].real.copy()
    ext = net.ext_grid                             # first rows of the ppc table
    n = len(ext)
    if "min_p_mw" in ext:
        pmin[:n] = ext["min_p_mw"].fillna(-1e9)
    if "max_p_mw" in ext:
        pmax[:n] = ext["max_p_mw"].fillna(1e9) - loss_share * net.res_load["p_mw"].sum() / n
    return pmin, pmax


def redispatchable_outages(branch, PTDF, LODF, island_set=None, tol=1e-6):
    """Branch outages that leave the grid connected, so redispatch can act on them.

    When a branch is the only link between two parts of the grid, all power
    between its ends flows through it: h = PTDF[k, from] - PTDF[k, to] equals 1
    and the LODF column divides by 1 - h = 0. In floating point 1 - h can come
    out as 1e-16 instead of 0. The column is then finite but holds rounding
    noise, so ``isfinite`` alone lets false outages through (two generator
    transformers on case39). Test the denominator against a tolerance instead.
    """
    island_set = island_set or set()
    rows = np.arange(branch.shape[0])
    f = branch[:, F_BUS].real.astype(int)
    t = branch[:, T_BUS].real.astype(int)
    denominator = 1.0 - (PTDF[rows, f] - PTDF[rows, t])
    return [int(k) for k in rows
            if k not in island_set
            and abs(denominator[k]) > tol
            and np.all(np.isfinite(LODF[:, k]))]


def solve_qp(P, q, A, low, high):
    """min x'Px/2 + q'x subject to low <= Ax <= high. Returns (x or None, status).

    Clarabel is an interior-point solver. An earlier version used OSQP, a first-order
    method that ran out of iterations on some of these programs. Powers go in as
    multiples of 100 MW and the cost is scaled to about one, which the solver needs
    to reach its full accuracy.
    """
    import clarabel
    unit = 100.0
    A = sp.csr_matrix(A)
    A.data[np.abs(A.data) < 1e-9] = 0.0            # rounding noise of PTDF and LODF
    A.eliminate_zeros()
    low, high = np.asarray(low) / unit, np.asarray(high) / unit
    scale = 1.0 / (unit * np.abs(q).max())
    P, q = P * unit ** 2 * scale, q * unit * scale
    equal = low == high
    upper = ~equal & np.isfinite(high)
    lower = ~equal & np.isfinite(low)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    r = clarabel.DefaultSolver(
        sp.triu(P, format="csc"), q,
        sp.vstack([A[equal], A[upper], -A[lower]], format="csc"),
        np.concatenate([high[equal], high[upper], -low[lower]]),
        [clarabel.ZeroConeT(int(equal.sum())),
         clarabel.NonnegativeConeT(int(upper.sum() + lower.sum()))], settings).solve()
    status = str(r.status)
    return (unit * np.array(r.x) if status in ("Solved", "AlmostSolved") else None), status


def solve_scdcopf(net, enforce_n1=True, island_set=None, margin=0.9,
                  soft=True, penalty=1e3):
    """Solve (SC-)DC-OPF as a QP; write the dispatch into net.gen; return a dict.

    Returns keys: success, n_contingencies, cost_qp, total_slack.
    """
    pp.rundcpp(net)
    ppc = net["_ppc"]
    base = ppc["baseMVA"]
    bus, branch, gen = ppc["bus"], ppc["branch"], ppc["gen"]
    nb, nl, ng = bus.shape[0], branch.shape[0], gen.shape[0]

    PTDF = makePTDF(base, bus, branch)
    rate = branch[:, RATE_A].real.copy()
    rate[rate <= 0] = 1e6
    rate = rate * float(margin)
    Pd = bus[:, PD].real.copy()
    gbus = gen[:, GEN_BUS].real.astype(int)

    C = np.zeros((nb, ng))
    for i, b in enumerate(gbus):
        C[b, i] += 1.0
    A = PTDF @ C                                  # nl x ng : flows = A @ Pg + f0
    f0 = -PTDF @ Pd

    ks = []                                        # contingencies to enforce
    if enforce_n1:
        LODF = makeLODF(branch, PTDF)
        ks = redispatchable_outages(branch, PTDF, LODF, island_set)
    nc = len(ks) if soft else 0                    # one slack per contingency
    nx = ng + nc

    rows, lo_c, hi_c = [], [], []

    def pad(vec_pg, slack_idx=None):
        r = np.zeros(nx); r[:ng] = vec_pg
        if slack_idx is not None:
            r[ng + slack_idx] = -1.0               # (... - t) <= rate  <=>  ... <= rate + t
        return r

    for l in range(nl):                            # base-case limits (hard)
        rows.append(pad(A[l])); lo_c.append(-rate[l] - f0[l]); hi_c.append(rate[l] - f0[l])

    for j, k in enumerate(ks):                     # N-1 limits
        col = LODF[:, k]
        for l in range(nl):
            if l == k:
                continue
            rp = A[l] + col[l] * A[k]
            const = f0[l] + col[l] * f0[k]
            if soft:
                rows.append(pad(rp, j));  lo_c.append(-np.inf); hi_c.append(rate[l] - const)
                rows.append(pad(-rp, j)); lo_c.append(-np.inf); hi_c.append(rate[l] + const)
            else:
                rows.append(pad(rp)); lo_c.append(-rate[l] - const); hi_c.append(rate[l] - const)

    rows.append(pad(np.ones(ng))); lo_c.append(Pd.sum()); hi_c.append(Pd.sum())   # balance

    A_all = sp.vstack([sp.csr_matrix(np.array(rows)), sp.eye(nx)]).tocsc()
    pmin, pmax = generator_limits(net, gen)
    lo_all = np.concatenate([np.array(lo_c), pmin, np.zeros(nc)])
    hi_all = np.concatenate([np.array(hi_c), pmax, np.full(nc, np.inf)])

    c1, c2 = _quad_costs(net, ppc, gbus)
    P = sp.diags(np.concatenate([2.0 * c2 + 1e-6, np.full(nc, 1e-6)]), format="csc")
    q = np.concatenate([c1, np.full(nc, float(penalty))])

    x, status = solve_qp(P, q, A_all, lo_all, hi_all)
    out = {"success": x is not None, "status": status, "n_contingencies": len(ks),
           "cost_qp": float("nan"), "total_slack": float("nan")}
    if x is None:
        return out
    Pg = x[:ng]
    out["cost_qp"] = float(c1 @ Pg + c2 @ (Pg ** 2))
    out["total_slack"] = float(x[ng:].sum()) if nc else 0.0
    if len(net.gen):                               # ppc gen[0] is slack; rest are net.gen
        net.gen["p_mw"] = Pg[1:1 + len(net.gen)]
    return out
