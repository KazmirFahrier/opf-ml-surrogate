"""Corrective security-constrained DC-OPF.

Preventive SC-OPF (scdcopf.py) requires a single dispatch to satisfy every
contingency; on many grids no such dispatch exists. *Corrective* SC-OPF is
strictly more powerful: the base dispatch Pg0 need only be securable given a
post-contingency redispatch dPg^k that respects generator ramp limits. Because
the post-contingency flow is still linear in (Pg0 + dPg^k) via LODF, the whole
problem remains a single quadratic program:

    min_{Pg0, dPg^k, t}   base_cost(Pg0) + penalty * sum_k t_k
    s.t.  base: balance, |f_l| <= rate_l, Pg^min <= Pg0 <= Pg^max
          for each contingency k:
              sum(dPg^k) = 0                              (corrective balance)
              |dPg^k_i| <= ramp_i                          (ramp limits)
              Pg^min <= Pg0 + dPg^k <= Pg^max
              |f_l^(k)(Pg0 + dPg^k)| <= rate_l + t_k        (soft N-1)

The returned base dispatch is deployed; the per-contingency corrections dPg^k
are applied only if that outage occurs. Corrective SC secures far more
contingencies than preventive and can render grids securable that preventive
cannot.

"Securable" here always means in the DC model with ``margin`` applied to the
ratings. A grid that fails at margin 0.9 may still be securable at its full
ratings, as case30 is (scripts/16_case30_feasibility.py).
"""
from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
import pandapower as pp

from pandapower.pypower.makePTDF import makePTDF
from pandapower.pypower.makeLODF import makeLODF
from pandapower.pypower.idx_brch import RATE_A
from pandapower.pypower.idx_bus import PD
from pandapower.pypower.idx_gen import PMAX, PMIN, GEN_BUS

from .contingency import solve_outage
from .feasibility import constraint_report
from .scdcopf import _quad_costs, redispatchable_outages

warnings.filterwarnings("ignore")


def solve_corrective_scdcopf(net, island_set=None, margin=0.9, penalty=1e3,
                             ramp_frac=0.5):
    """Solve corrective SC-DCOPF. Writes base dispatch into net.gen.

    ``ramp_frac`` sets each generator's post-contingency ramp as a fraction of
    its (Pmax - Pmin) range. Returns a dict with the base dispatch, the
    per-contingency corrections, feasibility and cost.
    """
    pp.rundcpp(net)
    ppc = net["_ppc"]
    base = ppc["baseMVA"]
    bus, branch, gen = ppc["bus"], ppc["branch"], ppc["gen"]
    nb, nl, ng = bus.shape[0], branch.shape[0], gen.shape[0]

    PTDF = makePTDF(base, bus, branch)
    LODF = makeLODF(branch, PTDF)
    rate = branch[:, RATE_A].real.copy(); rate[rate <= 0] = 1e6; rate *= float(margin)
    Pd = bus[:, PD].real.copy()
    gbus = gen[:, GEN_BUS].real.astype(int)
    pmin, pmax = gen[:, PMIN].real.copy(), gen[:, PMAX].real.copy()

    C = np.zeros((nb, ng))
    for i, b in enumerate(gbus):
        C[b, i] += 1.0
    A = PTDF @ C
    f0 = -PTDF @ Pd

    ks = redispatchable_outages(branch, PTDF, LODF, island_set)
    nc = len(ks)

    # variable layout: Pg0 [ng] | dPg^j [ng]*nc | t_j [nc]
    nx = ng + nc * ng + nc
    def PG0(i): return i
    def DPG(j, i): return ng + j * ng + i
    def T(j): return ng + nc * ng + j

    rows_i, rows_j, rows_v, lo, hi = [], [], [], [], []

    def add_row(coefs, l, u):
        r = len(lo)
        for c, v in coefs:
            rows_i.append(r); rows_j.append(c); rows_v.append(v)
        lo.append(l); hi.append(u)

    # base power balance
    add_row([(PG0(i), 1.0) for i in range(ng)], Pd.sum(), Pd.sum())
    # base line limits
    for l in range(nl):
        add_row([(PG0(i), A[l, i]) for i in range(ng)], -rate[l] - f0[l], rate[l] - f0[l])

    ramp = ramp_frac * (pmax - pmin)
    ramp = np.where(np.isfinite(ramp), ramp, 1e6)

    for j, k in enumerate(ks):
        col = LODF[:, k]
        B = A + np.outer(col, A[k])          # B[l] = A[l] + col[l]*A[k]
        const = f0 + col * f0[k]
        # corrective balance: sum dPg = 0
        add_row([(DPG(j, i), 1.0) for i in range(ng)], 0.0, 0.0)
        # post-contingency gen limits: pmin <= Pg0 + dPg <= pmax
        for i in range(ng):
            add_row([(PG0(i), 1.0), (DPG(j, i), 1.0)], pmin[i], pmax[i])
        # soft post-contingency line limits: |B_l (Pg0+dPg) + const_l| <= rate + t
        for l in range(nl):
            if l == k:
                continue
            coefs = [(PG0(i), B[l, i]) for i in range(ng)]
            coefs += [(DPG(j, i), B[l, i]) for i in range(ng)]
            coefs += [(T(j), -1.0)]
            add_row(coefs, -np.inf, rate[l] - const[l])
            coefs2 = [(PG0(i), -B[l, i]) for i in range(ng)]
            coefs2 += [(DPG(j, i), -B[l, i]) for i in range(ng)]
            coefs2 += [(T(j), -1.0)]
            add_row(coefs2, -np.inf, rate[l] + const[l])

    A_con = sp.csr_matrix((rows_v, (rows_i, rows_j)), shape=(len(lo), nx))
    A_all = sp.vstack([A_con, sp.eye(nx)]).tocsc()

    # variable bounds
    vlo = np.full(nx, -np.inf); vhi = np.full(nx, np.inf)
    vlo[:ng], vhi[:ng] = pmin, pmax                      # Pg0
    for j in range(nc):
        for i in range(ng):
            vlo[DPG(j, i)], vhi[DPG(j, i)] = -ramp[i], ramp[i]   # dPg ramp
        vlo[T(j)] = 0.0                                   # slack >= 0
    lo_all = np.concatenate([np.array(lo), vlo])
    hi_all = np.concatenate([np.array(hi), vhi])

    c1, c2 = _quad_costs(net, ppc, gbus)
    Pdiag = np.zeros(nx); Pdiag[:ng] = 2.0 * c2
    Pdiag += 1e-6
    q = np.zeros(nx); q[:ng] = c1
    for j in range(nc):
        q[T(j)] = float(penalty)
    P = sp.diags(Pdiag, format="csc")

    import osqp
    prob = osqp.OSQP()
    prob.setup(P=P, q=q, A=A_all, l=lo_all, u=hi_all, verbose=False,
               eps_abs=1e-5, eps_rel=1e-5, max_iter=50000, polishing=True)
    r = prob.solve()
    ok = str(r.info.status) in ("solved", "solved inaccurate", "solved_inaccurate")
    out = {"success": bool(ok), "status": str(r.info.status), "n_contingencies": nc, "cost_qp": float("nan"),
           "total_slack": float("nan"), "corrections": {}}
    if not ok:
        return out
    x = np.asarray(r.x).ravel()
    Pg0 = x[:ng]
    out["Pg0"] = Pg0.copy()
    out["cost_qp"] = float(c1 @ Pg0 + c2 @ (Pg0 ** 2))
    out["total_slack"] = float(sum(x[T(j)] for j in range(nc)))
    # per-contingency corrections keyed by pandapower line index k
    for j, k in enumerate(ks):
        out["corrections"][int(k)] = x[ng + j * ng: ng + (j + 1) * ng].copy()
    out["gen_order_bus"] = gbus
    if len(net.gen):
        net.gen["p_mw"] = Pg0[1:1 + len(net.gen)]
    return out


def corrective_n1(net, result, island_set) -> dict:
    """AC check of a corrective solution over non-islanding line outages.

    For every outage the redispatch planned for it is applied before the power
    flow. Returns the share of outages without an overload (``thermal``) and
    without any voltage or loading violation (``network``).
    """
    base = net.gen["p_mw"].to_numpy(copy=True)
    thermal = network = considered = 0
    for ln in net.line.index:
        if ln in island_set:
            continue
        considered += 1
        step = result["corrections"].get(int(ln))
        if step is not None:
            net.gen["p_mw"] = base + step[1:1 + len(base)]
        if solve_outage(net, ln):
            rep = constraint_report(net)
            thermal += rep["thermal_violations"] == 0
            network += not rep["network_violation"]
        net.gen["p_mw"] = base
    return {"thermal": thermal / considered, "network": network / considered, "n": considered}
