"""Scale-robust GNN surrogate for out-of-scale topology transfer.

Motivation
----------
The v11 physics GCN (``gnn.py``) comes close to a role-mean baseline on a grid of
familiar size (train on 14/30/118, apply to the unseen 39-bus grid) but fails
*out-of-scale*: trained only on small grids (14/30/39 buses), it does far worse
than that baseline on the much larger 118-bus grid.

Why. The voltage response to injections is, to first order, a *global* operator.
In the decoupled linear power flow, active power sets the angles
(dtheta ~ B'^{-1} dP) and reactive power sets the magnitudes (dV ~ B''^{-1} dQ),
where both matrices come from the susceptance-weighted network Laplacian with the
voltage-controlled buses removed. A sparse matrix of a connected network has a
dense inverse: every bus feels every injection. A K-layer message-passing network
sees K hops, which is an intuition for depth, not a proof (the row-normalised
averaging used here is not that matrix). The largest hop distances are 5 on
case14, 6 on case30, 10 on case39 and 14 on case118, so three hops do not even
span the small training grids. The fixes tried are therefore (a) *depth* -- more
message-passing steps = more reach -- and (b) an explicit
*global-context channel* that gives every bus a direct path to an average over the
whole grid, whatever the size of the grid.

Results (December 2026, trained on 14, 30 and 39 buses, predictions of five trainings
averaged). With all these parts the network beats the role mean on case118 (12.4
against 14.2, in 0.001 pu), but not on case300 (28.9 against 26.5). On both grids a
rule without training that uses the generator voltages is better
(voltage_baselines.py).

``ScaleGNN`` adds three switchable ingredients over the plain GCN, so each can
be ablated:
  * ``use_multihop`` : each layer aggregates over 1- and 2-hop physics
                       neighbourhoods (A_phys and A_phys^2), doubling reach/step.
  * ``use_global``   : a mean-pool of node states is broadcast back to every
                       node and fused into the update (the global channel).
  * ``residual``     : residual connection + LayerNorm so depth does not
                       over-smooth.
Weights are shared across nodes and the model consumes only per-bus features
plus the susceptance-weighted graph, so a single trained model applies to any
grid size/topology -- exactly as ``gnn.py``.
"""
from __future__ import annotations


def build_scale_model(in_feat=6, hidden=64, layers=4,
                      use_global=True, use_multihop=True, residual=True):
    import torch
    import torch.nn as nn

    class ScaleGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = layers
            self.use_global = use_global
            self.use_multihop = use_multihop
            self.residual = residual
            self.inp = nn.Linear(in_feat, hidden)
            # fan-in per update: self + 1-hop (+ 2-hop) (+ global)
            fan = 2 + (1 if use_multihop else 0) + (1 if use_global else 0)
            self.upd = nn.ModuleList(nn.Linear(fan * hidden, hidden) for _ in range(layers))
            self.norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
            if use_global:
                self.gpool = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            self.act = nn.ReLU()

        def forward(self, X, A):                     # X:[N,F] or [B,N,F]; A:[N,N]
            node_dim = -2                            # works for both 2-D and batched 3-D X
            h = self.act(self.inp(X))
            for k in range(self.layers):
                m1 = torch.matmul(A, h)              # 1-hop physics aggregation (broadcasts over batch)
                parts = [h, m1]
                if self.use_multihop:
                    parts.append(torch.matmul(A, m1))   # 2-hop
                if self.use_global:
                    g = self.act(self.gpool[k](h.mean(node_dim, keepdim=True)))  # pool over nodes
                    parts.append(g.expand_as(h))
                upd = self.upd[k](torch.cat(parts, dim=-1))
                upd = self.act(self.norm[k](upd))
                h = h + upd if self.residual else upd
            return self.head(h).squeeze(-1)          # [N] or [B,N]

    return ScaleGNN()


# --------------------------------------------------------------------------- #
# Scale-transfer features (used by scripts/10_gnn_scale.py)
# --------------------------------------------------------------------------- #
def slack_hops(graph):
    """Normalised shortest-path hop distance from every bus to the slack bus.

    A *positional encoding*: a fraction in [0, 1] on every grid that tells the model
    where a bus sits relative to the slack, which a shallow local GNN does not see on
    a large grid. Its value is not settled. On case118 it helped in July 2026 (error
    13.4 without it, 10.5 with it, in 0.001 pu, five trainings averaged) and not in
    December 2026 (11.4 without it, 12.4 with it).
    """
    import numpy as np
    from collections import deque
    A = graph.A_norm; n = A.shape[0]
    adj = [np.nonzero((A[i] > 0) & (np.arange(n) != i))[0] for i in range(n)]
    src = [i for i in range(n) if graph.is_slack[i]] or [0]
    d = np.full(n, -1.0)
    q = deque()
    for s in src:
        d[s] = 0.0; q.append(s)
    while q:
        u = q.popleft()
        for v in adj[u]:
            if d[v] < 0:
                d[v] = d[u] + 1.0; q.append(v)
    d[d < 0] = d.max() if d.max() > 0 else 1.0
    return (d / max(d.max(), 1.0)).astype(np.float32)


def role_means(train_graphs_targets):
    """Per-role (slack/gen/load) mean optimal voltage over the training grids."""
    import numpy as np
    roles = {"s": [], "g": [], "l": []}
    for g, Y in train_graphs_targets:
        for y in Y:
            for b in range(len(g.buses)):
                roles["s" if g.is_slack[b] else ("g" if g.is_gen[b] else "l")].append(y[b])
    return {k: float(np.mean(v)) for k, v in roles.items() if v}


def role_prior(graph, rm):
    """Broadcast the role-mean voltage to every bus of ``graph`` (the prior)."""
    import numpy as np
    return np.array([rm["s"] if graph.is_slack[b] else (rm["g"] if graph.is_gen[b] else rm["l"])
                     for b in range(len(graph.buses))], np.float32)


# --------------------------------------------------------------------------- #
# Edge-conditioned multi-operator model
# --------------------------------------------------------------------------- #
def build_edge_model(in_feat=8, hidden=64, layers=4, n_ops=2,
                     use_global=True, use_multihop=True, residual=True, attn=True):
    """Scale-robust GNN that aggregates over *several* physics operators.

    Motivation. LinDistFlow says the voltage drop along a branch is
    dV ~ r*P + x*Q: voltage responds to *both* resistance and reactance, whereas
    the v11 physics operator weighted messages by susceptance (1/x) only. Passing
    both a susceptance-weighted and a resistance-weighted operator (GridGraph
    exposes ``A_phys`` and ``A_res``) gives the model a channel for each. An optional
    per-operator attention gate lets each node weight the channels from its own
    features. On case300 this is no better than ``build_scale_model``: see
    scripts/11_edge_scale.py.

    ``forward(X, As)`` takes X:[N,F] or [B,N,F] and As: a list of ``n_ops``
    operator matrices [N,N]. Weights are shared across nodes, so one trained
    model applies to any grid size/topology.
    """
    import torch
    import torch.nn as nn

    class EdgeGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = layers; self.n_ops = n_ops
            self.use_global = use_global; self.use_multihop = use_multihop
            self.residual = residual; self.attn = attn
            self.inp = nn.Linear(in_feat, hidden)
            fan = 1 + n_ops + (1 if use_multihop else 0) + (1 if use_global else 0)
            self.upd = nn.ModuleList(nn.Linear(fan * hidden, hidden) for _ in range(layers))
            self.norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
            if use_global:
                self.gpool = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
            if attn:  # per-node softmax gate over the n_ops operator channels
                self.gate = nn.ModuleList(nn.Linear(hidden, n_ops) for _ in range(layers))
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            self.act = nn.ReLU()

        def forward(self, X, As):
            node_dim = -2
            h = self.act(self.inp(X))
            for k in range(self.layers):
                msgs = [torch.matmul(A, h) for A in As[: self.n_ops]]   # one per operator
                if self.attn:
                    g = torch.softmax(self.gate[k](h), dim=-1)          # [...,N,n_ops]
                    msgs = [g[..., i:i + 1] * msgs[i] for i in range(self.n_ops)]
                parts = [h] + msgs
                if self.use_multihop:
                    parts.append(torch.matmul(As[0], msgs[0] if not self.attn else torch.matmul(As[0], h)))
                if self.use_global:
                    gp = self.act(self.gpool[k](h.mean(node_dim, keepdim=True)))
                    parts.append(gp.expand_as(h))
                upd = self.act(self.norm[k](self.upd[k](torch.cat(parts, dim=-1))))
                h = h + upd if self.residual else upd
            return self.head(h).squeeze(-1)

    return EdgeGNN()


# --------------------------------------------------------------------------- #
# Training-grid selection for out-of-scale transfer (regime more than scale)
# --------------------------------------------------------------------------- #
def regime_distance(graph_a, targets_a, graph_b, targets_b):
    """Operating-regime distance between two grids: |Δmean| + |Δstd| of their
    optimal bus-voltage distributions (per unit). Small = similar regime.

    On case1354 this distance orders nine source grids by transfer error better than
    their size does: rank correlation 1.00 against 0.45 in July 2026, 0.98 against 0.50
    in December 2026. On case300 (eight sources) it does not: 0.12 and 0.21, against
    0.64 and 0.43 for size. ``prior_selection_score`` holds up better there. See paper
    Sec. VI-J and scripts/15_transfer_statistics.py.
    """
    import numpy as np
    Va = np.concatenate([np.asarray(y).ravel() for y in targets_a])
    Vb = np.concatenate([np.asarray(y).ravel() for y in targets_b])
    return float(abs(Va.mean() - Vb.mean()) + abs(Va.std() - Vb.std()))


def prior_selection_score(train_graph, train_targets, target_graph, target_targets):
    """Cheap, *training-free* score for how useful ``train_graph`` will be for
    zero-shot transfer to ``target_graph``: the MAE of the training grid's
    per-role mean-voltage prior evaluated on the target's optimal voltages.

    Lower is better. Rank candidate training grids by this score and pick the
    lowest. It needs no GNN training, but it does need solved OPF cases of the
    target. December 2026, one source grid at a time: the grid it picks is at most 3.4
    (0.001 pu) worse than the best one on four targets, the largest grid up to 14.6. In
    July 2026 the two grids it picked for case1354 beat the two largest ones by 29%.
    Pairs of grids were not run again with the corrected code.
    """
    import numpy as np
    rm = role_means([(train_graph, train_targets)])
    p = role_prior(target_graph, rm)
    return float(np.mean([np.abs(p - np.asarray(y)).mean() for y in target_targets]))


def pf_regime_proxy(grid_name, vset=1.08, n_samples=15, seed=1):
    """OPF-free estimate of a grid's optimal-voltage regime via a power flow.

    Runs an AC power flow (no OPF, no labels) over sampled loads with all
    controllable voltages set near the upper bound ``vset``, mimicking the
    voltage-raising an OPF performs, and returns the (mean, std) of the resulting
    bus voltages. In July 2026 the regime distance built from this proxy was reported
    to order the source grids well on case1354 (Spearman 0.83, same two picks as the
    OPF regime) and badly on case300 (0.30); see paper Sec. VI-K. The script behind
    these values was not kept, and they were not run again. Prefer
    ``prior_selection_score`` on a few solved OPF cases of the target.
    """
    import warnings; warnings.filterwarnings("ignore")
    import numpy as np
    import pandapower as pp
    from .grids import load_grid
    from .sampling import sample_loads, apply_scenario
    cfg = {"n_samples": n_samples, "load_scale_low": 0.80, "load_scale_high": 1.20,
           "pf_scale_jitter": 0.05, "correlated": True}
    net = load_grid(grid_name)
    scen = sample_loads(net, cfg, np.random.default_rng(seed))
    if len(net.gen):
        net.gen["vm_pu"] = vset
    if len(net.ext_grid):
        net.ext_grid["vm_pu"] = vset
    V = []
    for i in range(len(scen)):
        apply_scenario(net, scen.iloc[i])
        try:
            pp.runpp(net, calculate_voltage_angles=True)
            if net.converged:
                V.append(net.res_bus.vm_pu.values.copy())
        except Exception:
            continue
    V = np.concatenate(V) if V else np.array([1.0])
    return float(V.mean()), float(V.std())
