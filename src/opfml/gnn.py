"""A graph neural network surrogate that transfers across grid topologies.

The tabular models predict a fixed-length generator-setpoint vector, so a model
trained on one grid cannot be applied to another. A GNN instead predicts a
*per-bus* quantity (here the optimal voltage magnitude) from per-bus features
and the network graph, sharing weights across nodes. Because it operates on the
graph, one trained model applies to grids of any size and topology. Script 09
trains on the 14-, 30- and 118-bus systems and applies the identical model to the
unseen 39-bus system; script 10 trains on 14, 30 and 39 and applies it to 118.

Representation
--------------
nodes    : buses. features = [Pd, Qd, Pg, Vg, is_gen, is_slack] (demand,
           dispatch, role).
edges    : lines and transformers (undirected).
target   : optimal voltage magnitude Vm (per unit) at each bus.

Vg is the optimal voltage setpoint of the generator at that bus, so at generator
buses the input already holds the target. A fair reference must use it too: see
voltage_baselines.py, whose training-free rules beat this network on the 118- and
300-bus grids. ``use_vg=False`` hides it, and the task becomes real prediction.

The model is a 3-layer GCN (H <- ReLU(A_norm H W)) with a linear head, where
A_norm is the symmetric-mean-aggregation adjacency with self-loops. Feature
standardisation uses training-grid statistics only.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Graph construction (pandapower topology, independent of the operating point)
# --------------------------------------------------------------------------- #
class GridGraph:
    def __init__(self, grid: str):
        from .grids import load_grid
        net = load_grid(grid)
        self.grid = grid
        self.buses = list(net.bus.index)
        self.idx = {b: i for i, b in enumerate(self.buses)}
        n = len(self.buses)

        A = np.eye(n)                                   # topology adjacency + self loops
        W = np.eye(n)                                   # susceptance-weighted adjacency (1/x)
        Wr = np.eye(n)                                   # resistance-weighted adjacency (1/r)
        base = 100.0
        for _, r in net.line.iterrows():
            if not r.get("in_service", True):
                continue
            a, b = self.idx[r["from_bus"]], self.idx[r["to_bus"]]
            A[a, b] = A[b, a] = 1.0
            vn = float(net.bus.at[r["from_bus"], "vn_kv"])
            zbase = vn * vn / base
            x_pu = abs(float(r["x_ohm_per_km"]) * float(r["length_km"])) / max(zbase, 1e-6)
            w = 1.0 / max(x_pu, 1e-3)                     # electrical coupling ~ 1/reactance
            W[a, b] += w; W[b, a] += w
            r_pu = abs(float(r.get("r_ohm_per_km", 0.0)) * float(r["length_km"])) / max(zbase, 1e-6)
            wr = 1.0 / max(r_pu, 1e-3)                     # LinDistFlow: dV also depends on r
            Wr[a, b] += wr; Wr[b, a] += wr
        for _, r in net.trafo.iterrows():
            if not r.get("in_service", True):
                continue
            a, b = self.idx[r["hv_bus"]], self.idx[r["lv_bus"]]
            A[a, b] = A[b, a] = 1.0
            x_pu = max(abs(float(r["vk_percent"])) / 100.0, 1e-3) * base / max(float(r["sn_mva"]), 1e-3)
            w = 1.0 / max(x_pu, 1e-3)
            W[a, b] += w; W[b, a] += w
            vkr = float(r.get("vkr_percent", 0.0)) or 0.1 * float(r["vk_percent"])
            r_pu = max(abs(vkr) / 100.0, 1e-3) * base / max(float(r["sn_mva"]), 1e-3)
            wr = 1.0 / max(r_pu, 1e-3)
            Wr[a, b] += wr; Wr[b, a] += wr
        d = A.sum(1)
        self.A_norm = (A / d[:, None]).astype(np.float32)     # plain mean aggregation
        dw = W.sum(1)
        self.A_phys = (W / dw[:, None]).astype(np.float32)    # susceptance-weighted (physics)
        dwr = Wr.sum(1)
        self.A_res = (Wr / dwr[:, None]).astype(np.float32)   # resistance-weighted (voltage/LinDistFlow)

        self.is_gen = np.zeros(n, np.float32)
        for b in net.gen["bus"].tolist():
            self.is_gen[self.idx[b]] = 1.0
        # Static generators do not control the voltage, so they count as injections,
        # not as generator buses. Their output is fixed, unless the OPF redispatches
        # them (case24): then every case has its own values.
        self.static_p = np.zeros(n, np.float32)
        self.static_q = np.zeros(n, np.float32)
        self.sgen_bus = {}
        for i, r in net.sgen[net.sgen["in_service"]].iterrows():
            if bool(r.get("controllable", False) == True):  # noqa: E712  (may be NaN)
                self.sgen_bus[i] = self.idx[r["bus"]]
                continue
            self.static_p[self.idx[r["bus"]]] += float(r["p_mw"]) * float(r["scaling"])
            self.static_q[self.idx[r["bus"]]] += float(r["q_mvar"]) * float(r["scaling"])
        self.is_slack = np.zeros(n, np.float32)
        for b in net.ext_grid["bus"].tolist():
            self.is_slack[self.idx[b]] = 1.0
        # load -> bus and gen -> bus incidence
        self.load_bus = {li: self.idx[b] for li, b in zip(net.load.index, net.load["bus"])}
        self.gen_bus = {gi: self.idx[b] for gi, b in zip(net.gen.index, net.gen["bus"])}
        # per-grid power scale (mean nominal load) makes power features
        # scale-invariant, so a model transfers across grids of very different size
        nl = net.load["p_mw"].abs()
        self.pscale = float(nl[nl > 0].mean()) if (nl > 0).any() else 1.0

    def features(self, row, use_vg: bool = True) -> np.ndarray:
        """Node feature matrix [N,6]: [Pd, Qd, Pg, Vg, is_gen, is_slack].

        Qd is net of static generators' reactive power, and Pg includes their
        active power. With ``use_vg=False`` the Vg column is zero everywhere.

        Including the dispatch (Pg, Vg) turns the task into a *learned power
        flow* -- a physical, grid-independent map from injections to voltages --
        which is what makes cross-topology transfer meaningful.
        """
        n = len(self.buses)
        Pd = np.zeros(n, np.float32); Qd = np.zeros(n, np.float32)
        Pg = np.zeros(n, np.float32); Vg = np.zeros(n, np.float32)
        for li, bi in self.load_bus.items():
            Pd[bi] += float(row.get(f"p_{li}", 0.0))
            Qd[bi] += float(row.get(f"q_{li}", 0.0))
        for gi, bi in self.gen_bus.items():
            Pg[bi] += float(row.get(f"pg_{gi}", 0.0))
            Vg[bi] = float(row.get(f"vg_{gi}", 0.0))
        for si, bi in self.sgen_bus.items():
            Pg[bi] += float(row[f"psg_{si}"])
            Qd[bi] -= float(row[f"qsg_{si}"])
        Pg += self.static_p
        Qd -= self.static_q
        if not use_vg:
            Vg[:] = 0.0
        s = self.pscale
        return np.stack([Pd / s, Qd / s, Pg / s, Vg, self.is_gen, self.is_slack], axis=1)

    def target(self, row) -> np.ndarray:
        return np.array([float(row[f"vm_{b}"]) for b in self.buses], np.float32)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model(in_feat=6, hidden=64, layers=3):
    import torch.nn as nn

    class GCN(nn.Module):
        def __init__(self):
            super().__init__()
            dims = [in_feat] + [hidden] * layers
            self.ws = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(layers))
            self.head = nn.Linear(hidden, 1)
            self.act = nn.ReLU()

        def forward(self, X, A):                        # X:[N,F]  A:[N,N]
            import torch
            h = X
            for w in self.ws:
                h = self.act(w(torch.matmul(A, h)))
            return self.head(h).squeeze(-1)             # [N]

    return GCN()


# --------------------------------------------------------------------------- #
# Feature standardisation (Pd, Qd only; role flags left as-is)
# --------------------------------------------------------------------------- #
NUM = 3   # first three columns (Pd, Qd, Pg) are standardised; Vg + flags kept


def fit_scaler(feature_list):
    allf = np.concatenate(feature_list, axis=0)
    mean = allf[:, :NUM].mean(0); std = allf[:, :NUM].std(0) + 1e-6
    return mean.astype(np.float32), std.astype(np.float32)


def apply_scaler(X, mean, std):
    X = X.copy(); X[:, :NUM] = (X[:, :NUM] - mean) / std
    return X
