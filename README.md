# Learning Fast Surrogates for AC Optimal Power Flow

**A physics- and security-grounded benchmark of four ML model families for AC-OPF on four grids (IEEE 14/30/118 + New England 39-bus) — 100% Python, 16,260 solved scenarios, reproducible from the command line.**

AC Optimal Power Flow (AC-OPF) is the non-convex optimization grid operators solve to dispatch generation at least cost while respecting Kirchhoff's laws and every operating limit. It is solved thousands of times a day, yet a single solve is slow. This project trains ML models to **predict the optimal dispatch directly from the demand vector**, then runs a physics layer (AC power flow + optional OPF warm-start) so every prediction becomes a *physically consistent, constraint-checked* operating point — and screens it against **N-1 single-line contingencies**. The result is near-optimal dispatch **orders of magnitude faster** than the solver.

The full study is written up in the **paper** (`paper/`); this README summarizes the headline results, all produced by the code here.

---

## Headline results (2,100 → 16,260 solved scenarios)

Four models on four grids, every prediction scored through a real AC power flow.

**Accuracy & optimality** (held-out test set):

| Grid | Model | Setpoint MAE (MW) | Mean opt. gap | P95 opt. gap |
|------|-------|------------------:|--------------:|-------------:|
| case14 | **XGBoost** | **0.094** | **0.0001 %** | 0.0005 % |
| case14 | Linear | 0.792 | 0.0028 % | 0.0105 % |
| case30 | XGBoost | 0.229 | −0.047 % | 0.107 % |
| case39 | XGBoost | 2.165 | −0.030 % | 0.086 % |
| case118 | XGBoost | 0.230 | 0.0014 % | 0.0048 % |
| case118 | MLP | 0.352 | 0.0061 % | 0.0176 % |

(MAE in MW isn't comparable across grids — New England generators are hundreds of MW; the optimality gap is the fair cross-grid metric. Full numbers: [`docs/results/ALL_results.csv`](docs/results/ALL_results.csv).)

**Feasibility, speed & N-1 security** (N-1 = fraction of *non-islanding* single-line outages survived):

| Grid | Violation rate | Speed-up | N-1 secure: best ML vs OPF | Islanding |
|------|---------------:|---------:|:---------------------------|----------:|
| case14 | 0 % | 10³–10⁶× | 100% vs 100% | 0 % |
| case30 | 33–53 % | 10³–10⁶× | 53% vs 37% (linear ahead) | 8.6 % |
| case39 | 51–61 % | 10³–10⁶× | 43% vs 43% | 5.7 % |
| case118 | 0 % | 10³–10⁶× | 92% vs 91% | 4.0 % |

> These N-1 numbers were **corrected during an audit** (`docs/audit/`): the original metric counted islanding outages as insecurity and cascaded into spurious divergence, badly understating security.

### Security-constrained OPF (the real fix for N-1)

A proper **SC-DCOPF** (`src/opfml/scdcopf.py`) enforces post-contingency line flows *explicitly* via LODF: `f_l + LODF[l,k]·f_k ≤ rate_l` becomes a set of linear constraints in one QP. Unlike naive branch derating (which failed), this works:

<p align="center"><img src="docs/results/fig9_scdcopf.png" width="52%"></p>

On the flexible 39-bus grid it raises AC N-1 thermal security **58% → 90%** (+14% cost). On the thermally tight 30-bus grid the strict N-1 LP is *infeasible* — a rigorous proof that some standard grids are unsecurable by active-power redispatch and need reactive support or reinforcement. Reproduce with `python scripts/07_scdcopf_demo.py --grid case39`.

**Corrective SC-DCOPF** (`src/opfml/corrective.py`) goes further — it allows post-contingency redispatch within ramp limits, and lifts case39 to **100%** N-1 thermal security (58% → 90% preventive → 100% corrective). case30 stays unsecurable even with *unlimited* corrective ramp, a definitive proof it needs network reinforcement.

**AC voltage security** (`src/opfml/acsecurity.py`) handles the complementary nonlinear half. Measuring *full* AC N-1 (thermal **and** voltage) shows case118's insecurity is entirely voltage-driven; a corrective reactive re-dispatch (freeze active power, re-optimise voltage/Q per contingency) closes it **91% → 100%**. Thermal security (SC-DCOPF) and voltage security (corrective reactive control) are the two complementary halves of AC N-1.

**Consolidated security ladder** (robust over *n* operating points, each screening every non-islanding contingency):

| Grid | Security lever | AC N-1 secure | n |
|------|----------------|--------------:|--:|
| case39 | base AC-OPF (thermal) | 57% | 24 |
| case39 | preventive SC-DCOPF | 88% | 19 |
| case39 | **corrective SC-DCOPF** | **100%** | 15 |
| case118 | base AC-OPF (full) | 91% | 12 |
| case118 | **+ corrective voltage** | **100%** | 12 |
| case30 | any redispatch | *unsecurable* | — |

### Graph neural network surrogate (topology transfer)

A GNN (`src/opfml/gnn.py`) predicts *per-bus* voltage from load + dispatch + the network graph, so one model applies to grids of any size. **In-grid it is excellent** — 4.8 mV-pu voltage MAE on held-out case118, **54% better** than a per-role-mean baseline.

**Same-scale transfer with physics.** A plain topology GCN does *not* transfer (20.9 mV-pu on an unseen grid, worse than the 17.6 baseline). But power flow is governed by line impedances — so weighting each message by **branch susceptance** (1/reactance) instead of raw topology encodes the electrical coupling. This physics-informed operator (`A_phys`) **does transfer: 16.6 mV-pu, beating the baseline** where the plain GCN failed. Reproduce with `python scripts/09_gnn_transfer.py`.

**Out-of-scale transfer (train small, deploy big).** The harder test: train *only* on the 14/30/39-bus grids and apply the model zero-shot to case118, **3–8× larger** than anything seen. Here both the plain and physics GCNs collapse (≈40 mV-pu, far worse than the 12.6 role-mean baseline) — voltage response is a *global* (inverse-Laplacian) operator a shallow local GNN can't represent out-of-scale. A **scale-robust GNN** (`src/opfml/gnn2.py`) fixes it with depth, a **global-context channel**, a **slack-distance positional encoding**, and a **residual-over-baseline** target: a single model reaches parity (13.4 mV-pu) and a **5-seed ensemble beats the baseline — 10.5 vs 12.6 mV-pu (−17%)**, the first config to cross it out-of-scale. Ablations confirm every ingredient helps. Reproduce with `python scripts/10_gnn_scale.py --mode headline` (and `--mode ablation` / `--mode depth`).

| Out-of-scale: train {14,30,39} → test case118 | single (mean±sd) | ensemble |
|---|---:|---:|
| role-mean baseline | — | 12.6 |
| plain topology GCN | 39.2 ± 13.4 | 30.7 |
| physics (susceptance) GCN | 40.0 ± 10.9 | 38.2 |
| **scale-robust GNN + pos. enc. (ours)** | **13.4 ± 1.2** | **10.5** |

**The frontier — a second, harder target (case300).** Pushed 8× further (train 14/30/39 → test the stressed 300-bus system, matched 0.90–1.10 band), the scale-robust GNN still *crushes* the naive GNNs (plain 38.8, physics 48.2 → scale-robust **30.3**, ens 29.0) but does **not** beat the strong role-mean baseline (26.2). An edge-conditioned variant with a resistance operator (LinDistFlow ΔV≈rP+xQ) and per-operator attention doesn't help either (30.6/33.6) — so the residual barrier is **training-data scale/diversity, not model capacity**. Reproduce with `python scripts/11_edge_scale.py --test case300 --data data/{grid}_wb.parquet`.

**The frontier is a data-scale gradient, not a wall — and we cross it.** Holding the case300 test fixed and growing the *largest training grid* (max 30 → 39 → 118 → **200** buses, adding the ACTIVSg-200 grid), the out-of-scale error falls monotonically and the gap above the baseline collapses **+6.2 → +4.2 → +1.1 → −0.6 mV-pu** — at a 200-bus training ceiling the model **crosses and beats** the baseline (26.1 vs 26.7), with per-seed spread down to ±0.2. The baseline is flat from the 39-bus step on, so the gain is the model exploiting larger training grids.

| training grids (max bus) | case300 MAE (ens) | baseline | gap |
|---|---:|---:|---:|
| 14+30 (30) | 42.0 | 35.8 | +6.2 |
| 14+30+39 (39) | 30.6 | 26.4 | +4.2 |
| 14+30+39+118 (118) | 27.6 | 26.5 | +1.1 |
| 14+30+39+118+**IL200** (200) | **26.1** | 26.7 | **−0.6 (beats)** |

Reproduce the crossing by varying `--train`: `python scripts/11_edge_scale.py --test case300 --train case14 case30 case39 case118 case_illinois200 --data data/{grid}_wb.parquet`.

**PEGASE scale — it beats the baseline out to 1354 buses.** The largest jump: train only on grids ≤200 buses and test zero-shot on the **1354-bus PEGASE grid** (6.8× out-of-scale). The scale-robust GNN still beats the role-mean baseline (ensemble **22.5 vs 23.0 mV-pu**). Across three targets spanning 118 → 300 → 1354 buses the method **meets or beats the baseline at every scale tested** (−17% / −2% / −2%). Honest caveat: margins narrow to ~2% at extreme scale, and adding a 300-bus training grid *didn't* help the 1354 target (it shifted the prior) — which training grids help depends on regime alignment, not raw scale.

**What makes a training grid useful? Regime, not scale (a predictive rule).** Training on each grid *individually* and testing on case1354, transfer error spans 4× (18→71 mV-pu) — and it's predicted **almost perfectly by the grid's operating-regime distance to the target** (voltage-distribution |Δmean|+|Δstd|; **Spearman ρ=1.00**) and **not at all by scale** (bus-count proximity; **ρ=0.14**). The size-closest grid (case300) is among the *worst*; case118/case39 — 11–35× smaller — are the *best*. This gives a **training-free selection rule** (`opfml/gnn2.prior_selection_score`): score candidates by the role-mean-prior MAE they induce on a few target snapshots, pick the lowest. Selecting the two regime-closest grids {case39,case118} **beats** selecting the two scale-closest {IL200,case300} by **29%** (18.8 vs 26.4 mV-pu) — same model, same budget, only the grid choice differs.

**It generalizes to a second target (and how cheap the score can be).** Repeating the study with **case300** as the target: scale stays an unreliable predictor (its rank correlation *flips* between targets, +0.14 vs +0.70), while the **prior-transfer error** (a grid's role-mean-prior MAE on the target) stays strong (r=0.96). Pooling **both targets, 11 grid–target pairs**: prior-transfer error predicts actual transfer at **Pearson 0.99**, scale at **0.11**. Honest boundary: a *fully* OPF-free proxy (`opfml/gnn2.pf_regime_proxy`, a power flow with generators at the upper voltage bound) recovers selection for clustered-regime targets (case1354, ρ=0.83) but degrades for wide-spread ones (case300, ρ=0.30), and a setpoint-sweep variant doesn't rescue it (pooled ρ=0.61) — the ceiling is fundamental, since OPF's voltage level/spread follow from cost/constraints a power flow never sees (e.g. case30's low-voltage optimum). **But you only need one solve:** scoring candidates on just **k=1 target OPF snapshot** already predicts transfer at **Pearson 0.98** and saturates immediately (vs 0.67 for the best zero-OPF proxy). So regime-based selection costs essentially a single target OPF solve — negligible next to training a surrogate.

### Learning the secure dispatch (the capstone)

Can a fast surrogate *learn* the secure dispatch? Train one XGBoost on SC-DCOPF labels and one on base AC-OPF labels, then compare AC N-1 thermal security on the case39 test set:

<p align="center"><img src="docs/results/fig10_mlsc.png" width="52%"></p>

| Dispatch source | AC N-1 thermal security |
|-----------------|------------------------:|
| base AC-OPF | 51 % |
| surrogate trained on base OPF | 53 % |
| SC-DCOPF solver | 90 % |
| **surrogate trained on SC-DCOPF** | **89 %** |

The SC-trained surrogate **inherits 89% of the solver's security** (vs 51% baseline) while running in microseconds instead of solving a per-instance QP — the secure dispatch is learnable. Reproduce with `python scripts/08_learn_secure_dispatch.py --grid case39`.

<p align="center">
  <img src="docs/results/fig2_accuracy.png" width="49%">
  <img src="docs/results/fig8_n1_security.png" width="49%">
</p>

**Four findings.** (1) Near-optimal dispatch is learnable — mean optimality gaps stay within ±0.16% across all four grids. (2) XGBoost is most accurate everywhere; the MLP is best *per unit of latency* (sub-microsecond inference). (3) **Feasibility is only weakly correlated with regression accuracy** — on the stress grids, lower-error models sometimes violate limits *more* — and a ~0.1 s warm-started OPF restores feasibility at ~zero cost. (4) **N-1 security is a property of the objective, not the model**: plain AC-OPF is only 16–65% N-1 secure on the larger grids, so the surrogates inherit that — and because they produce smoother dispatches, they are sometimes *more* N-1 secure than the optimum they imitate.

---

## The pipeline

```
 demand (Pd, Qd)                                  optimal dispatch
       │                                                 ▲
       ▼                                                 │
 ┌───────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────────┐
 │  sampling │─▶│  AC-OPF  │─▶│ ML model │─▶│  physics + N-1 layer │
 │ (loads)   │  │(PYPOWER, │  │ (4 fam.) │  │  PF · restore · N-1  │
 │           │  │ parallel)│  │          │  │                      │
 └───────────┘  └──────────┘  └──────────┘  └──────────────────────┘
```

| Stage | Module |
|-------|--------|
| Grids (incl. case39) | `src/opfml/grids.py` |
| Sampling | `src/opfml/sampling.py` |
| Ground truth (AC-OPF) | `src/opfml/datagen.py` |
| Split + scaling | `src/opfml/dataset.py` |
| Models (Linear/RF/XGB/MLP) | `src/opfml/models.py` |
| Physics + feasibility restore | `src/opfml/feasibility.py` |
| **N-1 contingency screening** (islanding-aware) | `src/opfml/contingency.py` |
| **Security-constrained DC-OPF** (LODF/QP) | `src/opfml/scdcopf.py` |
| **Corrective SC-DCOPF** (post-contingency redispatch) | `src/opfml/corrective.py` |
| **AC voltage security** (corrective reactive control) | `src/opfml/acsecurity.py` |
| **Graph neural network** (topology-aware voltage surrogate) | `src/opfml/gnn.py` |
| Preventive SC-OPF (iterative derating) | `src/opfml/scopf.py` |
| Metrics (gap/feas/N-1/speed) | `src/opfml/evaluate.py` |
| Figures | `src/opfml/plots.py` |

---

## Quickstart

```bash
pip install -r requirements.txt

python scripts/01_generate_data.py --grid case14 --n_samples 6000
python scripts/02_train.py         --grid case14
python scripts/03_evaluate.py      --grid case14
python scripts/06_n1_security.py   --grid case14
python scripts/05_paper_figures.py            # cross-grid figures
```

`config/default.yaml` drives everything; override on the CLI or use `make all GRID=case30`. A fast end-to-end smoke test runs in seconds:

```bash
python tests/test_smoke.py
```

## Reproducing the paper

The study used case14 (6000), case30 (3260), case39 (4000), case118 (3000), split 70/15/15, four models each, plus N-1 screening. Run `01→03` and `06` for each grid, then `05_paper_figures.py`.

> Solver note: AC-OPF ground truth uses pandapower's PYPOWER solver warm-started from a power flow (`init="pf"`). case57 is omitted — PYPOWER's OPF fails to converge on it even at nominal; the 39-bus New England system fills the medium-large range.

---

## Repository layout

```
opf-ml-surrogate/
├── config/default.yaml
├── scripts/                  # 01 data · 02 train · 03 eval · 04/05 figs · 06 N-1 · 07 SC-DCOPF · 08 learn-secure · 09 GNN transfer · 10 out-of-scale GNN · 11 case300 + edge GNN
├── src/opfml/                # library (incl. contingency.py)
├── tests/test_smoke.py
├── docs/results/             # real results CSVs + 8 figures (rendered above)
├── docs/audit/               # independent audit report (PDF + DOCX)
├── paper/                    # PDF, DOCX, IEEEtran LaTeX source + figures
└── requirements.txt · pyproject.toml · Makefile · LICENSE
```

## License

MIT © 2026 Kazmir Fahrier
