# Learning Fast Surrogates for AC Optimal Power Flow

**A benchmark of four ML model families for AC optimal power flow on four grids (IEEE 14/30/118 and New England 39-bus), judged by real power flow, by every operating limit and by N-1 security. 100% Python, CPU only.**

AC Optimal Power Flow (AC-OPF) is the non-convex optimization that grid operators solve to dispatch generation at least cost while respecting Kirchhoff's laws and every operating limit. This project trains ML models to **predict the optimal dispatch directly from the demand vector**. An AC power flow then turns each prediction into a physical operating point, which is checked against the limits and screened against the loss of each line.

The study is written up in two papers: [`paper/OPF_ML_Paper.pdf`](paper/OPF_ML_Paper.pdf) (dispatch, security, graph networks) and [`paper/tmlr/OPF_transfer_TMLR.pdf`](paper/tmlr/OPF_transfer_TMLR.pdf) (which training grid transfers best).

> **Revised in December 2026.** A review of the July version found errors in the code and in the claims: generator limits were not checked, two outages on the 39-bus grid were not real, the speed-up left out the power flow, and the graph network was compared without the rule that beats it. The code is fixed and the results below were run again. [What changed](#what-changed-in-december-2026) lists every point. The July files are in [`docs/results/july_2026`](docs/results/july_2026).

---

## Results in short

1. **The cost is easy to copy.** Mean cost gaps to the optimum stay within @@GAPMAX@@%.
2. **The demand data are easier than they look.** All loads move together, so @@R_TOTAL@@
3. **Limits are the hard part.** @@R_LIMITS@@
4. **The real speed-up is modest.** With the power flow, the limit check and the repair of broken cases, a dispatch takes @@CHAINRANGE@@ less time than the solver on these small grids. The bare prediction is thousands of times faster, but it is not a usable dispatch.
5. **Security comes from the objective, not from the model.** Plain AC-OPF survives @@N1OPF39@@% of line outages on case39, and the surrogates copy that. A surrogate trained on security-constrained labels keeps their security.
6. **The graph network does not beat a simple rule.** It receives the optimal generator voltages as input, and copying and interpolating them does better on @@COPYWHERE@@.

## Accuracy and cost

Held-out test scenarios, each scored through an AC power flow. The last two rows per grid are references: a nearest-neighbour rule that sees total demand only, and XGBoost with total demand as an extra input.

@@MD_ACC@@

MAE in MW is not comparable across grids, because New England generators run at hundreds of MW. A negative gap is not a saving: a dispatch can only be cheaper than the optimum by breaking a limit.

<p align="center"><img src="docs/results/fig2_accuracy.png" width="60%"></p>

@@R_ACCNOTE@@

## Limits and speed

A violation counts above 0.001 pu of voltage, 0.5 percentage points of loading, 1 MW or 1 MVAr. "Voltage or loading" are the limits the July version checked. "Any limit" adds the reactive limits of the generators and the active power of the slack generator.

@@MD_FEAS@@

@@R_FEASNOTE@@

<p align="center"><img src="docs/results/fig4_violation_rate.png" width="80%"></p>

## N-1 security

Share of line outages after which voltages and loadings stay within limits, over every line whose loss does not split the grid. The prediction and the optimum face the same outages.

@@MD_N1@@

@@R_N1NOTE@@

### Security-constrained dispatch

`src/opfml/scdcopf.py` puts every branch outage into one quadratic program through LODF factors: `f_l + LODF[l,k]·f_k ≤ rate_l`. `src/opfml/corrective.py` also lets generators move after the outage. `scripts/14_security_ladder.py` runs all methods on the same operating points and checks each outage with an AC power flow:

@@MD_LADDER@@

@@R_LADDERNOTE@@

<p align="center"><img src="docs/results/fig9_security_ladder.png" width="70%"></p>

**case30.** The July version called this grid provably unsecurable. That held only for ratings cut by 10%. @@R_CASE30@@

### Learning the secure dispatch

`scripts/08_learn_secure_dispatch.py` trains one XGBoost model on security-constrained labels and one on plain AC-OPF labels (case39, @@LS_N@@ scenarios), then screens four dispatch sources on the same @@LS_M@@ test scenarios:

@@MD_LS@@

@@R_LSNOTE@@

<p align="center"><img src="docs/results/fig10_mlsc.png" width="52%"></p>

## Graph neural network

One network for grids of any size: it predicts the voltage of every bus from load, dispatch and the grid itself. `src/opfml/gnn2.py` adds depth, a global channel, the distance to the slack bus, and a role-mean starting point.

**Know what goes in.** The dispatch input includes the optimal generator voltages, so at generator buses the input is the answer. The table compares the network with two rules that use the same input and no training: *copy* the generator voltages (role mean elsewhere), and *interpolate* the other buses from their neighbours.

@@MD_REFS@@

@@R_REFSNOTE@@

<p align="center"><img src="docs/results/fig14_scale.png" width="80%"></p>

### Which training grid transfers best?

Trained on one grid at a time, the network's error on a new grid follows the similarity of the two grids' voltage levels (their *regime*) more closely than their size. The evidence is mixed in places, so all of it is here (`scripts/15_transfer_statistics.py`, July 2026 runs):

| Target grid | Training grids | Rank correlation with regime distance | ... with the untrained starting error | ... with size ratio |
|---|---:|---:|---:|---:|
| 118 buses | 6 | 0.83 | 0.83 | 0.60 |
| Illinois 200 | 7 | 0.96 | 1.00 | 0.46 |
| 300 buses | 8 | 0.12 | 0.64 | 0.64 |
| PEGASE 1,354 | 9 | 1.00 | 0.97 | 0.45 |

- Part of this is built in. The network starts from the training grid's mean voltages, and in 24 of these 30 pairs training ended **worse** than that starting point.
- A network without that starting point still follows regime (partial correlation 0.91 given size), and then size matters nearly as much (0.85 given regime).
- @@R_SELECTION@@

---

## The pipeline

```
 demand (Pd, Qd)                                  optimal dispatch
       │                                                 ▲
       ▼                                                 │
 ┌───────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────────┐
 │  sampling │─▶│  AC-OPF  │─▶│ ML model │─▶│  physics + N-1 layer │
 │ (loads)   │  │(PYPOWER, │  │ (4 fam.) │  │ PF · limits · repair │
 │           │  │ parallel)│  │          │  │        · N-1         │
 └───────────┘  └──────────┘  └──────────┘  └──────────────────────┘
```

| Stage | Module | Script |
|-------|--------|--------|
| Grids and their limits | `src/opfml/grids.py` | |
| Demand sampling, AC-OPF labels | `sampling.py`, `datagen.py` | 01 |
| Split, scaling, models (Linear/RF/XGB/MLP) | `dataset.py`, `models.py` | 02 |
| Power flow, limit checks, repair, metrics | `feasibility.py`, `evaluate.py` | 03 |
| Simple references for the dispatch | | 13 |
| N-1 screening (outages that split the grid left out) | `contingency.py` | 06 |
| Security-constrained DC-OPF, preventive and corrective | `scdcopf.py`, `corrective.py` | 07, 14 |
| Voltage control after an outage | `acsecurity.py` | 14 |
| Learned secure dispatch | | 08 |
| Is case30 securable? | | 16 |
| First attempt at security: tighter limits (did not work) | `scopf.py` | |
| Graph networks | `gnn.py`, `gnn2.py` | 09, 10, 11 |
| Voltage rules without training | `voltage_baselines.py` | 09, 10, 11 |
| Which source grid to train on | `gnn2.py` | 12, 15 |
| Figures | `plots.py` | 04, 05 |

---

## Quickstart

```bash
pip install -r requirements.txt      # requirements-tested.txt has the exact versions used here

python scripts/01_generate_data.py --grid case14 --n_samples 6000 --workers 4
python scripts/02_train.py         --grid case14
python scripts/03_evaluate.py      --grid case14
python scripts/13_dispatch_baselines.py --grid case14
python scripts/06_n1_security.py   --grid case14 --k 0      # 0 = every line
python scripts/05_paper_figures.py                          # cross-grid figures
```

`config/default.yaml` drives everything; override on the CLI or use `make all GRID=case30`. The smoke test takes about a minute:

```bash
python tests/test_smoke.py
```

## Reproducing the results

| Grid | Buses / generators | Scenarios drawn | Solved | No solution | `--n_samples` |
|---|---|---:|---:|---:|---:|
@@MD_DATA@@

Split 70/15/15 with a fixed seed. Scenarios without a solution lie at high demand, so on case30 and case39 the data stop short of the +20% they aim for. Data and models are not in the repository; `make all GRID=... WORKERS=...` builds them, `make security` runs the security study and `make transfer` the source-selection study. Times are in [`RUN_ON_MAC.md`](RUN_ON_MAC.md), and [`docs/results/README.md`](docs/results/README.md) says where each result file comes from.

> Solver note: labels come from pandapower's PYPOWER solver started from a power flow (`init="pf"`). case57 is left out because the solver does not converge on it even at nominal demand. A different pandapower version can shift the labels a little.

## Known limits

- **Easy data.** All loads rise and fall together. Real demand does not.
- **No real line ratings on case14 and case118.** Every branch is rated 9,900 MVA in the test files. PGLib-OPF has the same grids with realistic limits.
- **Security covers single line outages at normal ratings.** No generator or transformer outages, no ramping over time.
- **Security-constrained labels ignore voltage.** @@R_VOLTLIMIT@@
- **The graph network needs the optimal generator voltages as input.** @@R_NOVG@@
- **Small and slow by today's standards.** Four grids up to 118 buses for the dispatch, one open-source solver, one machine.

## What changed in December 2026

| July 2026 | Now |
|---|---|
| 0% violations on case118 | Reactive limits were not checked. @@C_REACT@@ |
| 33–61% violations on case30 and case39 | Counted without a tolerance. Voltage and loading: @@C_NETRANGE@@. All limits: @@C_ANYRANGE@@ |
| Feasibility is only weakly related to accuracy | @@C_FEASACC@@ |
| Speed-up 10³–10⁶ | Bare prediction in a batch. The whole chain: @@CHAINRANGE@@ |
| N-1 compared on 20 random outages, not the same ones for both sides | Every line, the same for both |
| Security-constrained dispatch 90%, +14% cost | Two of its outages were not real: rounding hid that they split the grid. Now @@LAD_DC_T@@% and +@@LAD_DC_C@@% |
| Security meant "no overload" | Voltage is reported next to it. As shipped, one generator setpoint of case39 lies above its bus limit; it is clipped now |
| case30 "provably unsecurable" | True only with ratings cut by 10%. See above |
| The learned secure dispatch "inherits 89% of the solver's security" | It keeps @@LS_SC_T@@% against @@LS_SOLVER_T@@% for the solver |
| The graph network is "excellent" and beats the baseline | It beats a role mean. Rules that use its voltage input do better on @@COPYWHERE@@ |
| Beats the baseline on 1,354 buses | Level with it (22.51 against 22.54, interval of the difference includes zero) |
| "Regime, not scale" | Regime more than scale, with the exceptions above. The 0.14 for size was six grids; nine give 0.45 |
| `selection_bestk.json` | Was a quick test run. It is replaced by the full run, and quick runs now write their own file |
| Results without a script | Scripts 13 to 16 added. Without a script still: some July transfer figures (see `docs/results/README.md`) |

## Repository layout

```
opf-ml-surrogate/
├── config/default.yaml
├── scripts/                  # 01–16, see the pipeline table
├── src/opfml/                # library
├── tests/test_smoke.py       # 11 checks: pipeline, LODF, outages, limits, voltage rules
├── docs/results/             # result files and figures; july_2026/ holds the first version
├── docs/audit/               # self-audit of July 2026 (PDF + DOCX)
├── paper/                    # both papers: PDF, LaTeX source, figures
└── requirements.txt · requirements-tested.txt · pyproject.toml · Makefile · LICENSE
```

## License

MIT © 2026 Kazmir Fahrier
