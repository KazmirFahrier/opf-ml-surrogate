# Learning Fast Surrogates for AC Optimal Power Flow

**A benchmark of four ML model families for AC optimal power flow on four grids (IEEE 14/30/118 and New England 39-bus), judged by real power flow, by every operating limit and by N-1 security. 100% Python, CPU only.**

AC Optimal Power Flow (AC-OPF) is the non-convex optimization that grid operators solve to dispatch generation at least cost while respecting Kirchhoff's laws and every operating limit. This project trains ML models to **predict the optimal dispatch directly from the demand vector**. An AC power flow then turns each prediction into a physical operating point, which is checked against the limits and screened against the loss of each line.

The study is written up in two papers: [`paper/OPF_ML_Paper.pdf`](paper/OPF_ML_Paper.pdf) (dispatch, security, graph networks) and [`paper/tmlr/OPF_transfer_TMLR.pdf`](paper/tmlr/OPF_transfer_TMLR.pdf) (which training grid transfers best).

> **Revised in December 2026.** A review of the July version found errors in the code and in the claims: the limits of the generators were not checked, the secure dispatch used a slack generator without any limit, two outages on the 39-bus grid were not real, the speed-up left out the power flow, and the graph network was compared without the rule that beats it. The code is fixed and the results below were run again. [What changed](#what-changed-in-december-2026) lists every point. The July files are in [`docs/results/july_2026`](docs/results/july_2026).

---

## Results in short

1. **The cost is easy to copy.** Mean cost gaps to the optimum stay within 0.13%.
2. **The demand data are easier than they look.** All loads move together, so on case39 a rule that sees nothing but total demand (0.85 MW) beats every model (2.4 to 14 MW), and on case118 it beats every model but XGBoost (0.30 against 0.28 MW). Given the totals of active and reactive demand as two extra inputs, XGBoost makes 16 to 77% smaller errors.
3. **Limits are the hard part.** Voltages and line loadings mostly stay within limits, but 32 to 97% of the predicted dispatches on case39 and case118 ask some generator for more reactive power than it has. Those cases have to go back to the solver.
4. **The real speed-up is modest.** With the power flow, the limit check and the repair of broken cases, the whole chain is 1 to 11 times as fast as the solver on these small grids. The bare prediction is hundreds to millions of times faster in a large batch, but it is not a usable dispatch.
5. **Security comes from the objective, not from the model.** Plain AC-OPF survives 49% of line outages on case39, and the surrogates copy that. A surrogate trained on security-constrained labels keeps their security.
6. **The graph network does not beat a simple rule.** It receives the optimal generator voltages as input. On all five grids it was not trained on (39 to 1,354 buses), a rule that only copies or interpolates them has a lower error.

## Accuracy and cost

Held-out test scenarios, each scored through an AC power flow. The last two rows per grid are references: a nearest-neighbour rule that sees total demand only, and XGBoost with total active and total reactive demand as two extra inputs.

| Grid | Model | Error of P (MW) | Error of V (10⁻³ pu) | Mean cost gap | 95th percentile |
|---|---|---:|---:|---:|---:|
| case14 | Linear | 1.28 | 0.09 | +0.007% | +0.023% |
| case14 | Random forest | 0.203 | 0.02 | +0.001% | +0.003% |
| case14 | XGBoost | 0.12 | 0.01 | +0.000% | +0.001% |
| case14 | Neural network | 0.224 | 0.02 | +0.001% | +0.004% |
| case14 | Total demand only | 0.267 | 0.07 | +0.000% | +0.001% |
| case14 | XGBoost + total demand | 0.0538 | 0.01 | +0.000% | +0.000% |
| case30 | Linear | 1.76 | 4.30 | −0.120% | +0.237% |
| case30 | Random forest | 0.322 | 0.66 | −0.007% | +0.204% |
| case30 | XGBoost | 0.23 | 0.53 | −0.021% | +0.056% |
| case30 | Neural network | 0.365 | 0.83 | −0.014% | +0.201% |
| case30 | Total demand only | 1.21 | 3.64 | −0.101% | +0.527% |
| case30 | XGBoost + total demand | 0.193 | 0.50 | −0.011% | +0.052% |
| case39 | Linear | 14.1 | 1.64 | −0.043% | +0.198% |
| case39 | Random forest | 2.88 | 0.51 | −0.024% | +0.132% |
| case39 | XGBoost | 2.41 | 0.35 | −0.016% | +0.074% |
| case39 | Neural network | 2.55 | 0.35 | −0.012% | +0.054% |
| case39 | Total demand only | 0.853 | 0.55 | −0.003% | +0.014% |
| case39 | XGBoost + total demand | 0.562 | 0.22 | −0.002% | +0.029% |
| case118 | Linear | 1.71 | 0.35 | +0.037% | +0.258% |
| case118 | Random forest | 0.427 | 0.19 | +0.007% | +0.028% |
| case118 | XGBoost | 0.28 | 0.09 | +0.002% | +0.008% |
| case118 | Neural network | 0.474 | 0.49 | +0.012% | +0.032% |
| case118 | Total demand only | 0.302 | 0.20 | +0.001% | +0.002% |
| case118 | XGBoost + total demand | 0.156 | 0.08 | +0.000% | +0.001% |

MAE in MW is not comparable across grids, because New England generators run at hundreds of MW. A negative gap is not a saving: a dispatch can only be cheaper than the optimum by breaking a limit.

<p align="center"><img src="docs/results/fig2_accuracy.png" width="60%"></p>

XGBoost is the most accurate on every grid. The models are not tuned and were trained with one seed each, so small differences between the three non-linear ones mean little. The neural network shows how much one training can matter: an earlier training with another seed gave 2.89 MW instead of 2.55 on case39, and 66% instead of 54% of its dispatches broke a limit.

## Limits and speed

A violation counts above 0.001 pu of voltage, 0.5 percentage points of loading, 1 MW or 1 MVAr. "Voltage or loading" are the limits the July version checked. "Any limit" adds the reactive limits of the generators and the active power of the slack generator.

| Grid | Model | Voltage or loading | Any limit | Largest reactive excess (MVAr) | Bare prediction, batch | Whole chain |
|---|---|---:|---:|---:|---:|---:|
| case14 | Linear | 0% | 0% | 0.0 | 2,852,189× | 11× |
| case14 | Random forest | 0% | 0% | 0.6 | 2,079× | 6.2× |
| case14 | XGBoost | 0% | 0% | 0.4 | 1,112× | 10× |
| case14 | Neural network | 0% | 0% | 0.6 | 161,340× | 11× |
| case30 | Linear | 20% | 20% | 0.1 | 1,530,638× | 3.4× |
| case30 | Random forest | 5% | 5% | 1.6 | 1,412× | 4.9× |
| case30 | XGBoost | 5% | 5% | 1.9 | 692× | 6.7× |
| case30 | Neural network | 11% | 11% | 1.1 | 98,015× | 4.8× |
| case39 | Linear | 7% | 52% | 38.6 | 2,116,470× | 2.1× |
| case39 | Random forest | 6% | 53% | 12.2 | 3,090× | 1.9× |
| case39 | XGBoost | 5% | 41% | 7.8 | 745× | 2.5× |
| case39 | Neural network | 1% | 54% | 6.4 | 158,554× | 2.1× |
| case118 | Linear | 0% | 42% | 10.1 | 815,847× | 2.4× |
| case118 | Random forest | 0% | 87% | 7.9 | 2,347× | 1.2× |
| case118 | XGBoost | 0% | 36% | 4.6 | 156× | 2.3× |
| case118 | Neural network | 0% | 97% | 213.4 | 147,377× | 1.1× |

The zeros on case14 and case118 say nothing about overloads, because those files rate every branch at 9,900 MVA. Counted without the tolerance, 23 to 64% of the dispatches on case30 and case39 would break a voltage or loading limit, mostly by amounts of solver size: the optimum itself lies on its limits. The whole chain is one prediction, one power flow, and a new AC-OPF for every case that breaks any limit.

<p align="center"><img src="docs/results/fig4_violation_rate.png" width="80%"></p>

## N-1 security

Share of line outages after which voltages and loadings stay within limits, over every line whose loss does not split the grid. The prediction and the optimum face the same outages.

| Grid | Optimum | Linear | Random forest | XGBoost | Neural network | Lines that split the grid |
|---|---:|---:|---:|---:|---:|---:|
| case14 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| case30 | 75.1% | 72.7% | 75.2% | 74.8% | 71.2% | 7.3% |
| case39 | 48.7% | 47.8% | 47.1% | 47.0% | 48.8% | 5.7% |
| case118 | 96.4% | 96.3% | 96.4% | 96.4% | 96.4% | 4.0% |

The predictions are about as secure as the optimum they copy. The largest difference is 3.8 points (neural network, case30), with an interval that includes zero, and only the random forest on case39 is below the optimum by more than the sampling error. The averages depend on the demand levels in the sample: on case30 the optimum survives 95% of outages at 80% of nominal demand and 21% at 103%. On case14 and case118 only voltages can fail.

### Security-constrained dispatch

`src/opfml/scdcopf.py` puts every branch outage into one quadratic program through LODF factors: `f_l + LODF[l,k]·f_k ≤ rate_l`. `src/opfml/corrective.py` also lets generators move after the outage. `scripts/14_security_ladder.py` runs all methods on the same operating points and checks each outage with an AC power flow:

| Grid | Method | No overload | ... and voltages in band | Extra cost |
|---|---|---:|---:|---:|
| case39 (23 points) | AC-OPF optimum | 59.9% | 43.7% |  |
| case39 (23 points) | Preventive, voltages as shipped | 79.8% | 0.0% | +8.7% |
| case39 (23 points) | Preventive | 79.8% | 70.0% | +8.7% |
| case39 (23 points) | Preventive + voltage control after the outage | 79.8% | 79.3% | +8.7% |
| case39 (23 points) | Corrective | 93.7% | 84.8% | +1.3% |
| case118 (8 points) | AC-OPF optimum | 100.0% | 96.4% |  |
| case118 (8 points) | Preventive, voltages as shipped | 100.0% | 93.8% | +1.5% |
| case118 (8 points) | Preventive | 100.0% | 93.8% | +1.5% |
| case118 (8 points) | Preventive + voltage control after the outage | 100.0% | 99.4% | +1.5% |
| case118 (8 points) | Corrective | 100.0% | 93.8% | +1.5% |

The points lie within 7% of nominal demand, and demand decides the result: on case39 the preventive dispatch survives 94% of outages at 93% of nominal demand and 64% at 106%. One of the 24 points (107.4% of demand) has no solution: the intact grid cannot stay below 90% of its ratings while 1.5% of demand is held back on the slack generator for the losses. Without that reserve it can. Generator limits after an outage are not part of these shares. Counting them too, 1% (optimum), 10% (preventive) and 28% (corrective) of the outages pass on case39, because the screen holds every generator voltage whatever reactive power that takes.

These dispatches do not pass the limit check used for the models above, because the DC programs do not see reactive power. Before any outage, some generator on case39 is over its reactive limit at 22 of the 23 points with the preventive dispatch (by 6.7 MVAr on average) and at 14 with the corrective one. On case118 it is all 8 points for both.

The +1.3% of the corrective dispatch is not a price of security. The DC program with the same 90% ratings and no outages costs just as much, because moving generators after an outage is free in the program. Added in this order, the DC model costs 0.4%, the 90% ratings 0.9% and the outages of the preventive dispatch 7.4%. Another order gives another split.

On case118 no line has a real rating, so there is nothing for the program to secure: it returns the DC optimum, the +1.5% is the price of the DC model, and only the voltage column means anything.

<p align="center"><img src="docs/results/fig9_security_ladder.png" width="70%"></p>

**case30.** The July version called this grid provably unsecurable. That held only for ratings cut by 10%. `scripts/16_case30_feasibility.py` checks it both ways. In the DC model with full ratings a dispatch exists at nominal demand whose worst loading after any outage is 94%; at 110% demand the best possible is 103%. In the AC model, an OPF after each outage finds a solution for 35 of the 38 outages, and none for the loss of lines 5-7, 26-27 and 7-27 (buses numbered from 0). A solver that finds nothing is evidence, not a proof.

### Learning the secure dispatch

`scripts/08_learn_secure_dispatch.py` trains one XGBoost model on security-constrained labels and one on plain AC-OPF labels (case39, 1,300 scenarios, 1,164 of them with a solution), then screens four dispatch sources on the same 60 test scenarios. A solution need not be secure, because the program may leave an overload at a price:

| Dispatch source | No overload | ... and voltages in band |
|---|---:|---:|
| AC-OPF solver | 68.1% | 39.1% |
| Surrogate trained on AC-OPF | 69.1% | 39.8% |
| Security-constrained solver | 90.6% | 50.5% |
| Surrogate trained on security-constrained labels | 90.4% | 51.2% |

The model keeps what its labels contain. These scenarios cover demand from 80% of nominal, so the shares are higher than in the table above and only comparable with each other. All four sources set active power only; the fixed voltage setpoints of the grid file are too high at low demand, which is what the second column mostly shows.

<p align="center"><img src="docs/results/fig10_mlsc.png" width="52%"></p>

## Graph neural network

One network for grids of any size: it predicts the voltage of every bus from load, dispatch and the grid itself. `src/opfml/gnn2.py` adds depth, a global channel, the distance to the slack bus, and a role-mean starting point.

**Know what goes in.** The dispatch input includes the optimal generator voltages, so at generator buses the input is the answer. The table compares the network with two rules that use the same input and no training: *copy* the generator voltages (role mean elsewhere), and *interpolate* the other buses from their neighbours.

| Tested on | Trained on | Role mean | Copy | Interpolate | Network, one model | Network, 5 averaged | ... without generator voltages |
|---|---|---:|---:|---:|---:|---:|---:|
| case118 | 14, 30, 39 | 14.2 | 8.3 | **5.3** | 17.1 ± 3.9 | 12.4 | 12.5 |
| case300 | 14, 30, 39 | 26.5 | **19.6** | 23.2 | 30.5 ± 2.4 | 28.9 | 28.9 |
| case300 | 14, 30, 39, 118, Illinois 200 | 26.6 | **21.0** | 23.2 | 26.1 ± 0.4 | 25.6 | 25.5 |

Average voltage error in thousandths of a per-unit; five training seeds. One of the two rules has the lowest error in every row. The network beats the role mean on case118 only as an average of five. On case300 it does not with three training grids. With five, even the single network is slightly better (26.1 against 26.6). Without the generator voltages among its inputs it does equally well, so it was not using the answer it was given. Five seeds are few: in July the distance to the slack bus helped on case118 (13.4 without it, 10.5 with it), now the network without it is slightly better (11.4 against 12.4). A variant that reads the resistance and reactance of each line is no better on case300 (three training grids): 30.8 with attention and 31.1 without, against 30.5 here. Averaged over five they reach 28.8 and 28.3, against 28.9. None beats the role mean (26.5).

<p align="center"><img src="docs/results/fig14_scale.png" width="80%"></p>

### Which training grid transfers best?

Trained on one grid at a time, the network's error on a new grid follows the similarity of the two grids' voltage levels (their *regime*) more closely than their size, on three of the four targets. The evidence is mixed in places, so all of it is here, each time as July 2026 / December 2026. The December runs use new scenarios and the corrected code. `scripts/15_transfer_statistics.py` computes the values, except two: the July regime values for 118 buses and Illinois 200 (0.83 and 0.96) come from `fourtarget_stats.json`, and the data to repeat them were not kept.

| Target grid | Training grids | Rank correlation with regime distance | ... with the untrained starting error | ... with size ratio |
|---|---:|---:|---:|---:|
| 118 buses | 6 | 0.83 / 0.71 | 0.83 / 0.71 | 0.60 / 0.37 |
| Illinois 200 | 7 | 0.96 / 0.79 | 1.00 / 0.89 | 0.46 / 0.25 |
| 300 buses | 8 | 0.12 / 0.21 | 0.64 / 0.86 | 0.64 / 0.43 |
| PEGASE 1,354 | 9 | 1.00 / 0.98 | 0.97 / 0.93 | 0.45 / 0.50 |

- Part of this is built in. The network starts from the training grid's mean voltages, and training ended **worse** than that starting point in 24 of the 30 pairs in July and 20 in December. The average change was +2.6 and +2.5, in 0.001 pu.
- A network without that starting point still follows regime (partial correlation 0.91 given size), and then size matters nearly as much (0.85 given regime). This test is from July only. With the starting point the December values are 0.83 and 0.27.
- Choosing a training grid by score (how far its usual voltages are from solved cases of the target, 100 of them here) cost at most 3.4 on the four targets, in 0.001 pu above the best single grid. Choosing the largest grid cost at most 1.7 on three of them and 14.6 on the 1,354-bus grid. An average training grid costs 6.4 to 17.7. The score picked the best grid twice, the second best once and the third best once (December 2026, `selection_bestk.json`).
- **Not run again:** combinations of two or three training grids. The July result for them used the uncorrected code, so nothing is claimed about them here. `--kmax 3` in script 12 runs them.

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
| Security-constrained DC-OPF (Clarabel QP), preventive and corrective | `scdcopf.py`, `corrective.py` | 07, 14 |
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

| Grid | Buses / generators | Scenarios drawn | Solved | No solution | Operating points in the N-1 screening |
|---|---|---:|---:|---:|---:|
| case14 | 14 / 5 | 6,000 | 6,000 | 0% | 40 |
| case30 | 30 / 6 | 5,500 | 3,271 | 41% | 40 |
| case39 | 39 / 10 | 5,500 | 4,089 | 26% | 40 |
| case118 | 118 / 54 | 3,000 | 3,000 | 0% | 25 |

Split 70/15/15 with a fixed seed. Scenarios without a solution lie at high demand, so on case30 and case39 the data stop short of the +20% they aim for. Data and models are not in the repository. The commands below build them. Times are in [`RUN_ON_MAC.md`](RUN_ON_MAC.md), and [`docs/results/README.md`](docs/results/README.md) says where each result file comes from.

**Dispatch.** One command per grid runs scripts 01, 02, 03, 13, 06, 04 and 05. The Makefile holds the scenario numbers and N-1 points of the table. By hand they are `--n_samples` of script 01 and `--m_samples` of script 06 (with `--k 0` for every line).

```bash
make all GRID=case14 WORKERS=4      # then case30, case39 and case118
```

**Security.** `make security` runs these four. Script 08 needs the data of case39 from `make all`.

```bash
python scripts/14_security_ladder.py --grid case39 --n 24 --workers 4
python scripts/14_security_ladder.py --grid case118 --n 8 --workers 4
python scripts/08_learn_secure_dispatch.py --grid case39 --workers 4
python scripts/16_case30_feasibility.py
```

**Graph networks, tested on case39 and case118.** These need the data of all four grids. They use the first 150 to 400 cases of each file, and those depend on `--n_samples`. `make data GRID=...` alone is enough.

```bash
python scripts/09_gnn_transfer.py               # train on 14, 30, 118, test on 39
python scripts/09_gnn_transfer.py --no_vg
python scripts/10_gnn_scale.py                  # train on 14, 30, 39, test on 118
python scripts/10_gnn_scale.py --no_vg
```

**Which training grid transfers best.** `make transfer` runs these two. They write to `docs/results`. Script 12 also solves 200 wide-band cases (0.90 to 1.10 pu) of every grid and keeps them in `data_wideband`.

```bash
python scripts/12_source_selection.py --workers 4
python scripts/15_transfer_statistics.py
```

**Graph networks, tested on case300.** These read the cases in `data_wideband`, 180 of every training grid and 200 of case300. Three training grids (14, 30, 39), then five:

```bash
python scripts/11_edge_scale.py
python scripts/11_edge_scale.py --only_scale_robust --no_vg
python scripts/11_edge_scale.py --train case14 case30 case39 case118 case_illinois200 --only_scale_robust
python scripts/11_edge_scale.py --train case14 case30 case39 case118 case_illinois200 --only_scale_robust --no_vg
```

All other result files go to `artifacts/results`. `python scripts/05_paper_figures.py` draws every figure whose files are there; with `--results docs/results` it redraws the figures of this page from the committed files.

> Solver note: labels come from pandapower's PYPOWER solver started from a power flow (`init="pf"`). case57 is left out because the solver does not converge on it even at nominal demand. Another pandapower version can shift the labels. With the same sampler and seed, the linear model's error went from 0.91 MW in July to 1.71 on case118, and from 0.79 to 1.28 on case14. The best and the worst model stayed the same, the values did not.

## Known limits

- **Easy data.** All loads rise and fall together. Real demand does not.
- **No real line ratings on case14 and case118.** Every branch is rated 9,900 MVA in the test files. PGLib-OPF has the same grids with realistic limits.
- **Security covers single line outages at normal ratings.** No generator or transformer outages, no ramping over time, and generator limits after an outage are reported only by script 14.
- **Security-constrained labels ignore voltage and reactive power.** The DC program cannot see them. With voltages counted, the secure dispatch of case39 survives 70% of outages instead of 80%.
- **The graph network starts from a solved case.** Its inputs are the dispatch and the generator voltages of the AC-OPF solution, and with those an ordinary power flow gives the exact voltages. Leaving out the generator voltages (`--no_vg`) does not change the error, but the optimal active powers are still an input.
- **Small and slow by today's standards.** Four grids up to 118 buses for the dispatch, one open-source solver, one machine.

## What changed in December 2026

| July 2026 | Now |
|---|---|
| 0% violations on case118 | Reactive limits were not checked. With them, 36 to 97% of the predictions there break one |
| 33–61% violations on case30 and case39 | Counted without a tolerance. Voltage and loading: 1–20%. All limits: 5–54% |
| Feasibility is only weakly related to accuracy | With a tolerance, the linear model breaks voltage and loading limits most often and the accurate models less. Reactive limits do not follow accuracy |
| No simple reference for the dispatch models | A rule that sees only total demand beats every model on case39 |
| Unsolved scenarios were dropped, but not reported | 41% on case30 and 26% on case39, nearly all at high demand. The accuracy covers only the solvable part |
| Speed-up 10³–10⁶ | Bare prediction in a batch. The whole chain: 1 to 11 times |
| Solver time taken from the data set | Solver, repair and model times are measured in the same run |
| Neural network trained without a fixed seed | The seed is fixed |
| N-1 compared on 20 random outages, not the same ones for both sides | Every line, the same for both |
| Security-constrained dispatch 90%, +14% cost | The slack generator had no upper limit in the program, which ran it at 946 MW on average against a maximum of 646. Two of the outages were not real: rounding hid that they split the grid. Now 80% and +8.7% |
| Corrective dispatch 100% | Same cause, and failed cases were left out. Now 94% at +1.3%, on the same points as the other methods. That is the price of the DC model and the margin |
| Security meant "no overload" | Voltage is reported next to it. As shipped, one generator setpoint of case39 lies above its bus limit; it is clipped now |
| case30 "provably unsecurable" | True only with ratings cut by 10%. See above |
| The learned secure dispatch "inherits 89% of the solver's security" | 89% was the model's own share of outages survived. Now the model reaches 90.4% and the solver 90.6% |
| The graph network is "excellent" on case118 | 4.2 against 10.5 for a role mean, but the usual voltage of each bus gives 1.4 (all in 0.001 pu) |
| It transfers to case39 and beats the baseline | That was one training. Of five on new scenarios none beats the role mean (20.7 ± 1.2 against 18.3) |
| It beats the baseline on case118 | As an average of five. But on all five new grids a rule that uses its voltage input does better, without training |
| Beats the baseline on 1,354 buses | Level with it (July run: 22.51 against 22.54, interval of the difference includes zero). Not run again |
| "Regime, not scale" | Regime more than scale, with the exceptions above. The 0.14 for size was six grids; nine give 0.45 (0.50 in December) |
| `selection_bestk.json` | Was a quick test run. It is replaced by a full run of every single training grid, and quick runs write their own file. Combinations of training grids were not run again |
| Generators without voltage control marked as voltage-controlled, with a voltage of zero | Fixed in the graph data of case89pegase (6 buses), Illinois 200 (11), case300 (8) and case1354 (52). It moved the case300 result by less than the spread between trainings |
| Output of static generators missing from the graph data | Added. On case89pegase it is 30% of the load. The 22 static generators of case24, which the OPF redispatches, enter with each case's own output |
| Study of training grids on case300 with 90 cases per grid | All case300 runs use 180 cases per training grid and 200 test cases |
| Results without a script | Scripts 13 to 16 added. Without a script still: some July transfer figures (see `docs/results/README.md`) |

## Repository layout

```
opf-ml-surrogate/
├── config/default.yaml
├── scripts/                  # 01–16, see the pipeline table
├── src/opfml/                # library
├── tests/test_smoke.py       # 12 checks: pipeline, LODF, outages, limits, voltage rules
├── docs/results/             # result files and figures; july_2026/ holds the first version
├── docs/audit/               # self-audit of July 2026 (PDF + DOCX), and what December overturned
├── paper/                    # both papers: PDF, LaTeX source, figures
└── requirements.txt · requirements-tested.txt · pyproject.toml · Makefile · LICENSE
```

## License

MIT © 2026 Kazmir Fahrier
