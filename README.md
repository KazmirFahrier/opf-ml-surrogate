# Learning to Solve AC Optimal Power Flow

**A machine-learning surrogate for AC-OPF on standard IEEE benchmark grids — 100% Python, reproducible in four commands.**

AC Optimal Power Flow (AC-OPF) is the non-convex optimization grid operators
solve to dispatch generation at least cost while respecting Kirchhoff's laws
and every operating limit. It is solved thousands of times a day, yet a single
solve is slow. This project trains ML models to **predict the optimal dispatch
directly from the demand vector**, then runs a physics layer (an AC power flow +
optional OPF warm-start) so every prediction is turned into a *physically
consistent, constraint-checked* operating point. The result is near-optimal
dispatch **orders of magnitude faster** than the solver.

The design mirrors the published "OPF proxy" literature (DeepOPF,
sensitivity-informed DNNs, CANOS) but stays fully in Python with zero external
data downloads — the benchmark grids come from `pandapower.networks` and the
ground-truth OPF from PYPOWER.

---

## Results (case14, 180 OPF snapshots, 15% test)

Measured end-to-end by the pipeline in this repo. The physics layer scores every
prediction against a true AC power flow, so a model is never credited for an
infeasible dispatch.

| Model          | Setpoint MAE (MW) | Mean optimality gap | Violation rate | Speed-up vs solver |
|----------------|------------------:|--------------------:|---------------:|-------------------:|
| Linear         | 1.57              | 0.012 %             | 0 %            | ~10⁴×              |
| Random forest  | **0.46**          | **0.004 %**         | 0 %            | ~10²×              |

<p align="center">
  <img src="docs/example_results/fig_optimality_gap.png" width="46%">
  <img src="docs/example_results/fig_speed_accuracy.png" width="46%">
</p>

> These numbers come from a small demo run (180 samples, two models). The full
> study scales to `case118`, ~10k samples, and the neural / gradient-boosted
> models — see **Scaling up** below. The companion **Project Guide** document
> walks through the methodology, math, and paper write-up in depth.

---

## The pipeline

```
 demand (Pd, Qd)                         optimal dispatch
       │                                        ▲
       ▼                                        │
 ┌───────────┐   ┌──────────┐   ┌──────────┐   ┌────────────────┐
 │  sampling │──▶│  AC-OPF  │──▶│ ML model │──▶│ physics layer  │
 │ (loads)   │   │ (PYPOWER)│   │ (surrog.)│   │ PF + restore   │
 └───────────┘   └──────────┘   └──────────┘   └────────────────┘
   scenarios      ground truth    prediction     feasible point + metrics
```

| Stage | Module | What it does |
|-------|--------|--------------|
| Grids | `src/opfml/grids.py` | Load IEEE `case9/14/30/57/118`, fill costs & limits |
| Sampling | `src/opfml/sampling.py` | Perturb loads (correlated or independent) |
| Ground truth | `src/opfml/datagen.py` | Solve AC-OPF per scenario, store inputs+targets |
| Data | `src/opfml/dataset.py` | Leakage-safe split + standardisation |
| Models | `src/opfml/models.py` | Linear, Random Forest, XGBoost, PyTorch MLP |
| Physics | `src/opfml/feasibility.py` | Power-flow reconstruction, feasibility restore |
| Metrics | `src/opfml/evaluate.py` | Optimality gap, violations, speed-up |
| Figures | `src/opfml/plots.py` | Publication-quality PNG + PDF |

---

## Quickstart

```bash
# 1. install (CPU-only is fine)
pip install -r requirements.txt

# 2. run the whole study on case14 (≈2–3 min on a laptop)
python scripts/01_generate_data.py --grid case14 --n_samples 5000
python scripts/02_train.py         --grid case14
python scripts/03_evaluate.py      --grid case14
python scripts/04_make_figures.py  --grid case14
```

Everything is driven by [`config/default.yaml`](config/default.yaml); any field
can be overridden on the CLI. Or use the Makefile:

```bash
make all GRID=case30
```

Fast sanity check (runs the entire pipeline on a tiny case9 dataset in seconds):

```bash
python tests/test_smoke.py
```

---

## What the surrogate predicts

The default target is **generator setpoints** — the classic control variables:
active power `Pg` for each generator plus voltage setpoint `Vg` at each
generator bus. The physics layer writes these into the grid, runs an AC power
flow (so the slack bus and all voltages/flows become physically exact), and only
then measures cost and constraint compliance. Switch to predicting full **bus
voltages** (DeepOPF-V style) with one config flag:

```yaml
target: bus_voltages
```

---

## Scaling up (for the paper-grade study)

* **Bigger grids:** `--grid case118` (or `case57`). Larger systems make the
  optimality-gap and feasibility story far more interesting.
* **More data:** `--n_samples 10000` to match the NREL OPF-Learn datasets.
* **Neural + boosted models:** add `torch` and `xgboost` (already in
  `requirements.txt`); they are enabled by default in `config/default.yaml`.
* **Physics-informed loss:** set `models.mlp.physics_weight > 0` to add a soft
  power-balance penalty during MLP training.
* **N-1 robustness:** extend `datagen.py` to sample line outages — the CANOS
  contribution and a strong "future work → results" upgrade.

---

## Why this is a strong portfolio + paper project

* **Real, unsolved problem.** ML for AC-OPF is an active research area with a
  standard benchmark (PGLib-OPF) and evaluation protocol.
* **Honest evaluation.** Predictions are judged by physics, not just regression
  error — the difference between a demo and a defensible result.
* **Reproducible.** Fixed seeds, one config, four commands, a smoke test, and
  zero data downloads.
* **Extensible to a publication.** The `docs/Project_Guide` document maps every
  section to a paper (Intro → Related Work → Formulation → Method → Results).

---

## Repository layout

```
opf-ml-surrogate/
├── config/default.yaml       # single source of truth for every run
├── scripts/                  # 01 data · 02 train · 03 eval · 04 figures
├── src/opfml/                # the library (see table above)
├── tests/test_smoke.py       # end-to-end sanity test
├── docs/example_results/     # sample figures + results table (rendered above)
├── requirements.txt · pyproject.toml · Makefile · LICENSE
```

## Citation / references

Key references are collected in the Project Guide. Core works: the Power Grid
Library benchmark (Babaeinejadsarookolaee et al., 2019), OPF-Learn dataset
generation (Joswig-Jones et al., 2021), DeepOPF (Pan et al., 2020), and
sensitivity-informed DNNs for AC-OPF (Singh et al., 2021).

## License

MIT © 2026 Kazmir Fahrier
