# Learning Fast Surrogates for AC Optimal Power Flow

**A physics-grounded benchmark of four ML model families for AC-OPF on the IEEE 14-, 30-, and 118-bus systems — 100% Python, reproducible in four commands.**

AC Optimal Power Flow (AC-OPF) is the non-convex optimization grid operators solve to dispatch generation at least cost while respecting Kirchhoff's laws and every operating limit. It is solved thousands of times a day, yet a single solve is slow. This project trains ML models to **predict the optimal dispatch directly from the demand vector**, then runs a physics layer (an AC power flow + optional OPF warm-start) so every prediction becomes a *physically consistent, constraint-checked* operating point. The result is near-optimal dispatch **orders of magnitude faster** than the solver.

The accompanying **paper** (`paper/`) reports the full study; this README summarizes the headline results, all of which are produced by the code here.

---

## Headline results

Trained on **2,100 AC-OPF snapshots** across three grids (case14/30/118), four models each, every prediction scored through a real AC power flow.

**Accuracy & optimality** (held-out test set):

| Grid | Model | Setpoint MAE (MW) | Mean opt. gap | P95 opt. gap |
|------|-------|------------------:|--------------:|-------------:|
| case14 | Linear | 0.768 | 0.0026 % | 0.0081 % |
| case14 | Random Forest | 0.294 | 0.0018 % | 0.0063 % |
| case14 | **XGBoost** | **0.185** | **0.0005 %** | 0.0021 % |
| case14 | MLP | 0.299 | 0.0011 % | 0.0039 % |
| case30 | XGBoost | 0.393 | −0.061 % | 0.081 % |
| case118 | XGBoost | 0.392 | 0.0053 % | 0.0200 % |
| case118 | MLP | 0.455 | 0.0254 % | 0.0806 % |

**Feasibility & speed:**

| Grid | Model | Violation rate | Restore time | Speed-up vs solver |
|------|-------|---------------:|-------------:|-------------------:|
| case14 | all | 0 % | — | 10²–10⁵× |
| case30 | MLP | 53.3 % | 0.10 s | 16,416× |
| case30 | Linear | 25.6 % | 0.11 s | 56,692× |
| case118 | XGBoost | 0 % | — | 155× |
| case118 | MLP | 0 % | — | 28,290× |

<p align="center">
  <img src="docs/results/fig2_accuracy.png" width="47%">
  <img src="docs/results/fig5_speed_accuracy.png" width="51%">
</p>

**Three findings.** (1) Near-optimal dispatch is learnable from only a few hundred to a thousand samples — mean optimality gaps stay below 0.03% even at 118 buses. (2) XGBoost is the most accurate everywhere, but the MLP is best *per unit of latency* at scale (case118: within 0.06 MW of XGBoost while inferring ~180× faster). (3) **Feasibility is the real bottleneck and is only weakly correlated with regression accuracy** — on case30 the MLP and random forest have lower error than the linear model yet violate limits more often. A ~0.1 s warm-started OPF restores feasibility at essentially zero optimality loss.

Full per-model numbers: [`docs/results/ALL_results.csv`](docs/results/ALL_results.csv).

---

## The pipeline

```
 demand (Pd, Qd)                              optimal dispatch
       │                                             ▲
       ▼                                             │
 ┌───────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────┐
 │  sampling │─▶│  AC-OPF  │─▶│ ML model │─▶│  physics layer   │
 │ (loads)   │  │ (PYPOWER)│  │ (4 fam.) │  │  PF + restore    │
 └───────────┘  └──────────┘  └──────────┘  └──────────────────┘
   scenarios     ground truth   prediction    feasible point + metrics
```

| Stage | Module | What it does |
|-------|--------|--------------|
| Grids | `src/opfml/grids.py` | Load IEEE `case9/14/30/57/118`, fill costs & limits |
| Sampling | `src/opfml/sampling.py` | Perturb loads (correlated or independent) |
| Ground truth | `src/opfml/datagen.py` | Solve AC-OPF per scenario (warm-started for convergence) |
| Data | `src/opfml/dataset.py` | Leakage-safe split + standardisation |
| Models | `src/opfml/models.py` | Linear, Random Forest, XGBoost, PyTorch MLP |
| Physics | `src/opfml/feasibility.py` | Power-flow reconstruction, feasibility restore |
| Metrics | `src/opfml/evaluate.py` | Optimality gap, violations, speed-up |
| Figures | `src/opfml/plots.py` | Publication-quality PNG + PDF |

---

## Quickstart

```bash
pip install -r requirements.txt

# one grid, end to end (≈2–4 min on a laptop)
python scripts/01_generate_data.py --grid case14 --n_samples 5000
python scripts/02_train.py         --grid case14
python scripts/03_evaluate.py      --grid case14
python scripts/04_make_figures.py  --grid case14

# cross-grid paper figures (after running the three grids)
python scripts/05_paper_figures.py
```

Everything is driven by [`config/default.yaml`](config/default.yaml); any field can be overridden on the CLI, or use `make all GRID=case30`. A fast sanity check runs the whole pipeline on a tiny case9 dataset in seconds:

```bash
python tests/test_smoke.py
```

---

## Reproducing the paper

The study in `paper/` used case14 (1000 samples), case30 (600), and case118 (500), each split 70/15/15, with the four models above. To regenerate:

```bash
for g in case14 case30 case118; do
  python scripts/01_generate_data.py --grid $g --n_samples 1000
  python scripts/02_train.py         --grid $g
  python scripts/03_evaluate.py      --grid $g
done
python scripts/05_paper_figures.py
```

> Note on solver robustness: AC-OPF ground truth uses pandapower's PYPOWER interior-point solver, warm-started from a power flow (`init="pf"`) for reliable convergence. case57 is intentionally omitted because PYPOWER fails to converge on it even at the nominal operating point.

---

## Repository layout

```
opf-ml-surrogate/
├── config/default.yaml       # single source of truth for every run
├── scripts/                  # 01 data · 02 train · 03 eval · 04 figs · 05 paper-figs
├── src/opfml/                # the library (see table above)
├── tests/test_smoke.py       # end-to-end sanity test
├── docs/results/             # real results CSVs + figures (rendered above)
├── paper/                    # the paper: PDF, DOCX, and LaTeX source + figures
├── requirements.txt · pyproject.toml · Makefile · LICENSE
```

## References

Power Grid Library benchmark (Babaeinejadsarookolaee et al., 2019); OPF-Learn (Joswig-Jones et al., 2021); DeepOPF (Pan et al., 2020); sensitivity-informed DNNs (Singh et al., 2021); CANOS (Piloto et al., 2024); pandapower (Thurner et al., 2018). Full list in the paper.

## License

MIT © 2026 Kazmir Fahrier
