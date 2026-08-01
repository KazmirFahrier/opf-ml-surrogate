# Notebooks

Optional exploratory notebooks. The reproducible pipeline lives in `scripts/`;
use notebooks only for exploration and for the figures you want to narrate in
the paper.

Suggested notebooks to add:

- `00_explore_grid.ipynb` — visualise a benchmark grid, inspect the OPF
  solution, sanity-check limits.
- `01_dataset_eda.ipynb` — distributions of loads, costs, active constraints;
  justify the sampling range.
- `02_error_analysis.ipynb` — where the surrogate is wrong (which buses, which
  load regimes); per-bus voltage-error heatmaps.

To keep the repo clean, clear notebook outputs before committing:

```bash
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
```
