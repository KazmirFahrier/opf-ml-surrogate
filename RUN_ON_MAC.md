# Running this on your Mac (CPU-only, no GPU)

Everything here is standard, cross-platform Python. It runs on Intel or Apple
Silicon Macs. There is **no GPU requirement** — the surrogate is ~90k parameters
and the bottleneck is CPU AC-OPF solves (parallelized across your cores).

## 1. One-time setup (~2 min)

```bash
cd opf-ml-surrogate
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# Optional, only if xgboost complains about OpenMP (tabular baselines only):
#   brew install libomp
python tests/test_smoke.py            # ~30s end-to-end sanity check → "all smoke tests passed"
```

If pandapower ever pulls in `numba` and errors, prefix commands with
`NUMBA_DISABLE_JIT=1`.

## 2. Kick off the full run and walk away

The TMLR paper's out-of-scale transfer / source-selection study is a single
command. It generates the wide-band AC-OPF datasets on first run (cached to
`data_wideband/`), then runs the whole study. **Run it in the background and come
back later:**

```bash
# full run: ~1–3 hours on a modern laptop; logs to transfer.log
nohup make transfer > transfer.log 2>&1 &

# ...check progress anytime:
tail -f transfer.log
```

Result: `docs/results/selection_bestk.json` (single-source transfer errors, and
best-k source selection by regime / size / random / oracle with regret, for all
four targets).

Want a fast sanity version first (a few minutes)?
```bash
make transfer-quick
```

**If a previous run left a partial `data_wideband/` cache** (e.g. a tiny
`case300.csv`), delete it first so the corrected feasibility policy regenerates
cleanly:
```bash
rm -rf data_wideband
```

Subset it (fewer grids/targets/seeds) if you want it faster:
```bash
python scripts/12_source_selection.py --grids case14 case30 case39 case118 case_illinois200 \
       --targets case118 case_illinois200 --seeds 3 --n-train 120 --epochs 100
```

## 3. What takes time, and what doesn't

| step | cost on a laptop |
|------|------------------|
| small grids (9–118 buses): data-gen + training | seconds each |
| ACTIVSg-200 / case300 training | ~10–40 s per run |
| **case1354 (1354-bus) OPF data-gen** (~5.6 s/solve × ~85) | ~8 min (one-time, cached) |
| case1354 zero-shot evaluation forward | ~2 s |
| full `make transfer` (4 targets, k≤3, 5 seeds) | **~1–3 h total** |

None of this needs different hardware — only wall-clock time. The one thing this
repo does **not** include is a comparison against large foundation-model
surrogates (LUMINA / HH-MPNN / GridSFM); those are separate codebases and are out
of scope here (see the paper's Related Work and Limitations).

## 4. Rebuild the paper (optional)

```bash
cd paper/tmlr
# replace tmlrapprox.sty with the official tmlr.sty before an OpenReview upload
pdflatex main && bibtex main && pdflatex main && pdflatex main
```
