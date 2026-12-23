# Running this on your Mac (CPU-only, no GPU)

Everything here is standard, cross-platform Python. It runs on Intel or Apple
Silicon Macs. There is **no GPU requirement** — the surrogate is ~90k parameters
and the bottleneck is CPU AC-OPF solves. `--workers N` (scripts 01, 08, 12, 14) or
`make ... WORKERS=N` spreads them over N cores.

## 1. One-time setup (~2 min)

```bash
cd opf-ml-surrogate
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt       # or requirements-tested.txt for the exact versions
# Optional, only if xgboost complains about OpenMP (tabular baselines only):
#   brew install libomp
python tests/test_smoke.py            # ~1 min: pipeline and physics checks → "all smoke tests passed"
```

If pandapower ever pulls in `numba` and errors, prefix commands with
`NUMBA_DISABLE_JIT=1`.

## 2. Kick off the full run and walk away

The TMLR paper's out-of-scale transfer / source-selection study is a single
command. It generates the wide-band AC-OPF datasets on first run (cached to
`data_wideband/`), then runs the whole study. **Run it in the background and come
back later:**

```bash
# full run: hours, depending on the cores; logs to transfer.log
nohup make transfer WORKERS=8 > transfer.log 2>&1 &

# ...check progress anytime:
tail -f transfer.log
```

If it stops, start the same command again: finished trainings are kept in
`data_wideband/runs_*.jsonl`.

Result: `docs/results/selection_bestk.json` (single-source transfer errors, and
best-k source selection by score, size and chance, with regret, for all four
targets), and `docs/results/transfer_statistics.json`.

Want a fast sanity version first (a few minutes)?
```bash
make transfer-quick      # writes selection_bestk_quick.json, for testing the script only
```

Delete `data_wideband/` when you change a grid's limits in `src/opfml/grids.py`:
the cached cases there were solved with the old ones.

Subset it (fewer grids/targets/seeds) if you want it faster:
```bash
python scripts/12_source_selection.py --grids case14 case30 case39 case118 case_illinois200 \
       --targets case118 case_illinois200 --seeds 3 --n-train 120 --epochs 100
```

@@TIMES@@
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
