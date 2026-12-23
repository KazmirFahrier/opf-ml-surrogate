# Where these files come from

Two sets of runs live here. **December 2026** is the current code on new scenarios (pandapower 3.5.6, exact versions in `requirements-tested.txt`). **July 2026** is the first version. Its dispatch and security results had errors and are kept in [`july_2026`](july_2026) for comparison. Its transfer runs are still used by the papers and stay here.

## December 2026

| File | Script | What it holds |
|---|---|---|
| `<grid>_gen_setpoints_results.csv` | `03_evaluate.py` | Accuracy, cost gap, violations, times, one row per model |
| `<grid>_gen_setpoints_baselines.csv` | `13_dispatch_baselines.py` | The same for simple references |
| `<grid>_gen_setpoints_n1.csv` | `06_n1_security.py --k 0` | N-1 security of prediction and optimum on the same outages |
| `<grid>_security_ladder.json` | `14_security_ladder.py` | Every security method on the same operating points |
| `case30_feasibility.json` | `16_case30_feasibility.py` | Can case30 be made N-1 secure? |
| `case39_learned_security.json` | `08_learn_secure_dispatch.py` | Surrogates trained on secure and on plain labels |
| `gnn_transfer_*.json`, `out_of_scale_*.json` | `09_gnn_transfer.py`, `10_gnn_scale.py` | Transfer to case39 and to case118, with the voltage rules. `_no_vg`: network without the generator voltages |
| `edge_scale_*.json` | `11_edge_scale.py` | Transfer to case300 |
| `selection_bestk.json` | `12_source_selection.py` | Every source grid on its own, for four targets, and what choosing by score or by size costs. Combinations of source grids (`--kmax 3`) were not run again after the corrections |
| `transfer_statistics.json` | `15_transfer_statistics.py` | Rank and partial correlations of the July runs and of `selection_bestk.json` |
| `fig2` to `fig5`, `fig8` to `fig10`, `fig13`, `fig14` | `05_paper_figures.py` | Drawn from the files above |

The training data (`data/*.parquet`) and models are not in the repository. The scripts rebuild them, with the settings in the README.

## July 2026, transfer runs

These used the graph network before two small corrections. Generators without voltage control were marked as generator buses with a voltage of zero on case300, Illinois 200 and case1354. Correcting that moved the case300 result by 0.2 to 0.3 mpu, less than the spread between training seeds.

| File | What it holds | Can a script repeat it? |
|---|---|---|
| `oos_scale_runs.jsonl`, `oos_scale_results.json` | Networks, depth sweep and ablation, 14/30/39 to case118 | `10_gnn_scale.py`, `--mode headline`, `ablation`, `depth` |
| `case300_runs.jsonl`, `case300_results.json`, `ladder_case300_*` | case300 and the ladder of training grids | `11_edge_scale.py`, with `--train` |
| `pegase_ladder_runs.jsonl`, `pegase_capstone.json` | case1354. The "beats" of the first version, now called parity | `11_edge_scale.py --test case1354pegase` |
| `regime_single_grid*.jsonl`, `sgT_*.jsonl`, `regime_study.json`, `regime_expanded.json`, `twotarget_generalization.json` | One source grid at a time, four targets | `12_source_selection.py` runs the same design on new data |
| `regime_expanded_n17.json` | Same content as `regime_expanded.json` | |
| `regime_stats.json`, `grid_mod_and_sensitivity.json` | Voltage profile of each grid, and how limits change it | No |
| `fourtarget_stats.json` | Correlations over 30 pairs, with the clustered interval | In part: `15_transfer_statistics.py` repeats the rank correlations for case300 and case1354 and gives 0.93 (regime, only pairs with a known distance) and 0.33 (size) where this file has 0.91 and 0.38. The regime values for case118 and Illinois 200 and the interval: no |
| `headline_bootstrap_ci.json`, `headline_all.json` | Intervals over test scenarios, trained networks held fixed | No |
| `circularity_control.json`, `priorfree_transfer_case1354.jsonl` | Network without the role-mean starting point | No |
| `selection_eval.json`, `regime_selection.jsonl` | Regret of picking one source, two targets | `12_source_selection.py` on new data |
| `pf_regime.json`, `pf_sweep_regime.json`, `opf_free_ceiling.json` | Scores without solving any OPF | No |
| `baselines_context.json` | Reference numbers collected by hand | No |
| `selection_bestk_quick.json` | A quick test run (2 seeds, 40 samples, 30 epochs). For testing the script only | `12_source_selection.py --quick` |
| `fig1`, `fig15` to `fig20` | July figures of the transfer results | No |
