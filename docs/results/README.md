# Where these files come from

Two sets of runs live here. **December 2026** is the current code on new scenarios (pandapower 3.5.6, exact versions in `requirements-tested.txt`). **July 2026** is the first version. Its dispatch and security results had errors and are kept in [`july_2026`](july_2026) for comparison. Its transfer runs are still used by the papers and stay here.

## December 2026

| File | Script | What it holds |
|---|---|---|
| `<grid>_gen_setpoints_results.csv` | `03_evaluate.py` | Accuracy, cost gap, violations, times, one row per model |
| `<grid>_gen_setpoints_baselines.csv` | `13_dispatch_baselines.py` | The same for simple references |
| `<grid>_gen_setpoints_n1.csv` | `06_n1_security.py --k 0`, for case118 with `--m_samples 25` | N-1 security of prediction and optimum on the same outages |
| `<grid>_gen_setpoints_n1_points.csv` | The same run of `06_n1_security.py` | The same, for every operating point with its demand (1 is nominal) |
| `case39_security_ladder.json`, `case118_security_ladder.json` | `14_security_ladder.py` | Every security method on the same operating points. `dc_only` and `dc_margin` split the extra cost: the DC program without outages, at full and at 90% ratings. `points_over_reactive_limit` counts the points where some generator is more than 1 MVAr over its limit before any outage |
| `case39_slack_without_limit.json` | None (a one-off run of `scdcopf.py` with the slack limit taken out) | Output of the slack generator of case39 with and without its limit of 646 MW, on the points of the ladder |
| `case30_feasibility.json` | `16_case30_feasibility.py` | Can case30 be made N-1 secure? |
| `case39_learned_security.json` | `08_learn_secure_dispatch.py` | Surrogates trained on secure and on plain labels |
| `gnn_transfer_*.json`, `out_of_scale_*.json` | `09_gnn_transfer.py`, `10_gnn_scale.py` | Transfer to case39 and to case118, with the voltage rules. `_no_vg`: network without the generator voltages |
| `edge_scale_*.json` | `11_edge_scale.py` | Transfer to case300, with 180 cases per training grid and 200 test cases. `from_case39`: three training grids. `from_case_illinois200`: five |
| `selection_bestk.json` | `12_source_selection.py` | Every source grid on its own, for four targets, and what choosing by score or by size costs. `random` is the average over all single source grids. Combinations of source grids (`--kmax 3`) were not run again after the corrections |
| `transfer_statistics.json` | `15_transfer_statistics.py` | Rank and partial correlations of the July runs (`july_2026`) and of `selection_bestk.json` (`selection_study`) |
| `fig2` to `fig5`, `fig8` to `fig10`, `fig13`, `fig14` | `05_paper_figures.py` | Drawn from the files above. `05_paper_figures.py --results docs/results` draws them again from the files in this folder, without new runs |

The training data (`data/*.parquet`) and models are not in the repository. The scripts rebuild them, with the settings in the README.

## July 2026, transfer runs

These used the graph network before two small corrections. Generators without voltage control were marked as generator buses with a voltage of zero on case89pegase (6 buses), Illinois 200 (11), case300 (8) and case1354 (52). Correcting that moved the case300 result by 0.2 to 0.3 mpu, less than the spread between training seeds. The power of static generators was missing from the inputs in July. On case89pegase it is 2,431 MW, 30% of the load. This includes the 22 static generators of case24, which the OPF redispatches. In the December run the network gets their power, for case24 with each case's own values.

| File | What it holds | Can a script repeat it? |
|---|---|---|
| `oos_scale_runs.jsonl`, `oos_scale_results.json` | Networks, depth sweep and ablation, 14/30/39 to case118 | `10_gnn_scale.py`, `--mode headline`, `ablation`, `depth` |
| `case300_runs.jsonl`, `case300_results.json`, `ladder_case300_*` | case300 and the ladder of training grids | `11_edge_scale.py`, with `--train` |
| `pegase_ladder_runs.jsonl`, `pegase_capstone.json` | case1354. The "beats" of the first version, now called parity | `11_edge_scale.py --test case1354pegase` |
| `regime_single_grid*.jsonl`, `sgT_*.jsonl`, `regime_study.json`, `regime_expanded.json`, `twotarget_generalization.json` | One source grid at a time, four targets | `12_source_selection.py` runs the same design on new data |
| `regime_expanded_n17.json` | Same content as `regime_expanded.json` | |
| `regime_stats.json`, `grid_mod_and_sensitivity.json` | Voltage profile of each grid, and how limits change it. The conclusion in the second file is wrong on one point: the shift of up to 0.009 pu is larger, not smaller, than the smallest distance between two grids (0.005) | No |
| `fourtarget_stats.json` | Correlations over 30 pairs, with the clustered interval | In part: `15_transfer_statistics.py` repeats the rank correlations for case300 and case1354 and gives 0.93 (regime, only pairs with a known distance) and 0.33 (size) where this file has 0.91 and 0.38. The regime values for case118 and Illinois 200 and the interval: no |
| `headline_bootstrap_ci.json`, `headline_all.json` | Intervals over test scenarios, trained networks held fixed. The two files are identical | No |
| `circularity_control.json`, `priorfree_transfer_case1354.jsonl` | Network without the role-mean starting point | No |
| `selection_eval.json`, `regime_selection.jsonl` | Regret of picking one source, two targets | `12_source_selection.py` on new data |
| `pf_regime.json`, `pf_sweep_regime.json`, `opf_free_ceiling.json` | Scores without solving any OPF. The rank correlations 0.83 (case1354) and 0.67 (both targets) of the single power flow cannot be computed again from `pf_regime.json` | No |
| `baselines_context.json` | Reference numbers collected by hand | No |
| `selection_bestk_quick.json` | A quick test run (2 seeds, 40 samples, 30 epochs). For testing the script only | `12_source_selection.py --quick` |
| `fig1`, `fig15` to `fig20` | The pipeline (`fig1`) and July figures of the transfer results. Also in `paper/figures`. The transfer paper uses `fig16` and `fig20` | No |
| `fig_headline_ci`, `fig_fourtarget`, `fig_selection_regret`, in `paper/tmlr/figures` and `paper/figures` | Figures of the transfer paper. They show `headline_bootstrap_ci.json`, the 30 pairs of `fourtarget_stats.json`, and `selection_eval.json`. `fig_regime_expanded` in the same folders is not used | No |
| `paper/tmlr/figures/fig14_scale_july.png` | Networks, depth sweep and ablation on case118, from `oos_scale_results.json`. The same picture as `july_2026/fig14_scale.png` | No. `05_paper_figures.py` draws a different `fig14_scale` |
