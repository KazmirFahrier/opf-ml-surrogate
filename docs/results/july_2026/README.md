# First version of the results, July 2026

Kept for comparison. **Do not quote these numbers.** They come from the first version of the code, and the review of December 2026 found errors in them:

- `ALL_results.csv`, `case*_results.csv`: violations leave out generator limits and count without a tolerance. Speed-ups cover the bare prediction only. The N-1 columns compare model and optimum on different outages. The physics scores of case39 use 300 test cases for two models and 200 for the others.
- `fig9_scdcopf.png`, `fig10_mlsc.png`, `fig11_corrective.png`: the secure programs contained two outages that split the grid, and no limit on the slack generator. "Unsecurable" for case30 holds only with ratings cut by 10%.
- `scale_ladder.jsonl`, `scale_volt.jsonl`: the runs behind the July security table, one operating point per line. A missing value means that the program did not solve. The three methods have 24, 19 and 15 points, so their averages are not comparable.
- `fig12_voltage.png`: from the second of these files, 12 points on case118.
- `fig6_learning_curve.png` shows training epochs, not data size. `fig7_pred_vs_true.png` shows a generator that hardly moves, so mostly solver noise. No script for either was kept.
- `fig13_gnn.png`: one training per network, and without the rules that use the network's voltage input. Trained five times on new scenarios, the physics GCN no longer beats the role mean on case39.
- `fig14_scale.png`: does not show the rules that use the network's voltage input.

The current results are one folder up.
