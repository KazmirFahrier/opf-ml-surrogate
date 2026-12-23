# Self-audit of July 2026

`OPF_ML_Audit_Report.pdf` and `.docx` (the same report) check the first version of this project. The report calls itself an independent verification. It is not one: the project checked itself. It is kept as it was. **Do not quote its verdicts or numbers.** The check of December 2026 overturned several of them.

| July verdict | December 2026 |
|---|---|
| Feasibility / violations: PASS | **Overturned.** The reactive limits of the generators and the limit of the slack generator were not checked. The July results show no violation on case118. With reactive limits, 36% of the XGBoost dispatches and 87% of the random forest dispatches there break one |
| Speed-up: PASS with caveat | **Overturned.** Only the bare prediction was timed, and the solver time was taken from the data set. The power flow, the limit check and the repair were left out. With them most of the gain is gone. The repair is a new AC-OPF, not a cheap extra step |
| Dataset integrity: PASS, all converged | **Misleading.** Every row converged because scenarios without a solution had been dropped before. In the December data they are 41% on case30 and 26% on case39 |
| Reproducibility: PASS, seeds fixed | **Overturned.** The neural network was trained without a fixed seed. Another pandapower version also changes the labels |
| N-1 metric: defect found and fixed | **Still wrong after the fix.** Model and optimum were compared on different samples of outages. Now both face every line |
| SC-OPF module: fixed, reported as a negative result | The negative result holds for tighter limits (`scopf.py`) only. The conclusion that active power control cannot do more is **overturned**: with outages in the program, case39 survives 80% of them (preventive) and 94% (corrective) without an overload, against 60% for the optimum |
| case30: "redispatch alone cannot secure it" | **Overturned** in the DC model: with full ratings a secure dispatch exists at nominal demand |
| Feasibility is weakly related to accuracy | True only without a tolerance. With one, the linear model breaks voltage and loading limits most often |
| Accuracy / optimality gap: PASS | The method stands, the values are replaced. On case39 a rule that sees only total demand is more accurate than every model |
| Data leakage / splits: PASS | Stands |

The current results are in the [main README](../../README.md), and its section "What changed in December 2026" lists every correction.
