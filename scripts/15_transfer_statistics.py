#!/usr/bin/env python
"""Step 15 -- statistics of the transfer study, from the committed result files.

Recomputes, without training anything, the correlations that the transfer paper
rests on: how well three properties of a source grid order its transfer error on a
target grid.

regime  distance between the voltage distributions of source and target
prior   error of the source's per-role mean voltage on the target
size    how many times larger the target is

July 2026 study: docs/results/{regime_expanded.json, sgT_*.jsonl} (30 pairs, four
targets) and priorfree_transfer_case1354.jsonl (a network without the role prior).
Newer study: docs/results/selection_bestk.json from 12_source_selection.py.

    python scripts/15_transfer_statistics.py
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from scipy.stats import rankdata

BUS = {"case9": 9, "case14": 14, "case24": 24, "case30": 30, "case39": 39, "case89pegase": 89,
       "case118": 118, "case_illinois200": 200, "case300": 300, "case1354pegase": 1354}


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    return pearson(rankdata(a), rankdata(b))


def partial(y, x, control):
    """Correlation of y and x after removing a linear effect of ``control`` from both."""
    def rest(v):
        return v - np.polyval(np.polyfit(control, v, 1), control)
    return pearson(rest(np.asarray(y, float)), rest(np.asarray(x, float)))


def july_pairs(folder):
    """One row per (source, target): transfer error, prior error, regime distance.

    The committed voltage statistics lack case9, case24 and case89pegase, so the
    regime column is empty for these sources on case118 and Illinois 200.
    """
    stats = json.loads((folder / "regime_stats.json").read_text())
    rows = [{"source": r["grid"], "target": r["target"], "error": r["transfer"],
             "prior": r["prior_base"], "regime": r["regime_dist"]}
            for r in json.loads((folder / "regime_expanded.json").read_text())["rows"]]
    for f in sorted(folder.glob("sgT_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            a, b = stats.get(r["grid"]), stats.get(r["target"])
            dist = abs(a["mean"] - b["mean"]) + abs(a["std"] - b["std"]) if a and b else np.nan
            rows.append({"source": r["grid"], "target": r["target"], "error": r["ensemble"],
                         "prior": r["prior_base"], "regime": dist})
    return pd.DataFrame(rows).drop_duplicates(["source", "target"], keep="last")


def new_pairs(folder):
    path = folder / "selection_bestk.json"
    if not path.exists():
        return None
    study = json.loads(path.read_text())
    rows = []
    for target, t in study["targets"].items():
        for g, e in t["single_source_error"].items():
            a, b = study["regime"][g], study["regime"][target]
            rows.append({"source": g, "target": target, "error": e,
                         "prior": t["single_source_score"][g],
                         "start": t["single_source_prior_error"][g],
                         "regime": abs(a["vm_mean"] - b["vm_mean"]) + abs(a["vm_std"] - b["vm_std"])})
    return pd.DataFrame(rows)


def summarise(d):
    d = d.assign(size=[BUS[t] / BUS[s] for s, t in zip(d["source"], d["target"])])
    out = {"pairs": len(d), "targets": {}}
    for target, t in d.groupby("target", sort=False):
        out["targets"][target] = {"sources": len(t)} | {
            f"{k}_spearman": round(spearman(t[k], t["error"]), 3)
            for k in ("regime", "prior", "size") if t[k].notna().all()}
    complete = d.dropna(subset=["regime"])
    centred = complete[["error", "regime", "prior"]].assign(size=np.log(complete["size"]))
    centred = centred - centred.groupby(complete["target"]).transform("mean")
    out["within_target_pearson"] = {k: round(pearson(centred[k], centred["error"]), 3)
                                    for k in ("regime", "prior", "size")}
    out["regime_given_size"] = round(partial(centred["error"], centred["regime"], centred["size"]), 3)
    out["size_given_regime"] = round(partial(centred["error"], centred["size"], centred["regime"]), 3)
    # The network starts from the role prior. Does training improve on that start?
    start = d["start"] if "start" in d else d["prior"]
    change = d["error"] - start
    out["trained_worse_than_start"] = int((change > 0).sum())
    out["mean_change_from_start_mpu"] = round(float(change.mean()), 2)
    return out


def prior_free(folder, pairs):
    """The control study: a network without the role prior, target case1354."""
    free = pd.DataFrame([json.loads(line) for line in
                         (folder / "priorfree_transfer_case1354.jsonl").read_text().splitlines()])
    regime = pairs[pairs["target"] == "case1354pegase"].set_index("source")["regime"]
    d = free.assign(regime=free["grid"].map(regime), size=np.log(1354 / free["grid"].map(BUS)))
    d = d.dropna(subset=["regime"])
    return {"sources": len(d), "regime_spearman": round(spearman(d["regime"], d["pf_ens"]), 3),
            "regime_given_size": round(partial(d["pf_ens"], d["regime"], d["size"]), 3),
            "size_given_regime": round(partial(d["pf_ens"], d["size"], d["regime"]), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="docs/results")
    args = ap.parse_args()
    folder = Path(args.results)

    july = july_pairs(folder)
    out = {"july_2026": summarise(july), "july_2026_prior_free": prior_free(folder, july)}
    new = new_pairs(folder)
    if new is not None:
        out["selection_study"] = summarise(new)
    path = folder / "transfer_statistics.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print(f"[save] {path}")


if __name__ == "__main__":
    main()
