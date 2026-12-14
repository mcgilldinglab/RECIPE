"""12 Dec: k-sensitivity table of the current single-cell model (r4L1; phase-2 within-condition cell graph, k neighbours).
k 3 = results/confirm_new_splits_r4L1 (the main run); k 5-50 = results/ksens_r4L1/k<K>. 10 splits x 10 phase-2 seeds each.
Rule fixed before the results: k with the highest median validation R^2 over all runs; differences < 0.005 count as ties -> smaller k.
Reported, not used for selection: held-out gene r (split mean over seeds; paired vs k 3 over splits, Wilcoxon), runs passing all 8
Fig 6 tests, fold-change r vs AHA translatome (Arg, Leu), between-cell variance share.
Output: results/ksens_r4L1/ksens_table.csv"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

SB = Path("/lustre10/scratch/luyingsu/recipe/revision/server_b/results")
DIRS = {3: SB / "confirm_new_splits_r4L1"} | {k: SB / f"ksens_r4L1/k{k}" for k in (5, 10, 15, 20, 30, 50)}
runs = {k: pd.read_csv(d / "summary/per_run.csv") for k, d in DIRS.items()}
ref = runs[3].groupby("split").heldout_r.mean()
rows = []
for k, r in runs.items():
    sp = r.groupby("split").heldout_r.mean(); d = (sp - ref).dropna()
    rows.append({"k": k, "n_runs": len(r), "median_val_r2": r.best_val_r2.median(), "heldout_r_mean": sp.mean(), "heldout_r_sd": sp.std(),
                 "minus_k3": d.mean(), "better_than_k3_splits": int((d > 0).sum()),
                 "wilcoxon_P_vs_k3": wilcoxon(d).pvalue if k != 3 and d.abs().sum() > 0 else np.nan,
                 "all8_rate": r.all8.mean(), "mean_n8": r.n8.mean(), "fc_r_Arg": r.fc_r_Arg.mean(), "fc_r_Leu": r.fc_r_Leu.mean(),
                 "between_cell_var_share": r.between_cell_var_share.mean(), "restarted": r.restarted.astype(float).mean()})
T = pd.DataFrame(rows).sort_values("k").reset_index(drop=True)
best = T.median_val_r2.max()
T["selected"] = T.k == T.loc[T.median_val_r2 >= best - 0.005, "k"].min()
T.to_csv(SB / "ksens_r4L1/ksens_table.csv", index=False)
pd.set_option("display.width", 220); print(T.round(4).to_string(index=False))
