"""R3C6: translation-efficiency (TE) and RNA-seq baselines for held-out protein prediction (human only).

Same population as revision/task_matched_baselines_20261021: notebook split (seeds 0 1 8 12 48), labels from NC training
proteins only, evaluation of KD on the independent test proteins. RNA-seq = in-house bulk RNA-seq of the same HEK293T NC/KD
samples (GEO GSE328661, private; data/a293ts2newdedump.csv, transcript-level featureCounts, 3 NC + 3 KD).
Inputs on the model's scale: each replicate log2(x / median + 1); RNA-seq = mean over the 3 replicates of a condition;
Ribo-seq = rNC2 / rKD2 (the model input).
  rna_raw            RNA-seq of the condition
  rna_linear         RNA-seq -> protein linear fit on NC training proteins
  te_raw             TE = Ribo-seq − RNA-seq (log scale, i.e. log2 ratio of normalized counts)
  te_linear          TE -> protein linear fit on NC training proteins
  rna_ribo_linear    protein ~ RNA-seq + Ribo-seq, fit on NC training proteins (equivalent to RNA + TE in log space)
RECIPE / raw Ribo-seq / calibrated linear Ribo-seq rows are copied from the earlier baseline table for side-by-side reporting.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.recipe_bulk_core import DATA_DIR, load_species, log2_median, notebook_split, regression_metrics  # noqa: E402

BASE = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix")
OUT = BASE / "translation_efficiency_baseline_20261023"
PREV = BASE / "task_matched_baselines_20261021/baselines_by_seed.csv"
SEEDS = (0, 1, 8, 12, 48)


def rna_condition(rna, tids, cond):
    cols = [c for c in rna.columns if c.startswith(f"a293T-{cond}")]
    m = rna.set_index("Geneid").loc[tids, cols]
    return np.column_stack([log2_median(m[[c]].values).ravel() for c in cols]).mean(axis=1), cols


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sd = load_species("human")
    n = len(sd.df)
    tids = sd.df["transcript_id"].astype(str).str.split(".").str[0].to_numpy()
    rna = pd.read_csv(DATA_DIR / "a293ts2newdedump.csv")
    rna_nc, c_nc = rna_condition(rna, tids, "NC")
    rna_kd, c_kd = rna_condition(rna, tids, "KD")
    y_nc, y_kd = sd.nc.y.view(-1).numpy(), sd.kd.y.view(-1).numpy()
    ribo_nc, ribo_kd = sd.nc.x.view(-1).numpy(), sd.kd.x.view(-1).numpy()
    te_nc, te_kd = ribo_nc - rna_nc, ribo_kd - rna_kd
    info = {"rna_replicates_NC": c_nc, "rna_replicates_KD": c_kd, "n_proteins": n,
            "n_zero_rna_KD": int((rna_kd == 0).sum()),
            "corr_all_proteins_KD": {k: float(np.corrcoef(v, y_kd)[0, 1]) for k, v in
                                     {"rna": rna_kd, "ribo": ribo_kd, "te": te_kd}.items()}}
    rows = []
    for seed in SEEDS:
        tr, _, te = notebook_split(n, seed)
        s_r, i_r = np.polyfit(rna_nc[tr], y_nc[tr], 1)
        s_t, i_t = np.polyfit(te_nc[tr], y_nc[tr], 1)
        X = np.c_[np.ones(len(tr)), rna_nc[tr], ribo_nc[tr]]
        b, *_ = np.linalg.lstsq(X, y_nc[tr], rcond=None)
        preds = {"rna_raw": rna_kd, "rna_linear": s_r * rna_kd + i_r, "te_raw": te_kd, "te_linear": s_t * te_kd + i_t,
                 "rna_ribo_linear": b[0] + b[1] * rna_kd + b[2] * ribo_kd}
        for name, p in preds.items():
            rows.append({"species": "human", "seed": seed, "method": name, **regression_metrics(y_kd[te], p[te])})
    new = pd.DataFrame(rows)
    prev = pd.read_csv(PREV)
    prev = prev[(prev.species == "human") & prev.method.isin(["recipe", "ribo_raw", "linear"])]
    t = pd.concat([prev, new], ignore_index=True)
    t.to_csv(OUT / "te_baselines_by_seed.csv", index=False)
    # paired differences RECIPE − baseline on identical test proteins (per seed)
    piv = t.pivot_table(index="seed", columns="method", values=["pearson", "spearman", "mae"])
    paired = []
    for m in [c for c in piv["pearson"].columns if c != "recipe"]:
        for metric in ("pearson", "spearman", "mae"):
            d = piv[metric]["recipe"] - piv[metric][m]
            paired.append({"baseline": m, "metric": metric, "recipe_minus_baseline_mean": d.mean(), "sd": d.std(),
                           "seeds_recipe_better": int((d > 0).sum() if metric != "mae" else (d < 0).sum())})
    pd.DataFrame(paired).round(4).to_csv(OUT / "paired_recipe_minus_baseline.csv", index=False)
    agg = t.groupby("method")[["pearson", "spearman", "r2", "mae"]].agg(["mean", "std"]).round(4)
    agg.to_csv(OUT / "te_baselines_summary.csv")
    pd.Series(info).to_json(OUT / "info.json", indent=2)
    print(agg.sort_values(("pearson", "mean"), ascending=False).to_string())
    print(pd.DataFrame(paired).round(3).to_string())
    print(info)


if __name__ == "__main__":
    main()
