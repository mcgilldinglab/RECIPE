"""10 Dec 2026: evaluation of scribo_tissue_recipe.py runs. Test genes of each fold (never used in training) pooled over the 5 folds; truth = the
label proteome on its own scale log2(x / median + 1). Pseudo-bulk per group (all cells, and each stage): RECIPE = log2(mean over cells of the
non-negative linear prediction + 1) (each seed and the mean of the seeds' linear predictions); RECIPE no head; measured input = log2(mean CPM +
c x median), c in {0.001, 0.01, 0.1, 1} (best c reported = most favourable to the input). Pearson r over test genes. Usage: OUT_DIR"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr
D = Path(sys.argv[1]); E = D / "eval"; E.mkdir(exist_ok=True)
C = pd.read_csv(D / "cells.csv"); stg = C.stage.astype(str).to_numpy(); raw = np.load(D / "raw_counts.npy")
G0 = pd.read_csv(D / "fold0/genes.csv"); n = len(G0); y = G0.label.to_numpy(float); test_fold = np.full(n, -1)
for k in range(5): test_fold[pd.read_csv(D / f"fold{k}/genes.csv").split.eq("test").to_numpy()] = k
GROUPS = {"all cells": np.ones(len(C), bool), **{f"stage {s}": stg == s for s in pd.unique(stg)}}
seeds = sorted({Path(f).stem.replace("prediction_seed", "") for f in glob.glob(str(D / "fold0/prediction_seed*.npy"))}, key=int)
def pooled(names):
    out = {g: np.full(n, np.nan) for g in GROUPS}
    for k in range(5):
        Q = np.mean([np.maximum(np.exp2(np.load(D / f"fold{k}/{nm}.npy").astype(np.float64)) - 1, 0) for nm in names], 0); m = test_fold == k
        for g, cm in GROUPS.items(): out[g][m] = np.log2(Q[cm].mean(0) + 1)[m]
    return out
METH = {f"RECIPE seed {s}": pooled([f"prediction_seed{s}"]) for s in seeds}
METH[f"RECIPE mean of seeds {'/'.join(seeds)}"] = pooled([f"prediction_seed{s}" for s in seeds]); METH["RECIPE no head"] = pooled(["prediction_nohead"])
tot = raw.sum(0); cpm = raw / np.where(tot > 0, tot, 1) * 1e6
for c in (0.001, 0.01, 0.1, 1.0):
    METH[f"input log2(CPM + {c:g} x median)"] = {g: np.log2(cpm[:, cm].mean(1) + c * np.median(cpm[:, cm].mean(1)[cpm[:, cm].mean(1) > 0])) for g, cm in GROUPS.items()}
mt = (test_fold >= 0) & np.isfinite(y); rows = []
for mn, V in METH.items():
    for g in GROUPS:
        x = V[g]; m = mt & np.isfinite(x); rows.append({"method": mn, "group": g, "n_test_genes": int(m.sum()), "pearson_r": pearsonr(x[m], y[m])[0]})
Dm = pd.DataFrame(rows); Dm.to_csv(E / "level_r.csv", index=False)
W = Dm.pivot(index="method", columns="group", values="pearson_r"); inp = [i for i in W.index if i.startswith("input")]
W.loc["input (best pseudo-count per group)"] = W.loc[inp].max(); pd.set_option("display.width", 250)
print(f"n test genes {int(mt.sum())}; cells {len(C)} {pd.Series(stg).value_counts().to_dict()}"); print(W.round(3).to_string())
