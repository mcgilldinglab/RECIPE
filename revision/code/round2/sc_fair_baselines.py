"""Fair gene-level baselines for the single-cell Ribo-seq task (Fig. 7e/f, Fig. 6a held-out r), 3 Dec 2026.

Same target and split as RECIPE / fig6_predp_scan.py: y = log2(bulk NC3 / median + 1); genes with y != 0 split 0.75 / 0.125 / 0.125
(train_test_split random_state 42) -> 3,044 train / 507 test genes. Baselines are trained on train genes only and predict protein (unlike
the author's 7e/f baselines, whose target was the gene's own Ribo-seq expression).
Per-gene features (the inputs RECIPE sees, aggregated over cells):
  ribo   : Ribo-seq mean over Rich cells, mean over all cells, and mean per deprivation fraction (5)
  pause  : high-pause counts per fraction, version-stripped join (= PAUSE=corrected) (5)
  seq    : DNABERT embedding (single_cell_transfer_sequence.npy, 9,216 dims) -> PCA 64 (fit on all genes, unsupervised)
  ppi    : mean y of PPI neighbours among TRAIN genes only, and number of such neighbours (2)
Feature sets: cells (per-cell profile, 421), cells+pause+seq+ppi, ribo, ribo+pause, seq, ribo+pause+seq, all (+ppi). Models: Ridge, RF, HistGBM, SVR (RBF), MLP. Seeds 0 8 12 24 48.
Also reports the no-model reference (Ribo Rich-mean vs y).
Usage: sc_fair_baselines.py OUT_DIR"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

R = Path("/scratch/luyingsu/recipe"); A = R / "from_A_round2/proj"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
NJ = int(__import__("os").environ.get("SLURM_CPUS_PER_TASK", "1"))

expn = pd.read_csv(A / "data/sc11619genes422cell_normalized.csv", index_col=0).fillna(0)
genes = expn.index.str.split(".").str[0]
meta = pd.read_csv(A / "brforepridictmeta_dataall.csv", index_col=0); meta = meta[~meta.index.duplicated()]
frac = meta.reindex(expn.columns).fraction.to_numpy()
cds = pd.read_csv(R / "RECIPE/data/pausing/cds_annotations.csv"); cds["tx"] = cds.transcript_id_x.astype(str).str.split(".").str[0]
nc3 = cds.drop_duplicates("tx").set_index("tx").NC3.reindex(genes).fillna(0).to_numpy()
bulk = pd.read_csv(R / "RECIPE/data/bulk/human_reference.csv"); y = np.log2(nc3 / np.median(bulk.NC3.values) + 1)
valid = np.where(y != 0)[0]; SPLIT_SEED = int(__import__('os').environ.get('SPLIT_SEED', '42'))  # 3 Dec: as RECIPE (b2_sc_stage2.py)
tr, tmp = train_test_split(valid, test_size=0.25, random_state=SPLIT_SEED); te, va = train_test_split(tmp, test_size=0.5, random_state=SPLIT_SEED)
print("genes", len(genes), "train", len(tr), "test", len(te), "val", len(va), flush=True)

X = expn.to_numpy(dtype=np.float64); FR = ["Rich", "Leu3h", "Leu6h", "Arg3h", "Arg6h"]
ribo = np.column_stack([X[:, frac == "Rich"].mean(1), X.mean(1)] + [X[:, frac == f].mean(1) for f in FR])
pz = []
for f in FR:
    p = pd.read_csv(R / f"from_A_round2/pause/pause_scorescdsallscribo293{f}_dedup3sball.csv"); p["tx"] = p.Gene.astype(str).str.split(".").str[0]
    pz.append(p.groupby("tx").High_Pause_Counts.max().reindex(genes).fillna(0).to_numpy())
pause = np.log1p(np.column_stack(pz))
seq = np.load(R / "RECIPE/data/bulk/single_cell_transfer_sequence.npy").astype(np.float64)
seq = PCA(64, random_state=0).fit_transform(StandardScaler().fit_transform(seq)); print("seq PCA done", flush=True)
M = pd.read_csv(R / "RECIPE/data/networks/single_cell_transfer_ppi.csv").to_numpy(dtype=np.float32)
assert M.shape == (len(genes), len(genes)), M.shape
M = (M != 0).astype(np.float32); np.fill_diagonal(M, 0)
istr = np.zeros(len(genes), np.float32); istr[tr] = 1
ncnt = M @ istr; nsum = M @ (istr * y.astype(np.float32))
ppi = np.column_stack([np.where(ncnt > 0, nsum / np.maximum(ncnt, 1), y[tr].mean()), np.log1p(ncnt)]); del M
print("PPI features done", flush=True)

cells = np.log1p(np.clip(X, 0, None))  # per-cell profile (421 features), as in the author's 2507banchmarkjiqixuexi RF/XGB/SVM
FS = {"cells": [cells], "cells+pause+seq+ppi": [cells, pause, seq, ppi], "ribo": [ribo], "ribo+pause": [ribo, pause], "seq": [seq], "ribo+pause+seq": [ribo, pause, seq], "all": [ribo, pause, seq, ppi]}
def models(s):
    return {"Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 30))),
            "RF": RandomForestRegressor(500, min_samples_leaf=3, max_features=0.33, n_jobs=NJ, random_state=s),
            "HistGBM": HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=True, validation_fraction=0.125, random_state=s),
            "SVR": make_pipeline(StandardScaler(), SVR(C=1.0, epsilon=0.1)),
            "MLP": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-3, early_stopping=True, max_iter=1000, random_state=s))}
def met(t, p):
    return {"pearson": pearsonr(t, p)[0], "spearman": spearmanr(t, p)[0], "r2": r2_score(t, p)}

rows = []
for split, idx in (("train(e)", tr), ("test(f)", te)):
    rows.append({"features": "none", "model": "Ribo Rich-mean (no model)", "seed": -1, "split": split, **met(y[idx], ribo[idx, 0])})
for fs, parts in FS.items():
    F = np.column_stack(parts)
    for s in (0, 8, 12, 24, 48):
        for name, m in models(s).items():
            if name in ("Ridge", "SVR") and s != 0:
                continue  # deterministic
            m.fit(F[tr], y[tr])
            for split, idx in (("train(e)", tr), ("test(f)", te)):
                rows.append({"features": fs, "model": name, "seed": s, "split": split, **met(y[idx], m.predict(F[idx]))})
        print(fs, "seed", s, "done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "sc_fair_baselines_runs.csv", index=False)
d = pd.DataFrame(rows); d.to_csv(OUT / "sc_fair_baselines_runs.csv", index=False)
s = d.groupby(["split", "features", "model"])[["pearson", "spearman", "r2"]].agg(["mean", "std", "count"]).round(4)
s.to_csv(OUT / "sc_fair_baselines_summary.csv"); print(s.to_string())
