"""Per-cell baselines for the single-cell Ribo-seq task (fair counterpart of RECIPE single-cell, Fig. 7e/f, 6b/c, S6c/d), 3 Dec 2026.

Every method predicts a value for every (cell, gene), like RECIPE, and is evaluated exactly like RECIPE.
  sample  : one (cell, gene) pair
  features: only what RECIPE also sees for that cell (no cross-cell statistics of the gene):
            x      = the gene's normalised expression in this cell, log1p  (RECIPE input: per-cell normalised expression)
            ppi_x  = mean log1p expression of the gene's PPI neighbours in this cell (RECIPE stage 1: GNN over the PPI network)
            pause  = log1p high-pause count of the gene in this cell's fraction (RECIPE: pause vector of the cell's fraction)
            seq    = DNABERT embedding -> PCA 64 (unsupervised, all genes)
            ppi_y  = mean bulk y of PPI neighbours among TRAIN genes, log PPI degree to train genes
  label   : bulk protein of the gene, y = log2(NC3 / median + 1) (same weak label as RECIPE)
  training: Rich cells x train genes (RECIPE stage 2: loss on the Rich-cell mean vs bulk y), unified split rs42 (3,044 / 508 / 507)
  tuning  : small grid per method, chosen by Pearson r of the Rich-cell mean prediction vs y on the 508 VALIDATION genes
  final   : best setting, seeds 0 8 12 24 48; prediction for all 421 cells x 11,619 genes; matrix saved (cells x genes CSV, same format
            as RECIPE seed*.csv) for fig6_redraw.py (6a, 6b/c, S6c/d).
  SVM / KRR cannot be fitted on ~195k rows: fitted on a random subsample of training rows (SUB_SVR / SUB_KRR rows, drawn per seed).
Usage: sc_percell_baselines.py METHOD OUT_DIR      METHOD in RF XGBoost SVM KRR VanillaNN
"""
import os, sys, json, itertools, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

METHOD, OUT = sys.argv[1], Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", "1")); SEEDS = [0, 8, 12, 24, 48]; SUB_SVR, SUB_KRR = 20000, 8000
R = Path("/scratch/luyingsu/recipe"); A = R / "from_A_round2/proj"
t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)

# ---------------- data (same files / split as RECIPE, fig6_predp_scan.py, b2_sc_stage2.py) ----------------
expn = pd.read_csv(A / "data/sc11619genes422cell_normalized.csv", index_col=0).fillna(0)  # genes x cells
cells = expn.columns; genes = expn.index.str.split(".").str[0]; NG, NC = len(genes), len(cells)
meta = pd.read_csv(A / "brforepridictmeta_dataall.csv", index_col=0); meta = meta[~meta.index.duplicated()]
frac = meta.reindex(cells).fraction.to_numpy(); rich = frac == "Rich"
cds = pd.read_csv(R / "RECIPE/data/pausing/cds_annotations.csv"); cds["tx"] = cds.transcript_id_x.astype(str).str.split(".").str[0]
nc3 = cds.drop_duplicates("tx").set_index("tx").NC3.reindex(genes).fillna(0).to_numpy()
bulk = pd.read_csv(R / "RECIPE/data/bulk/human_reference.csv"); y = np.log2(nc3 / np.median(bulk.NC3.values) + 1)
SPLIT_SEED = int(os.environ.get("SPLIT_SEED", "42"))  # same definition as b2_sc_stage2.py (RECIPE): test = first output of the 2nd split
valid = np.where(y != 0)[0]; tr, tmp = train_test_split(valid, test_size=0.25, random_state=SPLIT_SEED); te, va = train_test_split(tmp, test_size=0.5, random_state=SPLIT_SEED)
f = R / ("revision/server_b/results/sc_unified_split/" + ("single_cell_unified_split_rs42.csv" if SPLIT_SEED == 42 else f"single_cell_split_rs{SPLIT_SEED}.csv"))
if f.exists():  # RECIPE's split file for this seed: must be identical
    split = pd.read_csv(f); assert (split.transcript_id.astype(str).str.split(".").str[0].to_numpy() == np.asarray(genes)).all()
    assert all(set(np.where(split.split.to_numpy() == s)[0]) == set(v) for s, v in (("train", tr), ("val", va), ("test", te))), "split differs from RECIPE's"
    log("split checked against", f.name)
log(METHOD, "split seed", SPLIT_SEED, "genes", NG, "cells", NC, "rich", rich.sum(), "train/val/test", len(tr), len(va), len(te))

X = np.log1p(np.clip(expn.to_numpy(np.float32), 0, None))  # genes x cells
FR = ["Rich", "Leu3h", "Leu6h", "Arg3h", "Arg6h"]
pz = {}
for f in FR:
    p = pd.read_csv(R / f"from_A_round2/pause/pause_scorescdsallscribo293{f}_dedup3sball.csv"); p["tx"] = p.Gene.astype(str).str.split(".").str[0]
    pz[f] = np.log1p(p.groupby("tx").High_Pause_Counts.max().reindex(genes).fillna(0).to_numpy()).astype(np.float32)
pause_gc = np.column_stack([pz[f] if f in pz else np.zeros(NG, np.float32) for f in frac])  # genes x cells
seq = np.load(R / "RECIPE/data/bulk/single_cell_transfer_sequence.npy").astype(np.float32)
seq = PCA(64, random_state=0).fit_transform(StandardScaler().fit_transform(seq)).astype(np.float32); log("seq PCA done")
M = sp.csr_matrix((pd.read_csv(R / "RECIPE/data/networks/single_cell_transfer_ppi.csv").to_numpy(np.float32) != 0).astype(np.float32))
assert M.shape == (NG, NG); M.setdiag(0); M.eliminate_zeros()
deg = np.asarray(M.sum(1)).ravel(); ppi_x = (M @ X) / np.maximum(deg, 1)[:, None]  # genes x cells
istr = np.zeros(NG, np.float32); istr[tr] = 1; ncnt = M @ istr; nsum = M @ (istr * y.astype(np.float32))
static = np.column_stack([seq, np.where(ncnt > 0, nsum / np.maximum(ncnt, 1), y[tr].mean()), np.log1p(ncnt)]).astype(np.float32)  # genes x 66
log("features done")


FEATS = os.environ.get("FEATS", "all")  # "all" = features above; "expr" = only x (the gene's expression in this cell)
log("feature set", FEATS)


def rows(g_idx, c_idx):
    """feature rows for all (cell, gene) pairs, cell-major"""
    G = np.asarray(g_idx); out = []
    for c in c_idx:
        out.append(X[G, c][:, None] if FEATS == "expr" else np.column_stack([X[G, c], ppi_x[G, c], pause_gc[G, c], static[G]]))
    return np.vstack(out).astype(np.float32)


Xtr = rows(tr, np.where(rich)[0]); ytr = np.tile(y[tr], rich.sum()).astype(np.float32)
Xva = rows(va, np.where(rich)[0]); yva = np.tile(y[va], rich.sum()).astype(np.float32)
scaler = StandardScaler().fit(Xtr)  # train rows only
log("train rows", Xtr.shape, "val rows", Xva.shape)


def make(params, seed):
    if METHOD == "RF":
        return RandomForestRegressor(n_estimators=300, max_samples=0.3, n_jobs=NJ, random_state=seed, **params)
    if METHOD == "XGBoost":
        import xgboost as xgb
        return xgb.XGBRegressor(n_estimators=2000, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, early_stopping_rounds=50,
                                tree_method="hist", n_jobs=NJ, random_state=seed, **params)
    if METHOD == "SVM":
        return SVR(kernel="rbf", gamma="scale", cache_size=4000, **params)
    if METHOD == "KRR":
        return KernelRidge(kernel="rbf", **params)
    if METHOD == "VanillaNN":
        return MLPRegressor(hidden_layer_sizes=(256, 64), early_stopping=True, validation_fraction=0.1, max_iter=200, batch_size=1024,
                            random_state=seed, **params)


GRID = {"RF": {"max_features": [0.33, 0.66], "min_samples_leaf": [5, 50]},
        "XGBoost": {"max_depth": [4, 6, 8]},
        "SVM": {"C": [0.3, 1.0, 3.0], "epsilon": [0.1]},
        "KRR": {"alpha": [0.1, 1.0], "gamma": [0.3 / Xtr.shape[1], 1.0 / Xtr.shape[1]]},
        "VanillaNN": {"alpha": [1e-4, 1e-3], "learning_rate_init": [1e-3]}}[METHOD]


def fit(params, seed):
    rng = np.random.default_rng(seed); Xa, ya = scaler.transform(Xtr), ytr
    sub = {"SVM": SUB_SVR, "KRR": SUB_KRR}.get(METHOD)
    if sub:
        i = rng.choice(len(ya), sub, replace=False); Xa, ya = Xa[i], ya[i]
    m = make(params, seed)
    if METHOD == "XGBoost":
        m.fit(Xa, ya, eval_set=[(scaler.transform(Xva), yva)], verbose=False)  # early stopping on validation genes
    else:
        m.fit(Xa, ya)
    return m


def predict(m, g_idx, c_idx):
    F = scaler.transform(rows(g_idx, c_idx))
    if METHOD == "SVM":  # libsvm predicts single-threaded: chunks in parallel processes
        from joblib import Parallel, delayed
        ch = np.array_split(np.arange(len(F)), max(NJ * 4, 1))
        out = np.concatenate(Parallel(n_jobs=NJ)(delayed(m.predict)(F[i]) for i in ch if len(i)))
    else:
        bs = 20000 if METHOD == "KRR" else 200000  # KRR: kernel block rows x 8,000 support rows
        out = np.concatenate([m.predict(F[i:i + bs]) for i in range(0, len(F), bs)])
    return out.reshape(len(c_idx), len(g_idx))


def pb_metrics(P_rich, idx):
    pb = P_rich.mean(0); t = y[idx]
    return {"pearson": pearsonr(t, pb)[0], "spearman": spearmanr(t, pb)[0], "r2": r2_score(t, pb)}


# ---------------- tuning on validation genes (seed 0) ----------------
keys = list(GRID); tune = []
for vals in itertools.product(*GRID.values()):
    prm = dict(zip(keys, vals)); m = fit(prm, 0)
    met = pb_metrics(predict(m, va, np.where(rich)[0]), va); tune.append({**prm, **{f"val_{k}": v for k, v in met.items()}}); log("tune", prm, met)
tune = pd.DataFrame(tune); tune.to_csv(OUT / f"{METHOD}_tuning.csv", index=False)
best = {k: (v.item() if hasattr(v, "item") else v) for k, v in tune.sort_values("val_pearson", ascending=False).iloc[0][keys].to_dict().items()}
best = {k: (int(v) if k in ("max_depth", "min_samples_leaf") else v) for k, v in best.items()}
log("best", best); json.dump(best, open(OUT / f"{METHOD}_best_params.json", "w"))

# ---------------- final runs: 5 seeds, all cells x all genes ----------------
res = []; allc = np.arange(NC); allg = np.arange(NG)
for s in SEEDS:
    m = fit(best, s)
    P = np.empty((NC, NG), np.float32)
    for i in range(0, NG, 1500):
        g = allg[i:i + 1500]; P[:, g] = predict(m, g, allc)
    Pr = P[rich]
    r = {"method": METHOD, "seed": s, **best}
    for nm, idx in (("train", tr), ("val", va), ("test", te)):
        r.update({f"{nm}_{k}": v for k, v in pb_metrics(Pr[:, idx], idx).items()})
    r["pred_sd_across_cells_test_mean"] = float(P[:, te].std(0).mean()); res.append(r); log("seed", s, {k: round(v, 4) for k, v in r.items() if k.startswith("test_")})
    pd.DataFrame(P, index=cells, columns=genes).to_csv(OUT / f"{METHOD}_seed{s}.csv", float_format="%.5f")
    pd.DataFrame(res).to_csv(OUT / f"{METHOD}_runs.csv", index=False)
log("done")
