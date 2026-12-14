#!/usr/bin/env python3
"""Single-cell Ribo-seq -> protein baselines evaluated exactly like RECIPE's single-cell module.

There is no single-cell protein measurement: every gene has one bulk protein value y (log2(protein / median + 1)), which is the only
label for RECIPE and for the baselines. All methods use the same gene split (train / val / test), are tuned on the validation genes, and
are evaluated once on the test genes as the Pearson / Spearman / R2 between the reference-condition (e.g. Rich) cell mean of the
prediction and y.

--level percell (main benchmark, like RECIPE): one sample = one (cell, gene) pair; the only feature is the gene's log1p expression in
    that cell; trained on reference-condition cells x train genes with label y; predicts every cell x gene (matrix can be saved and used
    for cell-level tests). SVM / KRR are fitted on a random subsample of training rows (--svm-rows / --krr-rows).
--level gene (supplementary): one sample = one gene; features = the gene's log1p expression across all cells; one prediction per gene.
--input-normalization libsize: instead of log1p of the given matrix, per-cell library-size normalisation of the (raw count) matrix and
    log2(x / m + 1), m = median over the bulk-reference genes of the reference-condition pseudo-bulk: the input of RECIPE's revised
    single-cell model (recipe.single_cell_v2), so that baselines and RECIPE see the same input. Use expression_raw.csv with it.
--method NoModel: reference without a model; the prediction is the per-cell input itself (Pearson is scale invariant).
--gene-features recipe3 (with --ppi-csv): add the three gene features of RECIPE's gene-level base (recipe.single_cell_v2.gene_level_base):
    reference-condition pseudo-bulk of the input, detection fraction over all cells, mean label of the gene's PPI neighbours among the
    TRAINING genes (training-label mean when it has none). percell: appended to every (cell, gene) row; gene: appended to the gene's
    profile. Gives the baselines the same gene-level information as RECIPE (review PR #6, M1).

Example (human scRibo-seq, RECIPE split file):
    python run_single_cell_baselines.py --method RF --level percell \
        --expression-csv sc11619genes422cell_normalized.csv --cell-meta-csv cell_meta.csv --condition-column fraction \
        --reference-condition Rich --protein-csv cds_annotations.csv --protein-id-column transcript_id_x --protein-column NC3 \
        --median-csv human_reference.csv --split-csv single_cell_unified_split_rs42.csv --seeds 0 8 12 24 48 --output-dir out/RF
"""
import argparse, itertools, json, os, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

METHODS = ("RF", "XGBoost", "SVM", "KRR", "VanillaNN", "NoModel")


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--level", default="percell", choices=("percell", "gene"))
    p.add_argument("--expression-csv", required=True, help="genes x cells normalised expression; first column = transcript IDs")
    p.add_argument("--cell-meta-csv", required=True, help="cell table; first column = cell names (expression columns)")
    p.add_argument("--condition-column", default="fraction")
    p.add_argument("--reference-condition", default="Rich", help="cells used for training and for the pseudo-bulk evaluation")
    p.add_argument("--protein-csv", required=True, help="table with transcript IDs and the bulk protein column")
    p.add_argument("--protein-id-column", default="transcript_id_x")
    p.add_argument("--protein-column", default="NC3")
    p.add_argument("--median-csv", default=None, help="table whose --protein-column median normalises y (RECIPE: bulk reference table)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--split-csv", help="RECIPE split CSV (columns transcript_id, split in {train,val,test,unlabeled}), same gene order")
    g.add_argument("--split-seed", type=int, help="generate RECIPE's split: genes with y != 0, 25%% held out, then half test / half val")
    p.add_argument("--input-normalization", choices=("log1p", "libsize"), default="log1p",
                   help="log1p of the given matrix (default), or library-size normalisation + log2(x/m+1) as RECIPE v2 (raw counts input)")
    p.add_argument("--reference-genes-csv", default=None, help="libsize: table with transcript_id of the bulk-reference genes (default: --median-csv)")
    p.add_argument("--gene-features", choices=("none", "recipe3"), default="none",
                   help="recipe3: add RECIPE's three gene-level base features (needs --ppi-csv)")
    p.add_argument("--ppi-csv", default=None, help="recipe3: gene x gene PPI matrix in the expression gene order (CSV, header optional)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 8, 12, 24, 48])
    p.add_argument("--svm-rows", type=int, default=20000)
    p.add_argument("--krr-rows", type=int, default=8000)
    p.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    p.add_argument("--save-matrix", action="store_true", help="percell: write the cells x genes prediction matrix per seed")
    p.add_argument("--output-dir", required=True)
    return p.parse_args()


def load_adjacency(path, n):
    """Binary symmetric adjacency without self loops from a gene x gene CSV (header row of column indices optional)."""
    with open(path) as handle:
        first = handle.readline().strip().split(",")
    try:
        [float(v) for v in first]; numeric = True
    except ValueError:
        numeric = False
    M = pd.read_csv(path, header=None, skiprows=0 if numeric else 1).to_numpy(np.float32)
    if numeric and np.array_equal(M[0], np.arange(M.shape[1], dtype=np.float32)):
        M = M[1:]
    assert M.shape == (n, n), f"PPI matrix {M.shape} does not match {n} genes"
    import scipy.sparse as sp
    A = sp.csr_matrix((M != 0).astype(np.float64)); A.setdiag(0); A.eliminate_zeros()
    return A


def strip(ids):
    return pd.Index(ids).astype(str).str.split(".").str[0]


def main():
    a = parse(); out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    log = lambda *m: print(f"[{time.time() - t0:7.0f}s]", *m, flush=True)

    expn = pd.read_csv(a.expression_csv, index_col=0).fillna(0)
    genes, cells = strip(expn.index), expn.columns
    meta = pd.read_csv(a.cell_meta_csv, index_col=0); meta = meta[~meta.index.duplicated()]
    cond = meta.reindex(cells)[a.condition_column].to_numpy(); ref = cond == a.reference_condition
    assert ref.sum() > 0, f"no cells with {a.condition_column} == {a.reference_condition}"
    prot = pd.read_csv(a.protein_csv); prot["tx"] = strip(prot[a.protein_id_column])
    raw = prot.drop_duplicates("tx").set_index("tx")[a.protein_column].reindex(genes).fillna(0).to_numpy(float)
    med = np.median(pd.read_csv(a.median_csv)[a.protein_column].values) if a.median_csv else np.median(prot[a.protein_column].dropna().values)
    y = np.log2(raw / med + 1)

    if a.split_csv:
        s = pd.read_csv(a.split_csv); assert (strip(s.transcript_id) == genes).all(), "split CSV gene order differs from the expression matrix"
        tr, va, te = (np.where(s.split.to_numpy() == k)[0] for k in ("train", "val", "test"))
    else:
        valid = np.where(y != 0)[0]
        tr, tmp = train_test_split(valid, test_size=0.25, random_state=a.split_seed)
        te, va = train_test_split(tmp, test_size=0.5, random_state=a.split_seed)  # test = first output (as RECIPE)
    assert len(set(tr) & set(te)) == 0 and len(set(tr) & set(va)) == 0 and len(set(va) & set(te)) == 0
    log(a.method, a.level, "genes", len(genes), "cells", len(cells), "reference cells", int(ref.sum()), "train/val/test", len(tr), len(va), len(te))

    if a.input_normalization == "libsize":
        C = np.clip(expn.to_numpy(np.float64), 0, None); tot = C.sum(0); L = C / np.where(tot > 0, tot, 1.0) * np.median(tot[tot > 0])
        refg = np.isin(np.asarray(genes), strip(pd.read_csv(a.reference_genes_csv or a.median_csv).transcript_id).to_numpy())
        X = np.log2(L / float(np.median(L[refg][:, ref].mean(1))) + 1.0).astype(np.float32)  # genes x cells
    else:
        X = np.log1p(np.clip(expn.to_numpy(np.float32), 0, None))  # genes x cells

    G3 = None
    if a.gene_features == "recipe3":
        if not a.ppi_csv:
            raise SystemExit("--gene-features recipe3 needs --ppi-csv")
        A = load_adjacency(a.ppi_csv, len(genes)); is_tr = np.zeros(len(genes)); is_tr[tr] = 1.0; cnt = A @ is_tr
        nb = np.where(cnt > 0, (A @ (is_tr * y)) / np.maximum(cnt, 1), y[tr].mean())
        G3 = np.column_stack([X[:, ref].mean(1), (expn.to_numpy() > 0).mean(1), nb]).astype(np.float32)
        log("gene features recipe3 (pseudo-bulk, detection, PPI training-neighbour label)")

    if a.method == "NoModel":  # no fitting: prediction = per-cell input
        def metrics0(idx):
            t, p_ = y[idx], X[idx][:, ref].mean(1); return {"pearson": pearsonr(t, p_)[0], "spearman": spearmanr(t, p_)[0], "r2": r2_score(t, p_)}
        r = {"method": "NoModel", "level": a.level, "seed": -1, "input_normalization": a.input_normalization, "gene_features": a.gene_features}
        for nm, idx in (("train", tr), ("val", va), ("test", te)):
            r.update({f"{nm}_{k}": v for k, v in metrics0(idx).items()})
        pd.DataFrame([r]).to_csv(out / f"NoModel_{a.level}_runs.csv", index=False); log("NoModel", {k: round(v, 4) for k, v in r.items() if k.startswith("test_")})
        if a.save_matrix:
            pd.DataFrame(X.T, index=cells, columns=genes).to_csv(out / "NoModel_seed0.csv", float_format="%.5f")
        return

    if a.level == "percell":
        def rows(g_idx, c_idx):
            r = X[np.ix_(np.asarray(g_idx), np.asarray(c_idx))].T.reshape(-1, 1)  # cell-major (cell, gene) rows, 1 feature
            return r if G3 is None else np.hstack([r, np.tile(G3[np.asarray(g_idx)], (len(c_idx), 1))])
        rc = np.where(ref)[0]
        Xtr, ytr = rows(tr, rc), np.tile(y[tr], len(rc)); Xva, yva = rows(va, rc), np.tile(y[va], len(rc))
    else:
        if G3 is not None:
            X = np.hstack([X, G3])
        Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]
    scaler = StandardScaler().fit(Xtr)  # training rows only

    def make(prm, seed):
        if a.method == "RF":
            return RandomForestRegressor(n_estimators=300 if a.level == "percell" else 500, max_samples=0.3 if a.level == "percell" else None,
                                         n_jobs=a.n_jobs, random_state=seed, **prm)
        if a.method == "XGBoost":
            import xgboost as xgb
            return xgb.XGBRegressor(n_estimators=2000, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, early_stopping_rounds=50,
                                    tree_method="hist", n_jobs=a.n_jobs, random_state=seed, **prm)
        if a.method == "SVM":
            return SVR(kernel="rbf", gamma="scale", cache_size=4000, **prm)
        if a.method == "KRR":
            return KernelRidge(kernel="rbf", **prm)
        return MLPRegressor(hidden_layer_sizes=(256, 64), early_stopping=True, validation_fraction=0.1, max_iter=200,
                            batch_size=1024 if a.level == "percell" else 64, random_state=seed, **prm)

    nf = Xtr.shape[1]
    grid = {"RF": {"max_features": [0.33, 1.0] if a.level == "gene" else [1.0], "min_samples_leaf": [5, 50] if a.level == "percell" else [1, 3, 10]},
            "XGBoost": {"max_depth": [4, 6, 8]},
            "SVM": {"C": [0.3, 1.0, 3.0], "epsilon": [0.1]},
            "KRR": {"alpha": [0.1, 1.0], "gamma": [0.3 / nf, 1.0 / nf]},
            "VanillaNN": {"alpha": [1e-4, 1e-3], "learning_rate_init": [1e-3]}}[a.method]

    def fit(prm, seed):
        Xa, ya = scaler.transform(Xtr), ytr
        sub = {"SVM": a.svm_rows, "KRR": a.krr_rows}.get(a.method)
        if sub and a.level == "percell" and len(ya) > sub:
            i = np.random.default_rng(seed).choice(len(ya), sub, replace=False); Xa, ya = Xa[i], ya[i]
        m = make(prm, seed)
        if a.method == "XGBoost":
            m.fit(Xa, ya, eval_set=[(scaler.transform(Xva), yva)], verbose=False)
        else:
            m.fit(Xa, ya)
        return m

    def predict_genes(m, g_idx):
        """gene-level prediction: percell -> reference-cell mean of per-cell predictions"""
        g_idx = np.asarray(g_idx)
        if a.level == "gene":
            return m.predict(scaler.transform(X[g_idx]))
        return predict_cells(m, g_idx, np.where(ref)[0]).mean(0)

    def predict_cells(m, g_idx, c_idx, chunk=200000):
        F = scaler.transform(rows(g_idx, c_idx))
        if a.method == "SVM":
            from joblib import Parallel, delayed
            parts = np.array_split(np.arange(len(F)), max(a.n_jobs * 4, 1))
            p = np.concatenate(Parallel(n_jobs=a.n_jobs)(delayed(m.predict)(F[i]) for i in parts if len(i)))
        else:
            step = 20000 if a.method == "KRR" else chunk
            p = np.concatenate([m.predict(F[i:i + step]) for i in range(0, len(F), step)])
        return p.reshape(len(c_idx), len(g_idx))

    def metrics(idx, pred):
        t = y[idx]; return {"pearson": pearsonr(t, pred)[0], "spearman": spearmanr(t, pred)[0], "r2": r2_score(t, pred)}

    keys, tune = list(grid), []
    for vals in itertools.product(*grid.values()):
        prm = dict(zip(keys, vals)); m = fit(prm, a.seeds[0])
        met = metrics(va, predict_genes(m, va)); tune.append({**prm, **{f"val_{k}": v for k, v in met.items()}}); log("tune", prm, met)
    tune = pd.DataFrame(tune); tune.to_csv(out / f"{a.method}_{a.level}_tuning.csv", index=False)
    best = tune.sort_values("val_pearson", ascending=False).iloc[0][keys].to_dict()
    best = {k: (int(v) if k in ("max_depth", "min_samples_leaf") else float(v)) for k, v in best.items()}
    json.dump(best, open(out / f"{a.method}_{a.level}_best_params.json", "w")); log("best", best)

    res = []
    for s in a.seeds:
        m = fit(best, s); r = {"method": a.method, "level": a.level, "seed": s, "input_normalization": a.input_normalization,
                               "gene_features": a.gene_features, **best}
        for nm, idx in (("train", tr), ("val", va), ("test", te)):
            r.update({f"{nm}_{k}": v for k, v in metrics(idx, predict_genes(m, idx)).items()})
        res.append(r); log("seed", s, {k: round(v, 4) for k, v in r.items() if k.startswith("test_")})
        if a.save_matrix and a.level == "percell":
            P = np.empty((len(cells), len(genes)), np.float32); ac = np.arange(len(cells))
            for i in range(0, len(genes), 1500):
                gi = np.arange(i, min(i + 1500, len(genes))); P[:, gi] = predict_cells(m, gi, ac)
            pd.DataFrame(P, index=cells, columns=genes).to_csv(out / f"{a.method}_seed{s}.csv", float_format="%.5f")
        pd.DataFrame(res).to_csv(out / f"{a.method}_{a.level}_runs.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
