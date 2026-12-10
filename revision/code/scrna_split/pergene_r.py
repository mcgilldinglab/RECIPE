"""9 Dec 2026 (user: scRNA-seq Fig. 6 panels with one point per gene). Per-gene evaluation of the gene-split nanoSPINS runs.

For each split / scenario: test proteins of the target run; truth and prediction averaged over the target condition's matched cells
(the same cells and pairs as code/scrna_t16/eval_fig6de_pairs.py; pair CSVs are checked against the rebuilt truth). ENSMUSP rows whose
truth rows are identical (one gene copied onto several ENSMUSP) are merged into one point (truth = the shared row, prediction = mean
over the merged rows). RECIPE: each training seed, and the mean prediction over the available seeds (ensemble). RNA: per-gene
pseudo-bulk of the target cells' own scRNA counts (several transforms; the comparison uses the best transform on average).
Usage: pergene_r.py SEED [SEED ...]   -> results/scrna_genesplit/pergene/{pergene_r.csv, pergene_points_s<S>_<scenario>.csv}"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

O = Path("/lustre10/scratch/luyingsu/recipe/revision/server_b/results/scrna_genesplit"); OUT = O / "pergene"; OUT.mkdir(exist_ok=True)
KIT = Path("/lustre10/scratch/luyingsu/recipe/from_A_scRNA_knn_20261030")
RNA_CSV = KIT / "data/ms_scbulk_bundle_8353_phase123_20260331/ENSMUSP/scRNA_qc_cells_by_ENSMUSP_all.bulk_intersection.zero_filled.csv"
SEEDS = [int(s) for s in sys.argv[1:]]
SCEN = [("c10_on_c10_test", "C10", "C10"), ("svec_on_svec_test", "SVEC", "SVEC"),
        ("c10_model_on_svec_test", "C10", "SVEC"), ("svec_model_on_c10_test", "SVEC", "C10")]


def fix(p):
    return Path(str(p).replace("/scratch/luyingsu/", "/lustre10/scratch/luyingsu/", 1)) if not str(p).startswith("/lustre10") else Path(p)


def read_ordered(path, order):
    df = pd.read_csv(path); df["protein_id"] = df["protein_id"].astype(str)
    return df.drop_duplicates("protein_id").set_index("protein_id").reindex(order)


def pr(a, b):
    a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


ref = O / "split_s0/phase23/C10/seed0/phase3"
S0 = json.loads((ref / "reports/phase3_nanospins_summary.json").read_text())
order = pd.Index(pd.read_csv(ref / "tables/phase3_nanospins_targets.csv")["protein_id"].astype(str), name="protein_id")
rna = read_ordered(RNA_CSV, order); truth = read_ordered(fix(S0["truth_csv"]), order)
M = pd.read_csv(ref / "tables/phase3_nanospins_matched_cells.csv").sort_values("cell_idx").reset_index(drop=True)
TGT = {}
for tc in ("C10", "SVEC"):
    m = M[M["Cell type"].astype(str) == tc]; cidx = m["cell_idx"].astype(int).to_numpy()
    tm = truth.loc[:, m["Common with Proteomics samples"].astype(str).tolist()].to_numpy(np.float64)
    cnt = rna.iloc[:, cidx].to_numpy(np.float64)                       # proteins x target cells
    cp = np.divide(cnt * 1e4, cnt.sum(0, keepdims=True), out=np.zeros_like(cnt), where=cnt.sum(0, keepdims=True) > 0)
    T = {"pb_log2_cp10k_pc0.01": np.log2(cp.mean(1) + 0.01), "pb_log2_cp10k_pc0.1": np.log2(cp.mean(1) + 0.1),
         "pb_log2_cp10k_pc1": np.log2(cp.mean(1) + 1), "mean_log1p_cp10k": np.log1p(cp).mean(1), "pb_log2_counts_pc1": np.log2(cnt.mean(1) + 1)}
    key = pd.util.hash_pandas_object(pd.DataFrame(tm).round(6).fillna(-999), index=False).to_numpy()
    TGT[tc] = dict(tm=tm, T=T, key=key, ncell=len(cidx))

rows = []
for S in sorted({int(p.name.replace("split_s", "")) for p in O.glob("split_s*")}):
    seeds = [t for t in SEEDS if (O / f"split_s{S}/fig6de_pairs/seed{t}/fig6de_pairs_metrics.csv").exists()]
    if not seeds: continue
    sp = pd.read_csv(O / f"split_s{S}/phase23/C10/seed{seeds[0]}/phase3/tables/phase3_nanospins_targets.csv")["split"].astype(str).to_numpy()
    test_idx = np.where(sp == "test")[0]
    for name, src, tc in SCEN:
        g = TGT[tc]; tm = g["tm"][test_idx]; npr, nc = tm.shape; real = tm.ravel()
        grp = pd.Series(g["key"][test_idx]).factorize()[0]                  # merge identical truth rows (gene copies)
        y = pd.Series(tm.mean(1)).groupby(grp).first().to_numpy()
        P = {}
        for t in seeds:
            pp = pd.read_csv(O / f"split_s{S}/fig6de_pairs/seed{t}/seed{t}_{name}_all.csv")
            assert len(pp) == len(real) and np.allclose(pp["real"].to_numpy(), real, atol=1e-4), f"pair mismatch s{S} seed{t} {name}"
            P[t] = pd.Series(pp["pred"].to_numpy(np.float64).reshape(npr, nc).mean(1)).groupby(grp).mean().to_numpy()
        ens = np.mean([P[t] for t in seeds], 0)
        row = dict(split=S, scenario=name, seeds=" ".join(map(str, seeds)), n_test_rows=npr, n_genes=len(y), n_cells=nc,
                   recipe_r_single_mean=float(np.mean([pr(y, P[t]) for t in seeds])), recipe_r_ensemble=pr(y, ens),
                   **{f"recipe_r_seed{t}": pr(y, P[t]) for t in seeds})
        for k, v in g["T"].items():
            row[f"rna_r__{k}"] = pr(y, pd.Series(v[test_idx]).groupby(grp).mean().to_numpy())
        rows.append(row)
        pd.DataFrame({"real": y, "pred_ensemble": ens, **{f"pred_seed{t}": P[t] for t in seeds},
                      "rna_mean_log1p_cp10k": pd.Series(g["T"]["mean_log1p_cp10k"][test_idx]).groupby(grp).mean().to_numpy()}
                     ).to_csv(OUT / f"pergene_points_s{S}_{name}.csv", index=False)
D = pd.DataFrame(rows); D.to_csv(OUT / "pergene_r.csv", index=False)
rc = [c for c in D.columns if c.startswith("rna_r__")]; best = D[rc].mean().idxmax()
pd.set_option("display.width", 250)
print(D[["split", "scenario", "n_genes", "recipe_r_single_mean", "recipe_r_ensemble", best]].round(3).to_string(index=False))
print("\nbest RNA transform on average:", best)
G = D.groupby("split")[["recipe_r_single_mean", "recipe_r_ensemble"] + rc].mean()
print(G.round(3).to_string()); print("\nmean over splits:\n" + G.mean().round(3).to_string())
print("splits with RECIPE ensemble > best RNA:", int((G.recipe_r_ensemble > G[best]).sum()), "/", len(G))
