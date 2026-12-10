"""RNA-only baseline for the Fig. 6d/e scRNA-seq (nanoSPINS C10 / SVEC) evaluation of the shared-split RECIPE runs (9 Dec 2026).

Pairs are rebuilt exactly as code/scrna_t16/eval_fig6de_pairs.py forms them:
  matched cells  = phase3_nanospins_matched_cells.csv (mapping xlsx; one scRNA barcode <-> one nanoSPINS sample), sorted by scRNA
                   cell index, restricted to the TARGET condition ("Cell type");
  test proteins  = rows of phase3_nanospins_targets.csv of the TARGET run with split == "test" (bundle ENSMUSP order);
  pair order     = protein-major (test proteins in bundle order), cell-minor; pairs with non-finite truth dropped;
  real           = truth_csv value (nanoSPINS imputed log2 protein intensity, mapped gene -> ENSMUSP), no transform.
The RNA of the pair is the target cell's own scRNA count of the same ENSMUSP row in the bundle matrix
scRNA_qc_cells_by_ENSMUSP_all.bulk_intersection.zero_filled.csv (the matrix the pipeline uses; gene -> ENSMUSP mapping done there).
The reconstructed 'real' vector is checked against every RECIPE pair CSV, which then gives protein ids to RECIPE predictions too
(within-protein correlations). The RNA baseline does not depend on the training seed.
Usage: rna_baseline.py   (writes results/scrna_split/rna_baseline/)"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

O = Path("/lustre10/scratch/luyingsu/recipe/revision/server_b/results/scrna_split"); OUT = O / "rna_baseline"; OUT.mkdir(exist_ok=True)
KIT = Path("/lustre10/scratch/luyingsu/recipe/from_A_scRNA_knn_20261030")
RNA_CSV = KIT / "data/ms_scbulk_bundle_8353_phase123_20260331/ENSMUSP/scRNA_qc_cells_by_ENSMUSP_all.bulk_intersection.zero_filled.csv"
SPLITS = [0, 5, 12, 1105, 1, 8, 24, 42, 2, 7, 9, 11, 16, 15]; TSEEDS = [0, 8, 12, 24, 48]
SCEN = [("c10_on_c10_test", "C10", "C10"), ("svec_on_svec_test", "SVEC", "SVEC"),
        ("c10_model_on_svec_test", "C10", "SVEC"), ("svec_model_on_c10_test", "SVEC", "C10")]


def fix(p):  # summaries store /scratch/luyingsu/... paths
    return Path(str(p).replace("/scratch/luyingsu/", "/lustre10/scratch/luyingsu/", 1)) if not str(p).startswith("/lustre10") else Path(p)


def read_ordered(path, order):
    df = pd.read_csv(path); df["protein_id"] = df["protein_id"].astype(str)
    return df.drop_duplicates("protein_id").set_index("protein_id").reindex(order)


def pr(a, b):
    a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def within(real, pred, nprot):
    """mean over proteins of Pearson r across cells (constant prediction -> r = 0), and between-protein r of the per-protein means"""
    R, P = real.reshape(nprot, -1), pred.reshape(nprot, -1); rs = []
    for i in range(nprot):
        r = pr(R[i], P[i]); rs.append(0.0 if np.isnan(r) else r)
    return float(np.mean(rs)), pr(R.mean(1), P.mean(1))


def norm_rows(x, s=1e4):
    t = x.sum(1, keepdims=True); return np.divide(x * s, t, out=np.zeros_like(x), where=t > 0)


def knn_idx(counts_cells, k=7, n_pcs=20, seed=0):  # same construction as build_pca_knn_edge_index (log1p CP10k, PCA 20, k = 7)
    v = np.log1p(norm_rows(counts_cells)); red = PCA(n_components=min(n_pcs, *v.shape), random_state=seed).fit_transform(v)
    return NearestNeighbors(n_neighbors=min(k + 1, len(v))).fit(red).kneighbors(red)[1]  # includes the cell itself


def rna_transforms(counts_cells):
    """counts_cells: target matched cells x proteins (raw UMI). Returns dict name -> proteins x cells."""
    cp = norm_rows(counts_cells); nb = knn_idx(counts_cells); lg = np.log1p(cp); T = {}
    T["log1p_cp10k"] = lg                                    # = log2(CP10k + 1) up to scale; the pipeline's normalisation
    for pc in (0.01, 0.1, 10.0): T[f"log2_cp10k_pc{pc:g}"] = np.log2(cp + pc)
    T["log2_counts_pc1"] = np.log2(counts_cells + 1.0)       # no library-size normalisation
    T["knn7_mean_log1p_cp10k"] = lg[nb].mean(1)              # cell + its 7 PCA-KNN neighbours (the model's cell graph)
    T["knn7_log2_meancp10k_pc0.1"] = np.log2(cp[nb].mean(1) + 0.1)
    T["pseudobulk_log2_cp10k_pc0.1"] = np.repeat(np.log2(cp.mean(0, keepdims=True) + 0.1), len(cp), 0)  # constant over cells
    return {k: v.T for k, v in T.items()}


ref = O / "split_s42/phase23/C10/seed0/phase3"
S0 = json.loads((ref / "reports/phase3_nanospins_summary.json").read_text())
order = pd.Index(pd.read_csv(ref / "tables/phase3_nanospins_targets.csv")["protein_id"].astype(str), name="protein_id")
rna = read_ordered(RNA_CSV, order); truth = read_ordered(fix(S0["truth_csv"]), order)
hid_cells = pd.read_csv(O / "split_s42/phase23/C10/seed0/phase2_hidden_cache/phase2_hidden_cell_names.csv")["cell_name"].astype(str).tolist()
assert list(rna.columns) == hid_cells, "scRNA matrix cell order != hidden-cache cell order"
M = pd.read_csv(ref / "tables/phase3_nanospins_matched_cells.csv").sort_values("cell_idx").reset_index(drop=True)
print("truth", fix(S0["truth_csv"]), "\nrna", RNA_CSV, "\nmapping", S0["mapping_xlsx"], f"\nmatched cells {len(M)}", M["Cell type"].value_counts().to_dict(), flush=True)

TGT = {}
for tc in ("C10", "SVEC"):
    m = M[M["Cell type"].astype(str) == tc]; cidx = m["cell_idx"].astype(int).to_numpy()
    tm = truth.loc[:, m["Common with Proteomics samples"].astype(str).tolist()].to_numpy(np.float64)  # proteins x target cells
    cnt = rna.iloc[:, cidx].to_numpy(np.float64).T                                                     # target cells x proteins
    TGT[tc] = dict(tm=tm, T=rna_transforms(cnt), ncell=len(cidx))
TNAMES = list(TGT["C10"]["T"])
# truth rows of different ENSMUSP of one gene are copies (gene -> ENSMUSP mapping): flag test proteins with an identical train/val row
allm = truth.loc[:, M["Common with Proteomics samples"].astype(str).tolist()].round(6)
rowkey = pd.util.hash_pandas_object(allm.fillna(-999), index=False).to_numpy()

per_run, rows = [], []
for S in SPLITS:
    tg = {(c, t): pd.read_csv(O / f"split_s{S}/phase23/{c}/seed{t}/phase3/tables/phase3_nanospins_targets.csv") for c in ("C10", "SVEC") for t in TSEEDS}
    for (c, t), d in tg.items():
        assert d["protein_id"].astype(str).tolist() == order.tolist()
        mc = pd.read_csv(O / f"split_s{S}/phase23/{c}/seed{t}/phase3/tables/phase3_nanospins_matched_cells.csv").sort_values("cell_idx").reset_index(drop=True)
        assert mc[["Cell Barcode", "Common with Proteomics samples", "Cell type", "cell_idx"]].astype(str).equals(M[["Cell Barcode", "Common with Proteomics samples", "Cell type", "cell_idx"]].astype(str))
    sp = tg[("C10", 0)]["split"].astype(str).to_numpy()
    assert all((d["split"].astype(str).to_numpy() == sp).all() for d in tg.values()), f"split {S}: phase-3 splits differ between runs"
    test_idx = np.where(sp == "test")[0]; trv = set(rowkey[np.isin(sp, ["train", "val"])])
    twin = np.array([rowkey[g] in trv for g in test_idx])
    for name, src, tc in SCEN:
        tm = TGT[tc]["tm"][test_idx]; fin = np.isfinite(tm); assert fin.all(), "non-finite truth among test pairs"
        real = tm.ravel(); npr = len(test_idx); rec = []
        for t in TSEEDS:
            met = pd.read_csv(O / f"split_s{S}/fig6de_pairs/seed{t}/fig6de_pairs_metrics.csv")
            r_met = float(met.query("scenario == @name and proteins == 'all'")["pearson_r"].iloc[0])
            f = O / f"split_s{S}/fig6de_pairs/seed{t}/seed{t}_{name}_all.csv"
            d = dict(split=S, seed=t, scenario=name, pooled_r_metrics=r_met)
            if f.exists():
                pp = pd.read_csv(f); assert len(pp) == len(real) and np.allclose(pp["real"].to_numpy(), real, atol=1e-4), f"pair mismatch {f}"
                pred = pp["pred"].to_numpy(np.float64); w, b = within(real, pred, npr); nt = ~np.repeat(twin, TGT[tc]["ncell"])
                d.update(pooled_r=pr(real, pred), within_protein_r=w, between_protein_r=b, pooled_r_no_twin=pr(real[nt], pred[nt]))
            rec.append(d); per_run.append(d)
        rec = pd.DataFrame(rec)
        row = dict(split=S, scenario=name, source_model=src, target_cells=tc, n_test_proteins=npr, n_cells=TGT[tc]["ncell"], n_pairs=len(real),
                   n_test_with_identical_trainval_truth_row=int(twin.sum()), recipe_n_seeds=int(rec["pooled_r"].notna().sum()),
                   recipe_pooled_r=rec["pooled_r_metrics"].mean(), recipe_pooled_r_sd=rec["pooled_r_metrics"].std(),
                   recipe_within_protein_r=rec["within_protein_r"].mean(), recipe_between_protein_r=rec["between_protein_r"].mean(),
                   recipe_pooled_r_no_twin=rec["pooled_r_no_twin"].mean())
        R0 = real.reshape(npr, -1); row["oracle_protein_mean_pooled_r"] = pr(real, np.repeat(R0.mean(1), R0.shape[1]))  # label-using diagnostic only
        nt = ~np.repeat(twin, TGT[tc]["ncell"])
        for k in TNAMES:
            x = TGT[tc]["T"][k][test_idx].ravel(); row[f"rna_pooled_r__{k}"] = pr(real, x)
            row[f"rna_within_protein_r__{k}"], row[f"rna_between_protein_r__{k}"] = within(real, x, npr)
            row[f"rna_pooled_r_no_twin__{k}"] = pr(real[nt], x[nt])
        pk = {k: row[f"rna_pooled_r__{k}"] for k in TNAMES}; wk = {k: row[f"rna_within_protein_r__{k}"] for k in TNAMES if not k.startswith("pseudobulk")}
        row["best_rna_pooled_transform"] = max(pk, key=pk.get); row["best_rna_pooled_r"] = pk[row["best_rna_pooled_transform"]]
        row["best_rna_within_transform"] = max(wk, key=wk.get); row["best_rna_within_protein_r"] = wk[row["best_rna_within_transform"]]
        rows.append(row); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if "__" not in k}, flush=True)

pd.DataFrame(per_run).to_csv(OUT / "rna_baseline_recipe_per_run.csv", index=False)
D = pd.DataFrame(rows); D.to_csv(OUT / "rna_baseline_summary.csv", index=False)

ov = []
for scen in [s[0] for s in SCEN] + ["all_4_scenarios_mean"]:
    G = D[D.scenario == scen] if scen != "all_4_scenarios_mean" else D.groupby("split").mean(numeric_only=True).reset_index()
    comps = [("pooled", "recipe_pooled_r", "best_rna_pooled_r", "best transform per split")] + \
            [("pooled", "recipe_pooled_r", f"rna_pooled_r__{k}", k) for k in TNAMES] + \
            [("within_protein", "recipe_within_protein_r", "best_rna_within_protein_r", "best transform per split")] + \
            [("within_protein", "recipe_within_protein_r", f"rna_within_protein_r__{k}", k) for k in TNAMES if not k.startswith("pseudobulk")] + \
            [("pooled_no_twin", "recipe_pooled_r_no_twin", f"rna_pooled_r_no_twin__{k}", k) for k in TNAMES]
    for metric, a, b, lab in comps:
        x, y = G[a].to_numpy(), G[b].to_numpy(); dd = x - y
        p = wilcoxon(x, y).pvalue if np.any(dd != 0) else np.nan
        ov.append(dict(scenario=scen, metric=metric, rna_comparator=lab, n_splits=len(G), recipe_mean=x.mean(), rna_mean=y.mean(),
                       mean_diff=dd.mean(), n_splits_recipe_gt_rna=int((dd > 0).sum()), wilcoxon_p_two_sided=p))
OV = pd.DataFrame(ov); OV.to_csv(OUT / "rna_baseline_overall.csv", index=False)
pd.set_option("display.width", 250)
print(OV.round(4).to_string(index=False))
print(D.groupby("scenario")[["oracle_protein_mean_pooled_r", "recipe_between_protein_r", "n_test_with_identical_trainval_truth_row", "n_test_proteins"]].mean().round(3).to_string())
