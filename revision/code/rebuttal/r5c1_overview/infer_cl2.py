"""R5C1 (user 7 Nov, "纳入其他的细胞系"): 13 more human cell lines (public/cl2_<line>, control / untreated Ribo-seq, user pipeline no dedup)
by direct (zero-shot) inference, exactly as the 24-line panel (external/celllines_ribo_20261102/code/infer_celllines.py: B-4 pausefix
HEK293T ensemble via recipe_infer_common.run_recipe; gene level = mean over isoform nodes; line = mean over runs), evaluated against
CCLE summed S/N (log2) and ProCan (log2 intensity) of the same line. Also: the extra proteomes of infer_extra_cells.py (deep E-PROT-19 for
A549 / HCT116 / HeLa / MCF7 / SH-SY5Y) are bootstrapped here, so that every human cell-line entry has the same per-unit statistics.
Per line x proteome: Pearson r of RECIPE and Ribo-seq, paired protein-level bootstrap of the difference (B = 2,000; capture_run.py format).
Usage: infer_cl2.py OUT_DIR EXTRA_DIR (OUT_DIR must not exist)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/luyingsu/recipe/external"); sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_hook  # noqa: E402,F401  (single seed if R5C1_SEED is set)
from recipe_infer_common import ROOT, load_ref, run_recipe, gene_level  # noqa: E402

OUT, EXTRA = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=False)
LINES = {"THP-1": ("cl2_thp1", "THP1_HAEMATOPOIETIC_AND_LYMPHOID_TISSUE_TenPx24", "THP-1"), "SUP-T1": ("cl2_supt1", None, "SUP-T1"),
         "HL-60": ("cl2_hl60", None, "HL-60"), "RKO": ("cl2_rko", "RKO_LARGE_INTESTINE_TenPx04", "RKO"), "CAL-51": ("cl2_cal51", "CAL51_BREAST_TenPx01", "CAL-51"),
         "CAMA-1": ("cl2_cama1", "CAMA1_BREAST_TenPx04", "CAMA-1"), "CCRF-CEM": ("cl2_ccrfcem", None, "CCRF-CEM"), "U-251": ("cl2_u251", None, "U251"),
         "NCCIT": ("cl2_nccit", None, "NCCIT"), "22Rv1": ("cl2_22rv1", "22RV1_PROSTATE_TenPx24", "22RV1"), "PaTu-8902": ("cl2_patu8902", None, "PA-TU-8902"),
         "HEL": ("cl2_hel", "HEL_HAEMATOPOIETIC_AND_LYMPHOID_TISSUE_TenPx23", "HEL"), "NCI-H929": ("cl2_ncih929", "NCIH929_HAEMATOPOIETIC_AND_LYMPHOID_TISSUE_TenPx42", "NCI-H929")}
cc = [v[1] for v in LINES.values() if v[1]]
d = pd.read_csv(ROOT / "public/ccle/summed_sn_non_normalized_v1.1.csv.gz", usecols=["Gene.Symbol", *cc]).dropna(subset=["Gene.Symbol"])
d = d.assign(_m=d[cc].mean(1)).sort_values("_m", ascending=False).drop_duplicates("Gene.Symbol").set_index("Gene.Symbol")[cc]  # as infer_celllines.ccle
sn = np.log2(d.where(d > 0)).rename(columns={v[1]: k for k, v in LINES.items() if v[1]})
m = pd.read_csv(ROOT / "public/procan/Protein_matrix_averaged_20221214.tsv", sep="\t", header=None, low_memory=False)
sym = m.iloc[1, 2:].to_numpy(); rows = m[m[0].isin([v[2] for v in LINES.values()])]
pc = pd.DataFrame(rows.iloc[:, 2:].apply(pd.to_numeric, errors="coerce").to_numpy().T, columns=rows[0].to_numpy()); pc["sym"] = sym
pc = pc[pc.sym.notna() & pc.drop(columns="sym").notna().any(axis=1)]
pc = pc.loc[pc.drop(columns="sym").mean(1).groupby(pc.sym).idxmax()].set_index("sym").rename(columns={v[2]: k for k, v in LINES.items()})

ref = load_ref(); P, R, qcs = {}, {}, []
for line, (ds, _, _) in LINES.items():
    pred, ribo, qc = run_recipe(ROOT / "public" / ds, ref)
    if not pred:
        print("NO DATA", line, flush=True); continue
    P[line] = gene_level(pred, ref.symbol.values).mean(1); R[line] = gene_level(ribo, ref.symbol.values).mean(1)
    qcs.append(qc.assign(line=line, ds=ds, n_runs=len(pred)))
P, R = pd.DataFrame(P), pd.DataFrame(R); P.to_csv(OUT / "recipe_predictions_line_gene.csv"); R.to_csv(OUT / "riboseq_log2median_line_gene.csv")
pd.concat(qcs).to_csv(OUT / "sample_qc.csv", index=False)

# extra proteomes from infer_extra_cells.py (deep E-PROT-19), on the saved panel / SH-SY5Y predictions
CL = ROOT / "external/celllines_ribo_20261102/results"
P0 = pd.read_csv(CL / "recipe_predictions_line_gene.csv", index_col=0).join(pd.read_csv(EXTRA / "shsy5y_recipe_gene.csv", index_col=0), how="outer")
R0 = pd.read_csv(CL / "riboseq_log2median_line_gene.csv", index_col=0).join(pd.read_csv(EXTRA / "shsy5y_riboseq_gene.csv", index_col=0), how="outer")
dp = pd.read_csv(ROOT / "public/hct116/proteome/E-PROT-19_expression_atlas.tsv", sep="\t", comment="#").drop(columns="Gene ID").groupby("Gene Name").max()
dp = np.log2(dp.where(dp > 0)).rename(columns={"MCF-7": "MCF7"})

rng = np.random.default_rng(0); B = 2000; units, boots, genes = [], [], []
jobs = [(l, "CCLE_summedSN", sn, P, R) for l in P.columns if l in sn.columns] + [(l, "ProCan", pc, P, R) for l in P.columns if l in pc.columns] \
     + [(l, "Deep_EPROT19", dp, P0, R0) for l in dp.columns if l in P0.columns]
for i, (line, prot, mat, PP, RR) in enumerate(jobs):
    y = mat[line].dropna(); g = y.index.intersection(PP[line].dropna().index).intersection(RR[line].dropna().index)
    yy, aa, bb = y[g].to_numpy(float), PP.loc[g, line].to_numpy(float), RR.loc[g, line].to_numpy(float); n = len(g)
    ra, rb = np.corrcoef(aa, yy)[0, 1], np.corrcoef(bb, yy)[0, 1]; dd = np.empty(B)
    for t in range(B):
        j = rng.integers(0, n, n); dd[t] = np.corrcoef(aa[j], yy[j])[0, 1] - np.corrcoef(bb[j], yy[j])[0, 1]
    p = min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))
    units.append({"cap_id": i, "line": line, "proteome": prot, "new_line": prot != "Deep_EPROT19", "n_genes": n, "RECIPE_r": ra, "RiboSeq_r": rb,
                  "delta": ra - rb, "P_boot": p})
    boots.append(dd); genes.append(pd.DataFrame({"cap_id": i, "gene": np.asarray(g), "y": yy, "RECIPE": aa, "RiboSeq": bb}))
U = pd.DataFrame(units); U.to_csv(OUT / "capture_cl2_units.csv", index=False); np.save(OUT / "capture_cl2_boot.npy", np.array(boots))
pd.concat(genes).to_csv(OUT / "capture_cl2_genes.csv.gz", index=False)
pd.set_option("display.width", 200); print(U.round(3).to_string())
