"""24-cell-line panel: direct (zero-shot) RECIPE inference, B-4 pausefix (recipe_infer_common.py), on public control / untreated
Ribo-seq of each line, evaluated against the cell-line proteome atlases (other labs, same cell line):
  CCLE  (Nusinow et al. 2020, TMT10): summed S/N (abundance across proteins) and protein_quant_current_normalized (relative, across lines)
  ProCan-DepMapSanger (Goncalves et al. 2022, DIA): Protein_matrix_averaged (log2 intensity)
Ribo-seq: user pipeline, no dedup; public/<ds>/processed_userpipe. 9 lines from the 31 Oct set (public/<line>), 15 from
external/celllines_ribo_20261102 (public/cl_<line>; K562 and HCT116 re-processed there with the fixed trimming).
Line-level prediction / Ribo-seq = mean over that line's runs (gene level, mean over isoform nodes; gene symbols).
  1. across proteins, per line: CCLE summed S/N (log2) and ProCan log2 intensity
  2. across lines, per gene: Pearson over the panel lines (CCLE normalized; ProCan log2 intensity), genes measured in >= 12 lines
  3. per line, across genes: line deviation from the panel mean (protein vs RECIPE / Ribo-seq), i.e. line-specific changes
Ribo-seq libraries come from ~20 labs / protocols, so cross-line Ribo-seq differences include lab and protocol effects.
Outputs: external/celllines_ribo_20261102/results/
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import pearsonr
sys.path.insert(0, "/scratch/luyingsu/recipe/external")
from recipe_infer_common import ROOT, load_ref, run_recipe, gene_level, corr  # noqa: E402

E = ROOT / "external/celllines_ribo_20261102"; OUT = E / "results"; OUT.mkdir(exist_ok=True)
# line: (public ds dir, CCLE column or None, ProCan model_name or None)
PANEL = {
    "A375": ("a375", "A375_SKIN_TenPx03", "A375"), "A549": ("a549", "A549_LUNG_TenPx12", "A549"),
    "Jurkat": ("jurkat", "JURKAT_HAEMATOPOIETIC_AND_LYMPHOID_TISSUE_TenPx39", "Jurkat"), "MCF7": ("mcf7", "MCF7_BREAST_TenPx08", "MCF7"),
    "T47D": ("t47d", "T47D_BREAST_TenPx09", "T47D"), "MDA-MB-231": ("mdamb231", "MDAMB231_BREAST_TenPx27", "MDA-MB-231"),
    "Hs578T": ("hs578t", None, "Hs-578-T"), "HeLa": ("hela", None, "HeLa"), "HepG2": ("hepg2", "HEPG2_LIVER_TenPx02", None),
    "K562": ("cl_k562", "K562_HAEMATOPOIETIC_AND_LYMPHOID_TISSUE_TenPx25", "K-562"), "HCT116": ("cl_hct116", "HCT116_LARGE_INTESTINE_TenPx04", "HCT-116"),
    "U2OS": ("cl_u2os", "U2OS_BONE_TenPx34", "U-2-OS"), "HuH-7": ("cl_huh7", "HUH7_LIVER_TenPx06", "HuH-7"),
    "SW480": ("cl_sw480", "SW480_LARGE_INTESTINE_TenPx10", None), "PANC-1": ("cl_panc1", "PANC1_PANCREAS_TenPx37", None),
    "BT-20": ("cl_bt20", "BT20_BREAST_TenPx24", "BT-20"), "Calu-6": ("cl_calu6", "CALU6_LUNG_TenPx24", "Calu-6"),
    "HCT-15": ("cl_hct15", "HCT15_LARGE_INTESTINE_TenPx18", "HCT-15"), "SW620": ("cl_sw620", "SW620_LARGE_INTESTINE_TenPx03", "SW620"),
    "MOLM-13": ("cl_molm13", "MOLM13_HAEMATOPOIETIC_AND_LYMPHOID_TISSUE_TenPx27", "MOLM-13"), "PC-3": ("cl_pc3", "PC3_PROSTATE_TenPx09", "PC-3"),
    "Calu-3": ("cl_calu3", None, "Calu-3"), "MM1S": ("cl_mm1s", None, "MM1S"), "MV4-11": ("cl_mv411", None, "MV-4-11"),
}
MIN_LINES = 12

# ---------- proteomes (gene symbols) ----------
def ccle(fn, cols, idcol, symcol):
    d = pd.read_csv(ROOT / f"public/ccle/{fn}", usecols=[idcol, symcol] + cols)
    d = d[d[symcol].notna()]
    return d.assign(_m=d[cols].mean(1)).sort_values("_m", ascending=False).drop_duplicates(symcol).set_index(symcol)[cols]

cc_cols = [v[1] for v in PANEL.values() if v[1]]
sn = ccle("summed_sn_non_normalized_v1.1.csv.gz", cc_cols, "Protein.Id", "Gene.Symbol")
sn = np.log2(sn.where(sn > 0)).rename(columns={v[1]: k for k, v in PANEL.items() if v[1]})
rel = ccle("protein_quant_current_normalized.csv.gz", cc_cols, "Protein_Id", "Gene_Symbol").rename(columns={v[1]: k for k, v in PANEL.items() if v[1]})
m = pd.read_csv(ROOT / "public/procan/Protein_matrix_averaged_20221214.tsv", sep="\t", header=None, low_memory=False)
sym = m.iloc[1, 2:].to_numpy(); rows = m[m[0].isin([v[2] for v in PANEL.values() if v[2]])]
pc = pd.DataFrame(rows.iloc[:, 2:].apply(pd.to_numeric, errors="coerce").to_numpy().T, columns=rows[0].to_numpy())
pc["sym"] = sym; pc = pc[pc.sym.notna() & pc.drop(columns="sym").notna().any(axis=1)]
pc = pc.loc[pc.drop(columns="sym").mean(1).groupby(pc.sym).idxmax()].set_index("sym")  # one protein per symbol (highest mean)
pc = pc.rename(columns={v[2]: k for k, v in PANEL.items() if v[2]})
print("CCLE lines", sn.shape, "ProCan lines", pc.shape, flush=True)

# ---------- RECIPE per line ----------
ref = load_ref()
Pl, Rl, qcs, runs_per_line = {}, {}, [], {}
for line, (ds, _, _) in PANEL.items():
    pred, ribo, qc = run_recipe(ROOT / "public" / ds, ref)
    if not pred:
        print("NO DATA", line, flush=True); continue
    Pg, Rg = gene_level(pred, ref.symbol.values), gene_level(ribo, ref.symbol.values)
    Pl[line], Rl[line] = Pg.mean(1), Rg.mean(1); runs_per_line[line] = len(pred)
    qcs.append(qc.assign(line=line, ds=ds))
qc = pd.concat(qcs); qc.to_csv(OUT / "sample_qc.csv", index=False)
P, R = pd.DataFrame(Pl), pd.DataFrame(Rl)
P.to_csv(OUT / "recipe_predictions_line_gene.csv"); R.to_csv(OUT / "riboseq_log2median_line_gene.csv")
lines = list(P.columns)

# ---------- 1. across proteins, per line ----------
rows = []
for line in lines:
    for name, mat in (("CCLE_summedSN", sn), ("ProCan", pc)):
        if line in mat.columns:
            rows.append({"line": line, "proteome": name, "n_runs": runs_per_line[line], **corr(mat[line], P[line], R[line])})
ac = pd.DataFrame(rows); ac.to_csv(OUT / "across_protein_per_line.csv", index=False)
acs = ac.groupby("proteome").agg(n_lines=("line", "size"), RECIPE_rho=("RECIPE_rho", "mean"), RiboSeq_rho=("RiboSeq_rho", "mean"),
                                 RECIPE_r=("RECIPE_r", "mean"), RiboSeq_r=("RiboSeq_r", "mean"),
                                 RECIPE_better_rho=("RECIPE_rho", lambda s: int((s.values > ac.loc[s.index, "RiboSeq_rho"].values).sum())))
acs.to_csv(OUT / "across_protein_summary.csv")

# ---------- 2. across lines, per gene ----------
def across_lines(prot, name):
    L = [l for l in lines if l in prot.columns]
    g = prot.index.intersection(P.index)
    rows = []
    for gene in g:
        y = prot.loc[gene, L]; k = y.notna()
        if k.sum() < MIN_LINES or y[k].std() == 0:
            continue
        a, b = P.loc[gene, L][k], R.loc[gene, L][k]
        rows.append({"gene": gene, "n_lines": int(k.sum()), "protein_sd": y[k].std(),
                     "RECIPE_r": pearsonr(y[k], a)[0] if a.std() > 0 else np.nan, "RiboSeq_r": pearsonr(y[k], b)[0] if b.std() > 0 else np.nan})
    d = pd.DataFrame(rows).dropna(); d.to_csv(OUT / f"across_lines_per_gene_{name}.csv", index=False)
    q = d.protein_sd.quantile(0.75)
    return [{"proteome": name, "gene_set": gs, "n_lines": len(L), "n_genes": len(s), "RECIPE_median_r": s.RECIPE_r.median(),
             "RiboSeq_median_r": s.RiboSeq_r.median(), "RECIPE_better_frac": float((s.RECIPE_r > s.RiboSeq_r).mean())}
            for gs, s in (("all", d), ("top25%_protein_sd", d[d.protein_sd >= q]))]
xl = pd.DataFrame(across_lines(rel, "CCLE_normalized") + across_lines(pc, "ProCan")); xl.to_csv(OUT / "across_lines_summary.csv", index=False)

# ---------- 3. per line deviation from the panel mean ----------
rows = []
for name, prot in (("CCLE_normalized", rel), ("ProCan", pc)):
    L = [l for l in lines if l in prot.columns]
    g = prot.index.intersection(P.index); g = g[prot.loc[g, L].notna().sum(1) >= MIN_LINES]
    dp = prot.loc[g, L].sub(prot.loc[g, L].mean(1), axis=0)
    da, db = P.loc[g, L].sub(P.loc[g, L].mean(1), axis=0), R.loc[g, L].sub(R.loc[g, L].mean(1), axis=0)
    for l in L:
        c = corr(dp[l], da[l], db[l])
        rows.append({"proteome": name, "line": l, **c})
dev = pd.DataFrame(rows); dev.to_csv(OUT / "line_deviation_per_line.csv", index=False)
devs = dev.groupby("proteome")[["n_genes", "RECIPE_rho", "RiboSeq_rho", "RECIPE_r", "RiboSeq_r"]].mean()
devs["RECIPE_better_rho"] = dev.groupby("proteome").apply(lambda d: f"{(d.RECIPE_rho > d.RiboSeq_rho).sum()}/{len(d)}")
devs.to_csv(OUT / "line_deviation_summary.csv")

pd.set_option("display.width", 250)
print(qc[["line", "run", "sample", "unique_NH1", "mapped_26_34nt_frac", "nodes_with_counts", "mean_pause"]].round(3).to_string(index=False))
print(ac.round(3).to_string(index=False)); print(acs.round(3).to_string()); print(xl.round(3).to_string(index=False))
print(dev.round(3).to_string(index=False)); print(devs.round(3).to_string())
