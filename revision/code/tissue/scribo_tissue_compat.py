"""10 Dec 2026 (user: same-tissue, preferably deep, proteomes for the mouse-tissue scRibo-seq datasets). Pseudo-bulk (sum over cells,
log2 CPM + 1; genes >= 10 counts) of the epidermis scRibo-seq (GSE280255 young + old plates) and the enteroendocrine scRibo-seq (GSE162060)
vs every candidate proteome (log2 abundance; gene symbol of the first protein), Pearson r; plus proteome depth (genes quantified).
  epidermis: PXD012220 epidermal splits P47 / P0 (LFQ); PXD078928 cultured keratinocytes, mCherry controls (FragPipe MaxLFQ, Astral);
             PXD018352 back skin (TMT, total 'Intensity' over all channels); PXD047296 whole skin (DIA)
  ee       : PXD055546 sorted EPCAM+ small-intestinal epithelial cells (LFQ U1-U3, fractionated); PXD047296 whole intestine (DIA precursors)
Usage: scribo_tissue_compat.py OUT_CSV"""
import glob, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
TV = Path("/lustre10/scratch/luyingsu/recipe/public/tissue_validation")
fg = lambda s: str(s).split(";")[0]  # noqa: E731


def mean_log(df, cols, minfrac=0.5):
    L = np.log2(df[cols].apply(pd.to_numeric, errors="coerce").replace(0, np.nan)); return L.mean(1).where(L.notna().mean(1) >= minfrac)


def mq(path, cols, gcol="Gene names"):
    pg = pd.read_csv(path, sep="\t", low_memory=False)
    for c in ("Reverse", "Potential contaminant", "Only identified by site"):
        if c in pg: pg = pg[pg[c] != "+"]
    pg = pg[pg[gcol].notna()]; return pd.Series(mean_log(pg, cols).to_numpy(), index=pg[gcol].map(fg).to_numpy())


ep = []
for f in sorted(glob.glob(str(TV / "dure_gse280255/counts/GSM*_counts.csv.gz"))):
    if re.sub(r"^GSM\d+_", "", Path(f).name).startswith(("young", "old")): ep.append(pd.read_csv(f, index_col=0).sum(1))
ee = pd.read_csv(TV / "gse162060_ee_scribo/GSE162060_EE_RPFcounts.csv.gz", index_col=0).sum(1); ee.index = ee.index.str.split("-", n=1).str[1]
INP = {"epidermis": pd.concat(ep, axis=1).fillna(0).sum(1), "ee": ee.groupby(level=0).sum()}
fp = pd.read_csv(TV / "pxd078928_epidermis_astral/combined_protein.tsv", sep="\t")
sk = pd.read_csv(TV / "pxd047296_skin/SkinStep3_report.pg_matrix.tsv", sep="\t", low_memory=False)
pr = pd.read_csv(TV / "pxd047296_intestine/IntestineDIANNreport.pr_matrix.tsv", sep="\t", low_memory=False)
pr = pr[(pr.Proteotypic == 1) & pr.Genes.notna() & ~pr.Genes.astype(str).str.contains(";")]; gq = pr.groupby("Genes")[[c for c in pr.columns if c.endswith(".mzML")]].sum(min_count=1)
PR = {"epidermis": {"PXD012220 epidermal splits P47 (LFQ; current label)": mq(TV / "pxd012220_epidermis/proteinGroups.txt", [f"LFQ intensity P47_{i}" for i in (1, 2, 3)]),
                    "PXD012220 epidermal splits P0 (LFQ)": mq(TV / "pxd012220_epidermis/proteinGroups.txt", [f"LFQ intensity P0_{i}" for i in (1, 2, 3)]),
                    "PXD078928 cultured keratinocytes (Astral, MaxLFQ)": pd.Series(mean_log(fp, ["mCherry_1 MaxLFQ Intensity", "mCherry_2 MaxLFQ Intensity"]).to_numpy(), index=fp.Gene.map(fg).to_numpy()),
                    "PXD018352 back skin (TMT total intensity)": mq(TV / "pxd018352_backskin_aging/proteinGroups.txt", ["Intensity"]),
                    "PXD047296 whole skin (DIA)": pd.Series(mean_log(sk, list(sk.columns[5:])).to_numpy(), index=sk.Genes.map(fg).to_numpy())},
      "ee": {"PXD055546 sorted small-intestinal epithelium (LFQ)": mq(TV / "pxd055546_si_epithelium/proteinGroups.txt", [f"LFQ intensity U{i}" for i in (1, 2, 3)]),
             "PXD047296 whole intestine (DIA; current label)": pd.Series(mean_log(gq, list(gq.columns)).to_numpy(), index=gq.index)}}
rows = []
for ds, c in INP.items():
    x = np.log2(c / c.sum() * 1e6 + 1)[c >= 10]
    for pn, y in PR[ds].items():
        y = y.dropna().groupby(level=0).max(); g = x.index.intersection(y.index)
        rows.append({"dataset": ds, "proteome": pn, "proteome_genes": len(y), "n_genes_matched": len(g), "pearson_r": pearsonr(x[g], y[g])[0], "spearman_rho": spearmanr(x[g], y[g])[0]})
D = pd.DataFrame(rows); D.to_csv(sys.argv[1], index=False); pd.set_option("display.width", 250); print(D.round(3).to_string(index=False))
