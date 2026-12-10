"""10 Dec 2026 (user: bulk proteomes compatible with mouse-tissue scRibo-seq; start with the epidermis).
Input: in vivo epidermis scRibo-seq (Sendoel lab, GSE280255; 12 plates, gene x cell counts) and the matched young-epidermis scRNA-seq
(GSE280330, BD Rhapsody long format). Pseudo-bulk = sum of counts over cells of a plate group, log2 CPM + 1.
Proteomes: PXD012220 (epidermal splits, MaxQuant LFQ; P0 and P47, 3 replicates; mean of log2 with >= 2 valid) and PXD047296 (ten-organ
aging atlas, whole skin, DIA-NN pg_matrix; mean of log2 over all samples with >= 50% valid). Genes matched by symbol (first gene name).
Pearson r over genes with protein value and >= MINC counts in the pseudo-bulk; also on the gene set common to every input / proteome.
Usage: epidermis_compat.py OUT_DIR"""
import glob, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr

TV = Path("/lustre10/scratch/luyingsu/recipe/public/tissue_validation"); OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
# ---- inputs
plates = {}
for f in sorted(glob.glob(str(TV / "dure_gse280255/counts/GSM*_counts.csv.gz"))):
    nm = re.sub(r"^GSM\d+_|_counts\.csv\.gz$", "", Path(f).name); plates[nm] = pd.read_csv(f, index_col=0).sum(1)
P = pd.DataFrame(plates).fillna(0); print("scRibo plates (total counts):", P.sum().astype(int).to_dict(), flush=True)
grp = {"scRibo young (5 plates)": [c for c in P if c.startswith("young")], "scRibo old (5 plates)": [c for c in P if c.startswith("old")],
       "scRibo all 12 plates": list(P.columns)}
INP = {k: P[v].sum(1) for k, v in grp.items()}
rna = None
for ch in pd.read_csv(TV / "gse280330_skin_scrna/GSM8594704_scrna_young_counts.csv.gz", chunksize=5_000_000):
    s = ch.groupby("Bioproduct").RSEC_Adjusted_Molecules.sum(); rna = s if rna is None else rna.add(s, fill_value=0)
INP["scRNA young (GSE280330)"] = rna
# ---- proteomes
def first_gene(s): return str(s).split(";")[0]
pg = pd.read_csv(TV / "pxd012220_epidermis/proteinGroups.txt", sep="\t", low_memory=False)
for c in ("Reverse", "Potential contaminant", "Only identified by site"):
    if c in pg: pg = pg[pg[c] != "+"]
pg = pg[pg["Gene names"].notna()]; pg["g"] = pg["Gene names"].map(first_gene)
def mq_mean(cols):
    L = np.log2(pg[cols].replace(0, np.nan)); return pd.Series(L.mean(1).where(L.notna().sum(1) >= 2).to_numpy(), index=pg.g)
PR = {"PXD012220 epidermis P47 (LFQ)": mq_mean([f"LFQ intensity P47_{i}" for i in (1, 2, 3)]),
      "PXD012220 epidermis P0 (LFQ)": mq_mean([f"LFQ intensity P0_{i}" for i in (1, 2, 3)])}
sk = pd.read_csv(TV / "pxd047296_skin/SkinStep3_report.pg_matrix.tsv", sep="\t", low_memory=False); sc = sk.columns[5:]
L = np.log2(sk[sc].apply(pd.to_numeric, errors="coerce").replace(0, np.nan))
PR["PXD047296 whole skin (DIA, all samples)"] = pd.Series(L.mean(1).where(L.notna().mean(1) >= 0.5).to_numpy(), index=sk.Genes.map(first_gene))
PR = {k: v.dropna().groupby(level=0).max() for k, v in PR.items()}
rows = []
for MINC in (1, 10):
    for inn, c in INP.items():
        x = np.log2(c / c.sum() * 1e6 + 1)[c >= MINC]
        for pn, y in PR.items():
            g = x.index.intersection(y.index); rows.append({"min_counts": MINC, "input": inn, "proteome": pn, "gene_set": "all available", "n_genes": len(g),
                                                             "pearson_r": pearsonr(x[g], y[g])[0], "spearman_rho": spearmanr(x[g], y[g])[0]})
    common = set.intersection(*[set(c[c >= MINC].index) for c in INP.values()], *[set(y.index) for y in PR.values()]); common = sorted(common)
    for inn, c in INP.items():
        x = np.log2(c / c.sum() * 1e6 + 1)
        for pn, y in PR.items():
            rows.append({"min_counts": MINC, "input": inn, "proteome": pn, "gene_set": "common", "n_genes": len(common),
                         "pearson_r": pearsonr(x[common], y[common])[0], "spearman_rho": spearmanr(x[common], y[common])[0]})
names = list(PR)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        g = PR[names[i]].index.intersection(PR[names[j]].index)
        rows.append({"min_counts": np.nan, "input": "proteome vs proteome", "proteome": f"{names[i]} vs {names[j]}", "gene_set": "all available",
                     "n_genes": len(g), "pearson_r": pearsonr(PR[names[i]][g], PR[names[j]][g])[0], "spearman_rho": spearmanr(PR[names[i]][g], PR[names[j]][g])[0]})
g = INP["scRibo young (5 plates)"]; h = INP["scRNA young (GSE280330)"]; c = g.index.intersection(h.index); c = c[(g[c] >= 10) & (h[c] >= 10)]
rows.append({"min_counts": 10, "input": "scRibo young vs scRNA young", "proteome": "-", "gene_set": "both >= 10", "n_genes": len(c),
             "pearson_r": pearsonr(np.log2(g[c] / g.sum() * 1e6 + 1), np.log2(h[c] / h.sum() * 1e6 + 1))[0], "spearman_rho": np.nan})
D = pd.DataFrame(rows); D.to_csv(OUT / "epidermis_compat.csv", index=False); pd.set_option("display.width", 250); print(D.round(3).to_string(index=False))
