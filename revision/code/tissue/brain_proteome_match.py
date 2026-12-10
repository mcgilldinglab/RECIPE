"""8 Dec (user: which proteomes correlate best with our mouse brain Ribo-seq?). Gene-level Pearson / Spearman r (log2) between two Ribo-seq
inputs and every mouse brain proteome on disk:
  inputs: RIBOmap pseudo-bulk (8,000 cells of the brain run, sum of counts, log2 CPM) and P42 brain bulk Ribo-seq (GSE94982, 2 runs summed,
          log2 CPM of the CDS counts of the userpipe re-processing; per gene the transcript with the most reads).
  proteomes: PXD025201 (Wang 2021; P42 / E15.5 brain, MaxQuant Intensity, mean of 2 reps) and every LFQ group of Sharma 2015 (PXD001250
          singleshot search: whole brain, 10 regions, cerebellum P05/P14/P24, acutely isolated and cultured cell types), mean of >= 2 valid reps.
Genes = Ensembl genes; r on the genes quantified in both (n reported), and on the RIBOmap gene panel for both inputs.
Usage: brain_proteome_match.py OUT_CSV"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"; D = R / "revision/server_b/results/tissue_ribomap/s0_p42brain_r4"
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
tx2g = bm.drop_duplicates("tx").set_index("tx").gene; up2g = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").gene
sym2g = bm.dropna(subset=["symbol"]).drop_duplicates("symbol").set_index("symbol").gene
def cpm(s): return np.log2(s / s.sum() * 1e6 + 1)
# inputs
G = pd.read_csv(D / "genes.csv"); raw = np.load(D / "raw_counts.npy")
rib = pd.Series(raw.sum(1), index=G.transcript_id.map(tx2g)).groupby(level=0).max(); rib = cpm(rib[rib > 0])
fcs = []
for srr in ("SRR5262884", "SRR5262885"):
    fc = pd.read_csv(R / f"public/gse94982_brain/processed_userpipe/{srr}/nodedup/fc_s1.txt", sep="\t", comment="#"); fcs.append(fc.set_index("Geneid").iloc[:, -1])
fc = sum(fcs); fc.index = fc.index.str.split(".").str[0]; bulk = pd.Series(fc.to_numpy(), index=fc.index.map(tx2g)).dropna().groupby(level=0).max(); bulk = cpm(bulk[bulk > 0])
INP = {"RIBOmap pseudo-bulk": rib, "P42 bulk Ribo-seq": bulk}
# proteomes
PROT = {}
pr = pd.read_csv(R / "external/tissue_GSE94982/proteomics/PXD025201_intensity_by_ENSMUSP.csv")
for nm in ("P42_Brain", "E15.5_Brain"):
    v = pr[[f"{nm}_rep1", f"{nm}_rep2"]].replace(0, np.nan).mean(1); PROT[f"Wang 2021 (PXD025201) {nm.replace('_', ' ')}"] = np.log2(pd.Series(v.to_numpy(), index=pr.ensmusg).dropna().groupby(level=0).max())
pg = pd.read_csv(TV / "sharma2015/singleshot/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+") & (pg.get("Only identified by site") != "+")]
def pg_g(row):
    for a in str(row["Majority protein IDs"]).split(";"):
        g = up2g.get(a.split("-")[0])
        if isinstance(g, str): return g
    return sym2g.get(str(row["Gene names"]).split(";")[0])
pg["g"] = pg.apply(pg_g, axis=1); pg = pg.dropna(subset=["g"])
groups = sorted({c[len("LFQ intensity "):].rsplit(" ", 1)[0] for c in pg.columns if c.startswith("LFQ intensity ") and c.rsplit(" ", 1)[-1].isdigit()})
for gname in groups:
    cols = [c for c in pg.columns if c.startswith(f"LFQ intensity {gname} ") and c.rsplit(" ", 1)[-1].isdigit()]
    L = pg[cols].replace(0, np.nan); v = L.mean(1).where(L.notna().sum(1) >= 2)
    PROT[f"Sharma 2015 {gname}"] = np.log2(pd.Series(v.to_numpy(), index=pg.g).dropna().groupby(level=0).max())
panel = set(rib.index); rows = []
for pn, p in PROT.items():
    row = {"proteome": pn, "n_proteins": int(p.notna().sum())}
    for iname, x in INP.items():
        for tag, keep in (("all", None), ("panel", panel)):
            idx = x.index.intersection(p.index); idx = idx if keep is None else idx.intersection(pd.Index(sorted(keep)))
            if len(idx) < 50: continue
            row[f"{iname} r ({tag})"] = pearsonr(x[idx], p[idx])[0]; row[f"{iname} rho ({tag})"] = spearmanr(x[idx], p[idx])[0]; row[f"{iname} n ({tag})"] = len(idx)
    rows.append(row)
out = pd.DataFrame(rows).sort_values("P42 bulk Ribo-seq r (all)", ascending=False); out.to_csv(sys.argv[1], index=False)
pd.set_option("display.width", 250)
print(out[["proteome", "n_proteins", "P42 bulk Ribo-seq r (all)", "P42 bulk Ribo-seq n (all)", "P42 bulk Ribo-seq r (panel)", "RIBOmap pseudo-bulk r (all)", "RIBOmap pseudo-bulk n (all)"]].round(3).to_string(index=False))
