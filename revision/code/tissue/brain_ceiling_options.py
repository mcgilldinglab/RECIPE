"""8 Dec (user: the whole-brain-proteome ceiling 0.60-0.78 is too low; is there a proteome with a higher ceiling?). On the genes of the
RIBOmap brain run (s0_p42brain_r4; train / test genes with isolated-cell truth in all 4 types), Pearson r between each candidate
reference proteome (used as a perfect predictor) and the acutely isolated cell-type proteome (truth of Fig. 6b/c), per cell type.
All from the same MaxQuant search of Sharma et al. 2015 (PXD001250 singleshot proteinGroups.txt); log2 mean LFQ, >= 2 valid replicates.
Also: truth replicate reliability (rep 1 vs mean of reps 2-3) and the cultured cell types as an alternative truth.
Usage: brain_ceiling_options.py OUT_CSV"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr
R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"; D = R / "revision/server_b/results/tissue_ribomap/s0_p42brain_r4"
G = pd.read_csv(D / "genes.csv")
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
sym2tx = {}
for s_, t_ in zip(bm[bm.tx.isin(set(G.transcript_id))].symbol, bm[bm.tx.isin(set(G.transcript_id))].tx): sym2tx.setdefault(s_, t_)
pg = pd.read_csv(TV / "sharma2015/singleshot/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+") & (pg.get("Only identified by site") != "+")]
ref = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); prot2tx = dict(zip(ref.protein_id_x.str.split(".").str[0], ref.transcript_id.str.split(".").str[0]))
up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot
def pg_tx(row):
    for a in str(row["Majority protein IDs"]).split(";"):
        p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return sym2tx.get(str(row["Gene names"]).split(";")[0])
pg["tx"] = pg.apply(pg_tx, axis=1); pg = pg.dropna(subset=["tx"])
def grp(name, reps=None):
    cols = [c for c in pg.columns if c.startswith(f"LFQ intensity {name} ") and c[len(f"LFQ intensity {name} "):].isdigit()]
    L = pg[cols].replace(0, np.nan); v = L.mean(1).where(L.notna().sum(1) >= 2)
    return np.log2(pd.Series(v.to_numpy(), index=pg.tx).groupby(level=0).max().reindex(G.transcript_id)), L
TYPES = {"Astrocyte": "Brain Astrocytes", "Microglia": "Brain Microglia", "Neuron": "Brain Neurons", "Oligodendrocyte": "Brain Oligodendrocytes"}
CULT = {"Astrocyte": "Astrocytes", "Microglia": "adult Microglia", "Neuron": "Neurons div15", "Oligodendrocyte": "Oligodendrocytes div04"}
truth = pd.DataFrame({t: grp(n)[0] for t, n in TYPES.items()})
REGIONS = ["Brainstem", "Cerebellum P24 Singleshot D20", "Corpus Callosum", "MotorCortex", "Olfactory Bulb", "Optic Nerve", "Prefrontal Cortex", "Striatum", "Thalamus", "Ventral Hippocampus"]
refs = {"whole brain SingleShot Q (current training label)": grp("Brain SingleShot Q")[0], "whole brain SingleShot D20": grp("Brain SingleShot D20")[0],
        "whole brain fractionated D20 (deep)": grp("Brain fractionated D20")[0],
        "mean of 10 brain regions": pd.DataFrame({r: grp(r)[0] for r in REGIONS}).mean(1, skipna=True),
        "mean of 4 cultured cell types": pd.DataFrame({t: grp(n)[0] for t, n in CULT.items()}).mean(1)}
lab = pd.Series(G.label.to_numpy(), index=G.transcript_id)
full = truth.notna().all(1).to_numpy(); rows = []
for gs in ("train", "test"):
    m = full & G.split.eq(gs).to_numpy()
    for t in TYPES:
        y = truth[t][m]
        def rr(x):
            ok = x.notna() & y.notna(); return pearsonr(x[ok], y[ok])[0], int(ok.sum())
        R_ = {k: rr(v[m]) for k, v in refs.items()}
        R_["mean of the other 3 isolated cell types"] = rr(truth[[u for u in TYPES if u != t]][m].mean(1))
        R_["training label log2(LFQ/median+1) (current ceiling)"] = rr(lab[m])
        L = grp(TYPES[t])[1]; L.index = pg.tx; L = np.log2(L.groupby(level=0).max().reindex(G.transcript_id))[m]
        R_["truth replicate reliability (rep1 vs reps 2-3)"] = rr(L.iloc[:, 0]) if False else (lambda a, b: (pearsonr(a[(a.notna() & b.notna())], b[(a.notna() & b.notna())])[0], int((a.notna() & b.notna()).sum())))(L.iloc[:, 0], L.iloc[:, 1:].mean(1))
        R_["cultured type as truth vs whole brain Q"] = (lambda c: (pearsonr(refs["whole brain SingleShot Q (current training label)"][m][c.notna() & refs["whole brain SingleShot Q (current training label)"][m].notna()], c[c.notna() & refs["whole brain SingleShot Q (current training label)"][m].notna()])[0], int((c.notna() & refs["whole brain SingleShot Q (current training label)"][m].notna()).sum())))(grp(CULT[t])[0][m])
        for k, (r, n) in R_.items(): rows.append({"genes": gs, "cell_type": t, "reference": k, "r": r, "n": n})
out = pd.DataFrame(rows); out.to_csv(sys.argv[1], index=False)
print(out.pivot_table(index="reference", columns=["genes", "cell_type"], values="r").round(2).to_string())
print(out.groupby("reference").n.agg(["min", "max"]).to_string())
