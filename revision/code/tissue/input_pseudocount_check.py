"""9 Dec (user: keep only results where RECIPE beats the translatome input). Fairness check of the ABUNDANCE comparisons: the RIBOmap input
summarised per group as log2(mean normalised count + c x median), c in {0.001, 0.01, 0.1, 1}, and log2(mean + 1); best input vs RECIPE
(log2(mean predicted protein + 1)). Groups: cell types (own-type runs r5_own_<T>, cells of the type) and cell types in the leave-one-out
runs (r5_loo_<T>), TEST genes with truth (Sharma 2015 isolated cells). Usage: input_pseudocount_check.py OUT_CSV"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr
R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"; RT = R / "revision/server_b/results/tissue_ribomap"
TYPES = ["Astrocyte", "Microglia", "Neuron", "Oligodendrocyte"]
ISO = {"Astrocyte": "Brain Astrocytes", "Microglia": "Brain Microglia", "Neuron": "Brain Neurons", "Oligodendrocyte": "Brain Oligodendrocytes"}
NEUR = {"Telencephalon projecting neurons", "Telencephalon interneurons", "Di/Mesencephalon neurons"}
typ = lambda l2: l2 if l2 in ("Astrocyte", "Microglia", "Oligodendrocyte") else ("Neuron" if (l2 in NEUR or str(l2).startswith("Cholinergic")) else None)  # noqa: E731
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
ref = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); prot2tx = dict(zip(ref.protein_id_x.str.split(".").str[0], ref.transcript_id.str.split(".").str[0]))
up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot
sym2tx = {}
for s_, t_ in zip(bm.symbol, bm.tx): sym2tx.setdefault(s_, t_)
pg = pd.read_csv(TV / "sharma2015/singleshot/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+") & (pg.get("Only identified by site") != "+")]
def pg_tx(row):
    for a in str(row["Majority protein IDs"]).split(";"):
        p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return sym2tx.get(str(row["Gene names"]).split(";")[0])
pg["tx"] = pg.apply(pg_tx, axis=1); pg = pg.dropna(subset=["tx"])
TR = {}
for t, nm in ISO.items():
    L = pg[[f"LFQ intensity {nm} {i}" for i in (1, 2, 3)]].replace(0, np.nan); v = L.mean(1).where(L.notna().sum(1) >= 2)
    TR[t] = np.log2(pd.Series(v.to_numpy(), index=pg.tx).groupby(level=0).max())
rows = []
for design in ("own", "loo"):
    for t in TYPES:
        D = RT / f"r5_{design}_{t}"; G = pd.read_csv(D / "genes.csv"); C = pd.read_csv(D / "cells.csv"); ct = (C.level_2.map(typ) == t).to_numpy()
        P = sum(np.load(f, mmap_mode="r").astype(np.float32) for f in sorted(glob.glob(str(D / "prediction_seed*.npy")))) / 3
        pred = np.log2(np.maximum(np.exp2(P[ct]) - 1, 0).mean(0) + 1)
        raw = np.load(D / "raw_counts.npy"); tot = raw.sum(0); Xn = raw / np.where(tot > 0, tot, 1) * np.median(tot[tot > 0]); mu = Xn[:, ct].mean(1)
        y = TR[t].reindex(G.transcript_id).to_numpy(); m = G.split.eq("test").to_numpy() & np.isfinite(y); med = float(np.median(mu[mu > 0]))
        row = {"design": design, "cell_type": t, "n_test_genes": int(m.sum()), "RECIPE": pearsonr(pred[m], y[m])[0]}
        for c in (0.001, 0.01, 0.1, 1.0): row[f"input c={c}xmedian"] = pearsonr(np.log2(mu[m] + c * med), y[m])[0]
        row["input log2(mean+1)"] = pearsonr(np.log2(mu[m] + 1), y[m])[0]
        ins = [v for k, v in row.items() if k.startswith("input")]; row["best input"] = max(ins); row["RECIPE - best input"] = row["RECIPE"] - max(ins)
        rows.append(row)
S = pd.DataFrame(rows); S.to_csv(sys.argv[1], index=False); pd.set_option("display.width", 250); print(S.round(3).to_string(index=False))
