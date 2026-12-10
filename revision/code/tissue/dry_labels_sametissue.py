"""7 Dec: dry run of the label / node-mapping section of train_sametissue_phase0_cv.py (no Ribo, no training), to check the code on the
new proteomes before the GPU chain runs. Ribo counts stubbed with zeros (only affects which node represents a gene).
Usage: dry_labels_sametissue.py hela|embryo"""
import sys
import numpy as np
SRC = "/lustre10/scratch/luyingsu/recipe/revision/server_b/code/tissue/train_sametissue_phase0_cv.py"
src = open(SRC).read()
head = src[:src.index("# ---------- Ribo-seq input")].replace("OUT.mkdir(parents=True, exist_ok=True); ", "")
lab = src[src.index("# ---------- labels"):src.index("pd.DataFrame({\"node\"")]
g = {}; sys.argv = ["x", sys.argv[1], "/nonexistent"]; exec(head, g)
ref, N = g["ref"], g["N"]
print(g["DS"], "| nodes", N, "| nodes with gene", int(ref.gene.notna().sum()), "| unique genes", ref.gene.nunique(), flush=True)
g["x"] = np.zeros(N); exec(lab, g)
y, ln, v = g["y"], g["lab_nodes"], g["v"]
print(f"labelled genes {len(ln)} ({len(ln) / ref.gene.nunique():.0%} of universe genes); label log2(x/med+1): median {np.median(y[ln]):.3f} "
      f"min {y[ln].min():.2f} max {y[ln].max():.2f}; raw value range {v.min():.3g}-{v.max():.3g}", flush=True)
import pandas as pd
cv = g["CFG"]["cv"]; R = g["R"]; tx2gene = ref.drop_duplicates("tx").set_index("tx").gene
for k in range(5):
    gg = pd.read_csv(R / f"revision/server_b/results/{cv}/fold{k}/genes.csv")
    tg = set(gg[gg.split == "test"].transcript_id.str.split(".").str[0].map(tx2gene).dropna())
    print(f"fold {k}: single-cell test genes {len(tg)}, of which labelled here (excluded from phase 0) {int(np.isin(ref.gene.to_numpy()[ln], list(tg)).sum())}")
# top proteins sanity check
sym = g["bm"].dropna(subset=["symbol"]).drop_duplicates("gene").set_index("gene").symbol
print("top 10 labelled:", ", ".join(sym.reindex(v.sort_values(ascending=False).index[:10]).fillna("?")))
# label vs CDS length (293T NC3: rho 0.095 human, 0.103 mouse; iBAQ-like values are length-normalised, raw intensities are not)
from scipy.stats import spearmanr
pf = "human_gencode38/gencode38" if g["CFG"]["sp"] == "human" else "mouse_gencodeM28/gencodeM28"
c = pd.read_csv(R / f"public/reference/{pf}_cds.csv", usecols=["transcript_id", "Length"]); c["tx"] = c.transcript_id.str.split(".").str[0]
L = ref.tx.map(c.drop_duplicates("tx").set_index("tx").Length).to_numpy(float)
print(f"label vs CDS length Spearman rho {spearmanr(y[ln], L[ln], nan_policy='omit')[0]:.3f}")
if g["DS"] == "embryo":
    for q in ("Intensity", "LFQ intensity"):
        vv = []
        for f in ("MS200353_proteinGroups.txt", "MS201158_proteinGroups.txt"):
            pg = pd.read_csv(g["TV"] / f"zhang2023_embryo_pxd035696/{f}", sep="\t", low_memory=False)
            pg = pg[(pg["Reverse"] != "+") & (pg["Potential contaminant"] != "+") & (pg["Only identified by site"] != "+")]
            pg["gene"] = pg.apply(g["g_of"], axis=1)
            cols = [f"{q} {s}" for s in ("GV", "MII", "PN5", "L2C", "4C", "8C") if f"{q} {s}" in pg]
            vv.append(pg.dropna(subset=["gene"]).set_index("gene")[cols].replace(0, np.nan).groupby(level=0).max())
        w = pd.concat(vv, axis=1).mean(1); w = w[w.index.isin(g["rep_node"].index) & (w > 0)]
        nodes = g["rep_node"][w.index].to_numpy()
        print(f"  alt label {q}: n {len(w)}, rho vs length {spearmanr(w.to_numpy(), L[nodes], nan_policy='omit')[0]:.3f}, "
              f"r(log) with iBAQ label {np.corrcoef(np.log2(w.reindex(v.index).dropna()), np.log2(v.reindex(w.index).dropna().reindex(w.reindex(v.index).dropna().index)))[0,1]:.3f}")
