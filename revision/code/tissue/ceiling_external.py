"""7 Dec (user: why are the abundance r < 0.6 -- is the proteome bad?). Ceilings for the per-state abundance r of the external validations,
on exactly the evaluation genes (test genes with truth in every state):
  rep      : truth replicate vs the other replicate(s) of the same state (proteome reproducibility)
  label    : the training label proteome itself (pooled; for test genes never shown to the model) vs the per-state truth
             = what a perfect pooled-abundance predictor would score
  other    : an independent proteome of the same tissue vs the truth (brain: P42 brain PXD025201; isolated vs cultured cells)
  input    : the single-cell translatome / its pseudobulk (raw) vs truth, and the bulk Ribo-seq of the same tissue vs truth (if available)
Reads the run directories (genes.csv, raw inputs) and the same truth tables as the *_eval.py scripts.
Usage: ceiling_external.py  (writes results/external_ceiling/ceiling.csv)"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr
R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"; SB = R / "revision/server_b"; OUT = SB / "results/external_ceiling"
OUT.mkdir(parents=True, exist_ok=True); rows = []
def r_(a, b):
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float)); ok = a.notna() & b.notna() & np.isfinite(a) & np.isfinite(b)
    return (float(pearsonr(a[ok], b[ok])[0]), int(ok.sum())) if ok.sum() > 10 else (np.nan, int(ok.sum()))
def add(ds, state, what, a, b):
    r, n = r_(a, b); rows.append({"dataset": ds, "state": state, "comparison": what, "r": round(r, 3), "n": n})

# ---------------- brain (Sharma 2015) ----------------
D = SB / "results/tissue_ribomap/s0_p42brain"; G = pd.read_csv(D / "genes.csv")
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
sym2tx = {}
for s_, t_ in zip(bm[bm.tx.isin(set(G.transcript_id))].symbol, bm[bm.tx.isin(set(G.transcript_id))].tx): sym2tx.setdefault(s_, t_)
ref = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); ref["tx"] = ref.transcript_id.str.split(".").str[0]
prot2tx = dict(zip(ref.protein_id_x.str.split(".").str[0], ref.tx)); up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot
pg = pd.read_csv(TV / "sharma2015/singleshot/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+") & (pg.get("Only identified by site") != "+")]
def pg_tx(row):
    for a in str(row["Majority protein IDs"]).split(";"):
        p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return sym2tx.get(str(row["Gene names"]).split(";")[0])
pg["tx"] = pg.apply(pg_tx, axis=1); pg = pg.dropna(subset=["tx"]).drop_duplicates("tx").set_index("tx")
ISO = {"Astrocyte": "Brain Astrocytes", "Microglia": "Brain Microglia", "Neuron": "Brain Neurons", "Oligodendrocyte": "Brain Oligodendrocytes"}
CUL = {"Astrocyte": "Astrocytes", "Microglia": "adult Microglia", "Neuron": "Neurons div15", "Oligodendrocyte": "Oligodendrocytes div04"}
lg = lambda c: np.log2(pg[c].replace(0, np.nan))  # noqa: E731
def tmean(nm):
    L = pg[[f"LFQ intensity {nm} {i}" for i in (1, 2, 3)]].replace(0, np.nan); return np.log2(L.mean(1).where(L.notna().sum(1) >= 2))
T = pd.DataFrame({t: tmean(nm) for t, nm in ISO.items()}).reindex(G.transcript_id)
m = G.split.eq("test").to_numpy() & T.notna().all(1).to_numpy(); tx = G.transcript_id[m].to_numpy()
p42 = pd.read_csv(R / "external/tissue_GSE94982/proteomics/PXD025201_intensity_by_ENSMUSP.csv"); p42["pid"] = p42.protein_id.str.split(".").str[0]
p42["tx"] = p42.pid.map(prot2tx); p42v = np.log2(p42.dropna(subset=["tx"]).groupby("tx")[["P42_Brain_rep1", "P42_Brain_rep2"]].max().replace(0, np.nan).mean(1))
raw = np.load(D / "raw_counts.npy"); C = pd.read_csv(D / "cells.csv")
pb = pd.Series(np.log2(raw.sum(1) / raw.sum() * 1e6 + 1), index=G.transcript_id)
bulk = np.load(SB / "results/tissue_ribomap/phase0_p42brain/ribo_p42_brain.npy"); bulk = pd.Series(np.log2(bulk / bulk.sum() * 1e6 + 1), index=ref.tx)
for t, nm in ISO.items():
    Tt = T.loc[tx, t]
    reps = [lg(f"LFQ intensity {nm} {i}").reindex(tx) for i in (1, 2, 3)]
    add("brain", t, "rep: replicate 1 vs mean(2,3)", reps[0], np.log2((np.exp2(reps[1]) + np.exp2(reps[2])) / 2))
    add("brain", t, "label: whole-brain LFQ (training label proteome)", G.set_index("transcript_id").label.reindex(tx), Tt)
    add("brain", t, "other: P42 brain proteome (PXD025201)", p42v.reindex(tx), Tt)
    add("brain", t, "other: cultured cells of the same type (Sharma)", tmean(CUL[t]).reindex(tx), Tt)
    add("brain", t, "input: RIBOmap pseudobulk (all cells)", pb.reindex(tx), Tt)
    add("brain", t, "input: P42 brain bulk Ribo-seq", bulk.reindex(tx), Tt)
print("brain eval genes", int(m.sum()), flush=True)

# ---------------- HeLa (Herr 2020) ----------------
D = SB / "results/tissue_ribomap_hela/cv5_gencode"; G = pd.read_csv(D / "fold0/genes.csv"); genes = G.transcript_id.to_numpy()
tf = np.full(len(G), -1)
for k in range(5):
    g = pd.read_csv(D / f"fold{k}/genes.csv"); tf[g.split.eq("test").to_numpy()] = k
hb = pd.read_csv(TV / "orthologs/human_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); hb.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
href = pd.read_csv(R / "RECIPE/data/bulk/human_reference.csv"); href["tx"] = href.transcript_id.str.split(".").str[0]
gc = pd.read_csv(R / "public/reference/human_gencode38/gencode38_cds.csv", usecols=["transcript_id", "gene_name"]); gc["tx"] = gc.transcript_id.str.split(".").str[0]
gc = gc.drop_duplicates("tx").set_index("tx").gene_name.reindex(href.tx).dropna(); hs2tx = {}
for s_, t_ in zip(gc.to_numpy(), gc.index): hs2tx.setdefault(s_, t_)
hp2tx = dict(zip(href.protein_x.str.split(".").str[0], href.tx)); hup = hb.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot
pg = pd.read_csv(TV / "herr2020_hela_cc/txt/proteinGroups.txt", sep="\t", low_memory=False); pg = pg[(pg.Reverse != "+") & (pg["Potential contaminant"] != "+")]
def hpg_tx(row):
    for a in str(row["Majority protein IDs"]).split(";"):
        p = hup.get(a.split("-")[0])
        if p in hp2tx: return hp2tx[p]
    return hs2tx.get(str(row["Gene names"]).split(";")[0])
pg["tx"] = pg.apply(hpg_tx, axis=1); pg = pg.dropna(subset=["tx"])
Rp = pg[[f"Reporter intensity corrected {i} E1" for i in range(9)]].replace(0, np.nan); ok = Rp.notna().all(1); L = np.log2(Rp[ok]); L = L - L.median(); L.index = pg.tx[ok]
L = L[~L.index.duplicated()]
T = pd.DataFrame({"G1": L.iloc[:, 0:3].mean(1), "S": L.iloc[:, 3:6].mean(1), "G2M": L.iloc[:, 6:9].mean(1)}).reindex(genes)
m = G.split.ne("unlabelled").to_numpy() & T.notna().all(1).to_numpy() & (tf >= 0); tx = genes[m]
raw = np.load(D / "raw_counts.npy"); pb = pd.Series(np.log2(raw.sum(1) / raw.sum() * 1e6 + 1), index=genes)
for i, (p, cols) in enumerate({"G1": [0, 1, 2], "S": [3, 4, 5], "G2M": [6, 7, 8]}.items()):
    Tt = T.loc[tx, p]
    add("hela", p, "rep: TMT channel 1 vs mean of other 2", L.iloc[:, cols[0]].reindex(tx), L.iloc[:, cols[1:]].mean(1).reindex(tx))
    add("hela", p, "label: Intensity E1 (training label proteome)", G.set_index("transcript_id").label.reindex(tx), Tt)
    add("hela", p, "input: RIBOmap pseudobulk (all cells)", pb.reindex(tx), Tt)
print("hela eval genes", int(m.sum()), flush=True)

# ---------------- embryo (Kakihara 2025) ----------------
D = SB / "results/tissue_riboitp_embryo/cv5"; G = pd.read_csv(D / "fold0/genes.csv"); genes = G.transcript_id.to_numpy()
tf = np.full(len(G), -1)
for k in range(5):
    g = pd.read_csv(D / f"fold{k}/genes.csv"); tf[g.split.eq("test").to_numpy()] = k
ST = ["GV", "MII", "1cell", "2cell", "4cell", "8cell"]  # truth parsing = embryo_riboitp_eval.py
pgE = pd.read_csv(TV / "kakihara2025_embryo/proteinGroups_Wholeembryo_2021_03ver.txt", sep="\t", low_memory=False)
pgE = pgE[(pgE.Reverse != "+") & (pgE["Potential contaminant"] != "+") & (pgE["Only identified by site"] != "+")]
def e_tx(ids):
    for a in str(ids).split(";"):
        if a.startswith("CON__") or a.startswith("REV__"): continue
        a = a.split("|")[1] if "|" in a else a; p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return None
pgE["tx"] = pgE["Majority protein IDs"].map(e_tx); pgE = pgE.dropna(subset=["tx"])
T = pd.DataFrame({s: np.log2(pgE[[f"LFQ intensity {s}_1", f"LFQ intensity {s}_2"]].replace(0, np.nan)).mean(1).to_numpy() for s in ST}, index=pgE.tx.to_numpy())
T = T[~T.index.duplicated()].reindex(genes)
m = G.split.ne("unlabelled").to_numpy() & T.notna().all(1).to_numpy() & (tf >= 0); tx = genes[m]
raw = np.load(D / "raw_counts.npy"); rna = np.load(D / "rna_counts.npy")
for s in ST:
    Tt = T.loc[tx, s]; P = pgE.drop_duplicates("tx").set_index("tx")
    add("embryo", s, "rep: replicate 1 vs replicate 2", np.log2(P[f"LFQ intensity {s}_1"].replace(0, np.nan)).reindex(tx), np.log2(P[f"LFQ intensity {s}_2"].replace(0, np.nan)).reindex(tx))
    add("embryo", s, "label: stage-pooled LFQ (training label proteome)", G.set_index("transcript_id").label.reindex(tx), Tt)
    pb = pd.Series(np.log2(raw.sum(1) / raw.sum() * 1e6 + 1), index=genes); add("embryo", s, "input: Ribo-ITP pseudobulk (all samples)", pb.reindex(tx), Tt)
    pr = pd.Series(np.log2(rna.sum(1) / rna.sum() * 1e6 + 1), index=genes); add("embryo", s, "input: RNA-seq pseudobulk", pr.reindex(tx), Tt)
print("embryo eval genes", int(m.sum()), flush=True)

df = pd.DataFrame(rows); df.to_csv(OUT / "ceiling.csv", index=False)
print(df.pivot_table(index=["dataset", "comparison"], columns="state", values="r").round(3).to_string())
