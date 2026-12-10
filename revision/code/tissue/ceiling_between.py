"""7 Dec: replicate ceiling for the BETWEEN-STATE metric (pooled Pearson r of state-centred log2 values) of every external truth.
Split-half: replicates of each state are split into two halves (A = first half, B = second half; for 2 replicates rep1 vs rep2),
each half averaged in log2, centred across states per gene, pooled Pearson r between A and B on the evaluation genes (labelled genes of the
run with truth in every state). This is how well the proteome agrees with ITSELF on between-state differences, i.e. an upper bound
for any predictor. Also reported: the same for the run's raw input (split of libraries / cells into halves) where available.
Writes results/external_ceiling/ceiling_between.csv"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr
R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"; SB = R / "revision/server_b"; OUT = SB / "results/external_ceiling"
bmM = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bmM.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
bmH = pd.read_csv(TV / "orthologs/human_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bmH.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
refM = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); refH = pd.read_csv(R / "RECIPE/data/bulk/human_reference.csv")
for r_, p_ in ((refM, "protein_id_x"), (refH, "protein_x")):
    r_["tx"] = r_.transcript_id.str.split(".").str[0]; r_["prot"] = r_[p_].str.split(".").str[0]
gc = pd.read_csv(R / "public/reference/human_gencode38/gencode38_cds.csv", usecols=["transcript_id", "gene_name"]); gc["tx"] = gc.transcript_id.str.split(".").str[0]
def mapper(sp):
    bm, ref = (bmM, refM) if sp == "mouse" else (bmH, refH)
    up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot; prot2tx = dict(zip(ref.prot, ref.tx)); s2t = {}
    if sp == "mouse":
        for s_, t_ in zip(bm[bm.tx.isin(set(ref.tx))].symbol, bm[bm.tx.isin(set(ref.tx))].tx): s2t.setdefault(s_, t_)
    else:
        g = gc.drop_duplicates("tx").set_index("tx").gene_name.reindex(ref.tx).dropna()
        for s_, t_ in zip(g.to_numpy(), g.index): s2t.setdefault(s_, t_)
    def f(ids, gn=""):
        for a in str(ids).split(";"):
            if a.startswith(("CON__", "REV__")): continue
            a = a.split("|")[1] if "|" in a else a; p = up2prot.get(a.split("-")[0])
            if p in prot2tx: return prot2tx[p]
        return s2t.get(str(gn).split(";")[0])
    return f, s2t
def eval_genes(run, fold_dir=True):
    G = pd.read_csv(SB / "results" / run / ("fold0/genes.csv" if fold_dir else "genes.csv"))
    return G.transcript_id[G.split.ne("unlabelled") if fold_dir else G.split.eq("test")].to_numpy()
rows = []
def split_half(name, reps, genes):
    """reps: {state: DataFrame (index tx, columns replicates, log2 values)}"""
    A, B = {}, {}
    for s, L in reps.items():
        L = L[~L.index.duplicated()].reindex(genes); h = max(1, L.shape[1] // 2)
        A[s] = L.iloc[:, :h].mean(1); B[s] = L.iloc[:, h:].mean(1)
    A, B = pd.DataFrame(A), pd.DataFrame(B); ok = A.notna().all(1) & B.notna().all(1)
    Ac, Bc = A[ok].sub(A[ok].mean(1), axis=0), B[ok].sub(B[ok].mean(1), axis=0)
    r = pearsonr(Ac.values.ravel(), Bc.values.ravel())[0]; rows.append({"truth": name, "n_genes": int(ok.sum()), "split_half_between_state_r": round(float(r), 3),
                                                                        "reps_per_state": {s: L.shape[1] for s, L in reps.items()}}); print(rows[-1], flush=True)
lg = lambda df: np.log2(df.apply(pd.to_numeric, errors="coerce").replace(0, np.nan))  # noqa: E731

# brain Sharma isolated (3 reps)
f, _ = mapper("mouse"); pg = pd.read_csv(TV / "sharma2015/singleshot/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+")]; pg.index = [f(a, g) for a, g in zip(pg["Majority protein IDs"], pg["Gene names"])]
ISO = {"Astrocyte": "Brain Astrocytes", "Microglia": "Brain Microglia", "Neuron": "Brain Neurons", "Oligodendrocyte": "Brain Oligodendrocytes"}
split_half("brain / Sharma 2015 isolated", {s: lg(pg[[f"LFQ intensity {n} {i}" for i in (1, 2, 3)]]) for s, n in ISO.items()}, eval_genes("tissue_ribomap/s0_p42brain", False))
# HeLa Herr TMT (3 channels per phase), Aviner LFQ (3)
f, _ = mapper("human"); pg = pd.read_csv(TV / "herr2020_hela_cc/txt/proteinGroups.txt", sep="\t", low_memory=False); pg = pg[(pg.Reverse != "+") & (pg["Potential contaminant"] != "+")]
pg.index = [f(a, g) for a, g in zip(pg["Majority protein IDs"], pg["Gene names"])]; Rp = lg(pg[[f"Reporter intensity corrected {i} E1" for i in range(9)]]); Rp = Rp - Rp.median()
hg = eval_genes("tissue_ribomap_hela/cv5_gencode")
split_half("HeLa / Herr 2020 TMT", {"G1": Rp.iloc[:, 0:3], "S": Rp.iloc[:, 3:6], "G2M": Rp.iloc[:, 6:9]}, hg)
pa = pd.read_csv(TV / "aviner2015_hela_pxd002802/proteinGroups_proteome.txt", sep="\t", low_memory=False); pa = pa[(pa.Reverse != "+") & (pa["Potential contaminant"] != "+")]
pa.index = [f(a, g) for a, g in zip(pa["Majority protein IDs"], pa["Gene names"])]
split_half("HeLa / Aviner 2015 LFQ", {p: lg(pa[[f"LFQ intensity {c}_{i}" for i in (1, 2, 3)]]) for p, c in {"G1": "G1", "S": "S", "G2M": "G2/M"}.items()}, hg)
# embryo Kakihara (2), Zhu (3)
f, _ = mapper("mouse"); eg = eval_genes("tissue_riboitp_embryo/cv5")
pk = pd.read_csv(TV / "kakihara2025_embryo/proteinGroups_Wholeembryo_2021_03ver.txt", sep="\t", low_memory=False)
pk = pk[(pk.Reverse != "+") & (pk["Potential contaminant"] != "+")]; pk.index = [f(a) for a in pk["Majority protein IDs"]]
split_half("embryo / Kakihara 2025 LFQ", {s: lg(pk[[f"LFQ intensity {s}_{i}" for i in (1, 2)]]) for s in ["GV", "MII", "1cell", "2cell", "4cell", "8cell"]}, eg)
z = pd.read_excel(TV / "zhu2025_embryo_pxd043363/20220917_mice_21sample_timePoint_PGsReport.xlsx", sheet_name="data"); z.index = [f(a) for a in z["UniProt"]]
split_half("embryo / Zhu 2025 DIA", {s: lg(z[[f"mice_{c}_{i}" for i in (1, 2, 3)]]) for s, c in {"MII": "MII", "1cell": "L1C", "2cell": "L2C", "4cell": "4C", "8cell": "8C"}.items()}, eg)
# sperm Li 2022 TMT (2 groups x 2 channels; halves = TMT group 1 vs group 2)
pg = pd.read_csv(TV / "sperm_li2022_pxd020874/proteinGroups.txt", sep="\t", low_memory=False); pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+")]
pg.index = [f(a, g) for a, g in zip(pg["Majority protein IDs"], pg["Gene names"])]
CH = {"Spermatocyte": (2, 6), "Round": (3, 7), "Elongated": (4, 8)}; L = lg(pg[[c for c in pg.columns if c.startswith("Reporter intensity corrected ") and "Goup" in c]]); L = L - L.median()
sg = eval_genes("sperm_wang2020/cv5") if (SB / "results/sperm_wang2020/cv5/fold0/genes.csv").exists() else L.index.dropna().unique()
split_half("sperm / Li 2022 TMT (group 1 vs 2)", {s: pd.concat([L[[f"Reporter intensity corrected {c} Goup{g}" for c in chs]].mean(1) for g in (1, 2)], axis=1) for s, chs in CH.items()}, sg)
# HSPC Zaro 2020 (6 runs per state; MPP = MPPa+b+c)
_, s2t = mapper("mouse"); Z = pd.read_excel(TV / "zaro2020_hspc_elife/elife-62210-supp1-v1.xlsx", sheet_name="Table 1 Individual Runs")
Z = Z[Z.iloc[:, 0].map(lambda v: isinstance(v, str))].set_index(Z.columns[0]); Z = Z[[c for c in Z.columns if not str(c).startswith("Old")]]
Z = Z[Z.index.isin(s2t.keys())]; Z.index = [s2t[x] for x in Z.index]; Z = lg(Z)
PFX = {"LT.HSC": ("HSC ",), "MPP": ("MPPa ", "MPPb ", "MPPc "), "CLP": ("CLP ",), "CMP": ("CMP ",), "GMP": ("GMP ",), "MEP": ("MEP ",)}
split_half("HSPC / Zaro 2020", {s: Z[[c for c in Z.columns if str(c).startswith(p)]] for s, p in PFX.items()}, eval_genes("hspc_wang2025/cv5"))
# HSPC input (authors' counts): libraries split into halves (reps 1-2 vs 3-4)
D = SB / "results/hspc_wang2025/cv5"; C = pd.read_csv(D / "cells.csv"); X = np.load(D / "raw_counts.npy").astype(float); genes = pd.read_csv(D / "fold0/genes.csv").transcript_id
Xn = X / X.sum(0) * 1e6; rep = C.cell.str.rsplit("_", n=1).str[1].astype(int)
split_half("HSPC / Wang 2025 Ribo-seq input (reps 1-2 vs 3-4)", {s: pd.DataFrame(np.log2(Xn[:, (C.stage == s).to_numpy()][:, np.argsort(rep[C.stage == s].to_numpy())] + 1), index=genes) for s in PFX}, eval_genes("hspc_wang2025/cv5"))
pd.DataFrame(rows).to_csv(OUT / "ceiling_between.csv", index=False); print(pd.DataFrame(rows).to_string(index=False))
