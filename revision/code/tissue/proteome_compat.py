"""9 Dec 2026 (user: find bulk proteomes more compatible with our other mouse single-cell / low-input Ribo-seq datasets).
For sperm (Wang 2020 Ribo-seq), HSPC (Wang 2025 160-cell Ribo-seq) and oocyte/embryo (Ribo-ITP) runs: stage-matched Pearson r between the
Ribo-seq pseudo-bulk of a stage (sum of counts, log2 CPM + 1) and each candidate proteome of the same stage (log2 intensity, mean of
replicates with >= 2 valid), over all genes of the run universe with both values and >= 1 count; plus RNA-seq pseudo-bulk (if present)
and proteome-vs-proteome agreement. Candidates:
  sperm : Li 2022 PXD020874 (TMT, current label/truth), Fang 2021 PXD017284 (LFQ, 9 sub-stages; spermatocyte = Z/eP/mP/lP/eD/lD mean, round = RS)
  HSPC  : Zaro 2020 (eLife supp 1, current), Cabezas-Wallscheid 2014 PXD000572 (SILAC; iBAQ L and H channels, HSC / MPP1; pooled only)
  embryo: Kakihara 2025 (LFQ, current), Zhang 2023 PXD035696 (LFQ, 2 runs), Zhu 2025 PXD043363 (DIA)
Usage: proteome_compat.py OUT_DIR"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr

R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"; RS = R / "revision/server_b/results"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
ref = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); prot2tx = dict(zip(ref.protein_id_x.str.split(".").str[0], ref.transcript_id.str.split(".").str[0]))
utx = set(ref.transcript_id.str.split(".").str[0])
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot
sym2tx = {}
for s_, t_ in zip(bm[bm.tx.isin(utx)].symbol, bm[bm.tx.isin(utx)].tx): sym2tx.setdefault(s_, t_)


def ids_tx(ids, gname=None):
    for a in str(ids).split(";"):
        if a.startswith(("CON__", "REV__")): continue
        a = a.split("|")[1] if "|" in a else a; p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return sym2tx.get(str(gname).split(";")[0]) if gname is not None else None


def mq(path):
    pg = pd.read_csv(path, sep="\t", low_memory=False)
    for c in ("Reverse", "Potential contaminant", "Only identified by site"):
        if c in pg: pg = pg[pg[c] != "+"]
    pg = pg.copy(); pg["tx"] = [ids_tx(i, g) for i, g in zip(pg["Majority protein IDs"], pg.get("Gene names", pd.Series([None] * len(pg), index=pg.index)))]
    return pg.dropna(subset=["tx"])


def stage_mean(df, cols, minv=2):
    L = np.log2(df[cols].apply(pd.to_numeric, errors="coerce").replace(0, np.nan)); return L.mean(1).where(L.notna().sum(1) >= min(minv, len(cols)))


def frame(index, d):
    T = pd.DataFrame({k: np.asarray(v) for k, v in d.items()}, index=index); return T[~T.index.duplicated()]


P = {}  # dataset -> {proteome name: DataFrame tx x stage}
# ---- sperm
li = mq(TV / "sperm_li2022_pxd020874/proteinGroups.txt"); d = {}
for s, chs in {"Spermatocyte": (2, 6), "Round": (3, 7), "Elongated": (4, 8)}.items():
    cols = [f"Reporter intensity corrected {c} Goup{g}" for g in (1, 2) for c in chs]; L = np.log2(li[cols].replace(0, np.nan)); d[s] = L.mean(1).where(L.notna().all(1))
fa = mq(TV / "fang2021_sperm_pxd017284/proteinGroups.txt")
mei = [f"LFQ intensity {s}_{i}" for s in ("Z", "eP", "mP", "lP", "eD", "lD") for i in (1, 2, 3)]
P["sperm"] = {"Li 2022 PXD020874 (TMT; current)": frame(li.tx, d),
              "Fang 2021 PXD017284 (LFQ)": frame(fa.tx, {"Spermatocyte": stage_mean(fa, mei, 9), "Round": stage_mean(fa, [f"LFQ intensity RS_{i}" for i in (1, 2, 3)])})}
# ---- HSPC
Z = pd.read_excel(TV / "zaro2020_hspc_elife/elife-62210-supp1-v1.xlsx", sheet_name="Table 1 Individual Runs")
Z = Z[Z.iloc[:, 0].map(lambda v: isinstance(v, str))].set_index(Z.columns[0]); Z = Z[[c for c in Z.columns if not str(c).startswith("Old")]].apply(pd.to_numeric, errors="coerce")
Z = Z[Z.index.isin(sym2tx.keys())]; Z.index = [sym2tx[x] for x in Z.index]; Z = Z[~Z.index.duplicated()].replace(0, np.nan)
PFX = {"LT.HSC": ("HSC ",), "MPP": ("MPPa ", "MPPb ", "MPPc "), "CLP": ("CLP ",), "CMP": ("CMP ",), "GMP": ("GMP ",), "MEP": ("MEP ",)}
zd = {}
for s_, pf in PFX.items():
    L = Z[[c for c in Z.columns if str(c).startswith(pf)]]; zd[s_] = np.log2(L.mean(1)).where(L.notna().sum(1) >= 2)
cw = mq(TV / "cabezas2014_hsc_pxd000572/proteinGroups.txt")
P["hspc"] = {"Zaro 2020 (eLife; current)": pd.DataFrame(zd),
             "Cabezas-Wallscheid 2014 PXD000572 iBAQ L": frame(cw.tx, {"pooled": stage_mean(cw, [f"iBAQ L Rep{i}" for i in (1, 2, 3)])}),
             "Cabezas-Wallscheid 2014 PXD000572 iBAQ H": frame(cw.tx, {"pooled": stage_mean(cw, [f"iBAQ H Rep{i}" for i in (1, 2, 3)])})}
# ---- embryo
ST = ["GV", "MII", "1cell", "2cell", "4cell", "8cell"]
ka = mq(TV / "kakihara2025_embryo/proteinGroups_Wholeembryo_2021_03ver.txt")
zh = [mq(TV / f"zhang2023_embryo_pxd035696/{f}_proteinGroups.txt") for f in ("MS200353", "MS201158")]
ZHC = {"GV": "GV", "MII": "MII", "1cell": "PN5", "2cell": "L2C", "4cell": "4C", "8cell": "8C"}
zz = pd.concat([frame(z.tx, {s: np.log2(z[f"LFQ intensity {c}"].replace(0, np.nan)) for s, c in ZHC.items()}) for z in zh], axis=1)
zz = pd.DataFrame({s: zz[s].mean(1).where(zz[s].notna().sum(1) >= 2) for s in ST})
zu = pd.read_excel(TV / "zhu2025_embryo_pxd043363/20220917_mice_21sample_timePoint_PGsReport.xlsx", sheet_name="data"); zu["tx"] = zu["UniProt"].map(ids_tx)
zu = zu.dropna(subset=["tx"]); ZUC = {"MII": "MII", "1cell": "L1C", "2cell": "L2C", "4cell": "4C", "8cell": "8C"}
P["embryo"] = {"Kakihara 2025 (LFQ; current)": frame(ka.tx, {s: stage_mean(ka, [f"LFQ intensity {s}_1", f"LFQ intensity {s}_2"]) for s in ST}),
               "Zhang 2023 PXD035696 (LFQ, 2 runs)": zz,
               "Zhu 2025 PXD043363 (DIA)": frame(zu.tx, {s: stage_mean(zu, [f"mice_{c}_{i}" for i in (1, 2, 3)]) for s, c in ZUC.items()})}

RUNS = {"sperm": RS / "sperm_wang2020/cv5_r4", "hspc": RS / "hspc_wang2025/cv5_r4", "embryo": RS / "tissue_riboitp_embryo/cv5_sametissue_r4"}


def pb(counts, stages):
    out = {}
    for s in pd.unique(stages):
        c = counts[:, stages == s].sum(1).astype(float); out[s] = np.where(c > 0, np.log2(c / c.sum() * 1e6 + 1), np.nan)
    c = counts.sum(1).astype(float); out["pooled"] = np.where(c > 0, np.log2(c / c.sum() * 1e6 + 1), np.nan); return out


rows = []
for ds, D in RUNS.items():
    genes = pd.read_csv(D / "fold0/genes.csv").transcript_id.to_numpy(); C = pd.read_csv(D / "cells.csv")
    raw = np.load(D / "raw_counts.npy"); raw = raw if raw.shape[0] == len(genes) else raw.T
    INP = {"Ribo-seq pseudo-bulk": pb(raw, C.stage.to_numpy())}
    if (D / "rna_counts.npy").exists():
        rna = np.load(D / "rna_counts.npy"); rna = rna if rna.shape[0] == len(genes) else rna.T; INP["RNA-seq pseudo-bulk"] = pb(rna, pd.read_csv(D / "rna_cells.csv").stage.to_numpy())
    for pn, T in P[ds].items():
        T = T.reindex(genes); T["pooled"] = T.mean(1) if "pooled" not in T else T["pooled"]
        for inn, X in INP.items():
            for s in T.columns:
                if s not in X: continue
                x, y = X[s], T[s].to_numpy(float); m = np.isfinite(x) & np.isfinite(y)
                if m.sum() > 50: rows.append({"dataset": ds, "proteome": pn, "input": inn, "stage": s, "n_genes": int(m.sum()), "r": pearsonr(x[m], y[m])[0]})
    names = list(P[ds]); Tp = {pn: P[ds][pn].reindex(genes) for pn in names}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = Tp[names[i]], Tp[names[j]]
            for s in [c for c in a.columns if c in b.columns] or []:
                x, y = a[s].to_numpy(float), b[s].to_numpy(float); m = np.isfinite(x) & np.isfinite(y)
                if m.sum() > 50: rows.append({"dataset": ds, "proteome": f"{names[i]} vs {names[j]}", "input": "proteome vs proteome", "stage": s, "n_genes": int(m.sum()), "r": pearsonr(x[m], y[m])[0]})
D_ = pd.DataFrame(rows); D_.to_csv(OUT / "proteome_compat_long.csv", index=False)
W = D_.pivot_table(index=["dataset", "input", "proteome"], columns="stage", values="r"); W["n_genes(min)"] = D_.groupby(["dataset", "input", "proteome"]).n_genes.min()
W.to_csv(OUT / "proteome_compat_wide.csv"); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(W.round(3).to_string())
