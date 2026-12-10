"""7 Dec: external cell-cycle-phase validation of RECIPE on RIBOmap HeLa-FUCCI (outputs of hela_ribomap_recipe.py, 5-fold CV).
Truth (never used in training): Herr et al. 2020 TMT total proteome of FACS-sorted HeLa-Fucci (experiment E1; reporter channels
0-2 = G1, 3-5 = S, 6-8 = G2/M; verified with CCNB1 / GMNN / CDC20 / CCNA2 up and CCNE1 down in G2/M), log2, per-channel median
normalised, mean per phase; proteins quantified in all 9 channels.
Every labelled gene is a test gene in exactly one fold; its prediction is taken from that fold (no leakage of its own label).
Per phase and method: RECIPE (each seed; protein scale, mean of 2^P - 1 over the phase's cells, log2), RECIPE no head (base + deviation),
raw RIBOmap (library-size normalised mean, log2(x + 0.1 * median)), STARmap RNA (HeLa, same normalisation).
Metrics on test genes: phase specificity (values centred across G1 / S / G2M per gene) pooled Pearson and per phase; G2M - G1 log2 FC
Pearson / Spearman; markers: the 30 test genes with the largest measured G2M - G1 increase (and decrease) -> one-sided Mann-Whitney of
the method's G2M - G1 vs the other test genes; level r per phase (log levels) and all-cell control; bootstrap (1000 over genes) of
RECIPE minus raw RIBOmap for the pooled specificity r.
Outputs OUT_DIR/eval/{metrics.csv, markers.csv, bootstrap.csv, g2m_g1_scatter.pdf/png}
Usage: hela_ribomap_eval.py OUT_DIR"""
import glob, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu, pearsonr, spearmanr  # noqa: E402
R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"; D = Path(sys.argv[1]); import os; TRUTH = os.environ.get("TRUTH", "herr2020")  # 7 Dec: herr2020 (default, TMT) | aviner2015 (PXD002802, LFQ, G1/S/G2M x 3)
E = D / ("eval" if TRUTH == "herr2020" else f"eval_{TRUTH}"); E.mkdir(exist_ok=True)
C = pd.read_csv(D / "cells.csv"); ph = C.phase.to_numpy(); PH = ["G1", "S", "G2M"]; raw = np.load(D / "raw_counts.npy")
G0 = pd.read_csv(D / "fold0/genes.csv"); genes = G0.transcript_id.to_numpy(); labelled = G0.split.ne("unlabelled").to_numpy()
test_fold = np.full(len(genes), -1)
for k in range(5):
    g = pd.read_csv(D / f"fold{k}/genes.csv"); test_fold[g.split.eq("test").to_numpy()] = k

def by_phase_protein(P):  # cells x genes (log2(p / med + 1)) -> genes x phase log2 mean protein
    Q = np.maximum(np.exp2(P.astype(np.float64)) - 1, 0); return pd.DataFrame({p: np.log2(Q[ph == p].mean(0) + 1e-3) for p in PH}, index=genes)
def pooled(name):
    out = pd.DataFrame(np.nan, index=genes, columns=PH)
    for k in range(5):
        f = D / f"fold{k}/{name}.npy"; m = test_fold == k
        if f.exists() and m.any(): out.loc[m, :] = by_phase_protein(np.load(f)).loc[m, :].to_numpy()
    return out
def norm_means(cnt, labels):
    tot = cnt.sum(0); n = cnt / np.where(tot > 0, tot, 1) * np.median(tot[tot > 0]); M = pd.DataFrame({p: n[:, labels == p].mean(1) for p in PH}, index=genes)
    return np.log2(M + 0.1 * np.median(M.values[M.values > 0]))
METH = {}
for f in sorted(glob.glob(str(D / "fold0/prediction_seed*.npy"))):
    s = Path(f).stem.replace("prediction_seed", ""); METH[f"RECIPE seed {s}"] = pooled(f"prediction_seed{s}")
METH["RECIPE no head"] = pooled("prediction_nohead"); METH["Label proteome (ceiling)"] = pd.DataFrame({p: G0.label.to_numpy() for p in PH}, index=genes); METH["RIBOmap (raw)"] = norm_means(raw, ph)
bm = pd.read_csv(TV / "orthologs/human_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
UNIV = pd.read_csv(R / "RECIPE/data/bulk/human_reference.csv").transcript_id.str.split(".").str[0].to_numpy()  # same symbol -> tx rule as hela_ribomap_recipe.py
gc = pd.read_csv(R / "public/reference/human_gencode38/gencode38_cds.csv", usecols=["transcript_id", "gene_name"]); gc["tx"] = gc.transcript_id.str.split(".").str[0]
gc = gc.drop_duplicates("tx").set_index("tx").gene_name.reindex(UNIV).dropna()  # 7 Dec: GENCODE v38 symbols (the BioMart table lacks ~2,500 universe transcripts)
sym2tx = {}
for s_, t_ in zip(gc.to_numpy(), gc.index): sym2tx.setdefault(s_, t_)
tx2sym = gc.to_dict()
S = pd.read_csv(TV / "ribomap/cell_culture_starmap_expression_matrix_raw.csv", index_col=0)
smeta = pd.read_csv(TV / "ribomap/cell_culture_starmap_metadata.csv", skiprows=[1]).set_index("NAME").reindex(S.columns)
S = S[S.index.isin(sym2tx.keys())]; S.index = [sym2tx[x] for x in S.index]; S = S.groupby(level=0).sum().reindex(genes).fillna(0)
METH["STARmap RNA"] = norm_means(S.to_numpy(np.float64), smeta.cell_cycle.to_numpy())
# truth
ref = pd.read_csv(R / "RECIPE/data/bulk/human_reference.csv"); prot2tx = dict(zip(ref.protein_x.str.split(".").str[0], ref.transcript_id.str.split(".").str[0]))
up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot
pg = pd.read_csv(TV / "herr2020_hela_cc/txt/proteinGroups.txt", sep="\t", low_memory=False); pg = pg[(pg.Reverse != "+") & (pg["Potential contaminant"] != "+")]
def pg_tx(row):
    for a in str(row["Majority protein IDs"]).split(";"):
        p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return sym2tx.get(str(row["Gene names"]).split(";")[0])
pg["tx"] = pg.apply(pg_tx, axis=1); pg = pg.dropna(subset=["tx"])
Rp = pg[[f"Reporter intensity corrected {i} E1" for i in range(9)]].replace(0, np.nan); ok = Rp.notna().all(1); L = np.log2(Rp[ok]); L = L - L.median()
T = pd.DataFrame({"G1": L.iloc[:, 0:3].mean(1).to_numpy(), "S": L.iloc[:, 3:6].mean(1).to_numpy(), "G2M": L.iloc[:, 6:9].mean(1).to_numpy()}, index=pg.tx[ok].to_numpy())
T = T[~T.index.duplicated()].reindex(genes)
if TRUTH == "aviner2015":  # Aviner et al. 2015 PLoS Genet, HeLa S3 double-thymidine release, MaxQuant LFQ; phase = mean log2 LFQ (>= 2 of 3 valid)
    pa = pd.read_csv(TV / "aviner2015_hela_pxd002802/proteinGroups_proteome.txt", sep="\t", low_memory=False)
    pa = pa[(pa.Reverse != "+") & (pa["Potential contaminant"] != "+") & (pa.get("Only identified by site", "") != "+")]
    pa["tx"] = pa.apply(pg_tx, axis=1); pa = pa.dropna(subset=["tx"]); T = pd.DataFrame(index=pa.tx.to_numpy())
    for p_, c in {"G1": "G1", "S": "S", "G2M": "G2/M"}.items():
        L = np.log2(pa[[f"LFQ intensity {c}_{i}" for i in (1, 2, 3)]].replace(0, np.nan)); T[p_] = L.mean(1).where(L.notna().sum(1) >= 2).to_numpy()
    T = T[~T.index.duplicated()].reindex(genes)
m = labelled & T.notna().all(1).to_numpy() & (test_fold >= 0)
print(f"genes {len(genes)}, labelled {labelled.sum()}, test genes with phase truth {m.sum()}", flush=True)
cen = lambda M: M.sub(M.mean(1), axis=0)  # noqa: E731
Tc = cen(T[m]); tf = (T.G2M - T.G1)[m]; rows, mk, bs = [], [], []
for mn, M in METH.items():
    Mc = cen(M[m]); pf = (M.G2M - M.G1)[m]; ok2 = pf.notna() & tf.notna()
    allc = M[m].mean(1)
    rows.append({"method": mn, "n_genes": int(m.sum()), "phase_spec_r_pooled": pearsonr(Mc.values.ravel(), Tc.values.ravel())[0],
                 **{f"spec_r_{p}": pearsonr(Mc[p], Tc[p])[0] for p in PH}, "G2M_G1_pearson": pearsonr(pf[ok2], tf[ok2])[0],
                 "G2M_G1_spearman": spearmanr(pf[ok2], tf[ok2])[0], **{f"level_r_{p}": pearsonr(M[m][p], T[m][p])[0] for p in PH},
                 "level_r_allcells_G1": pearsonr(allc, T[m].G1)[0]})
    for d, top in (("up", tf.nlargest(30).index), ("down", tf.nsmallest(30).index)):
        rest = tf.index.difference(top)
        mk.append({"method": mn, "set": f"G2M-G1 top30 {d}", "P": mannwhitneyu(pf[top], pf[rest], alternative="greater" if d == "up" else "less").pvalue,
                   "median_diff": float(pf[top].median() - pf[rest].median())})
rng = np.random.default_rng(0); idx = np.arange(int(m.sum())); Rc = cen(METH["RIBOmap (raw)"][m]).values
for mn in [k for k in METH if k.startswith("RECIPE")]:
    Mc = cen(METH[mn][m]).values; d = []
    for _ in range(1000):
        b = rng.choice(idx, len(idx)); d.append(pearsonr(Mc[b].ravel(), Tc.values[b].ravel())[0] - pearsonr(Rc[b].ravel(), Tc.values[b].ravel())[0])
    d = np.array(d); bs.append({"method": mn, "diff_mean": d.mean(), "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5), "P_recipe_le_raw": (d <= 0).mean()})
MT, MK, BS = pd.DataFrame(rows), pd.DataFrame(mk), pd.DataFrame(bs)
MT.to_csv(E / "metrics.csv", index=False); MK.to_csv(E / "markers.csv", index=False); BS.to_csv(E / "bootstrap.csv", index=False)
pd.set_option("display.width", 250); print(MT.round(3).to_string(index=False)); print(MK.pivot(index="method", columns="set", values="P").map(lambda v: f"{v:.1e}").to_string())
print(BS.round(4).to_string(index=False))
rec = [k for k in METH if k.startswith("RECIPE seed")][0]; fig, axes = plt.subplots(1, 4, figsize=(9.5, 2.5))
for ax, mn in zip(axes, (rec, "RECIPE no head", "RIBOmap (raw)", "STARmap RNA")):
    pf = (METH[mn].G2M - METH[mn].G1)[m]; ax.scatter(pf, tf, s=4, lw=0, alpha=0.6, color="#4F7CAC")
    ok2 = pf.notna(); ax.set_title(f"{mn}\nr = {pearsonr(pf[ok2], tf[ok2])[0]:.3f} (n = {int(ok2.sum())})", fontsize=6.5)
    ax.set_xlabel("G2/M − G1 log2 (predicted / measured input)", fontsize=6); ax.set_ylabel("G2/M − G1 log2 protein (Herr 2020)", fontsize=6)
    ax.tick_params(labelsize=6); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(E / f"g2m_g1_scatter.{ext}", dpi=220, bbox_inches="tight")
