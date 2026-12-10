"""7 Dec: external stage validation of RECIPE on Ribo-ITP mouse oocytes / embryos (outputs of embryo_riboitp_recipe.py, 5-fold CV).
Truth (never used in training): Kakihara et al. 2025 whole-embryo LFQ (jPOST JPST003519), log2, mean of the 2 replicates per stage
(>= 1 valid), proteins with a value at all 6 stages (GV, MII, 1-, 2-, 4-, 8-cell).
Every labelled gene is tested in exactly one fold (prediction from that fold). Per stage and method: RECIPE (each seed; protein scale
mean over the stage's samples, log2), RECIPE no head, raw Ribo-ITP (library-size normalised mean, log2(x + 0.1 * median)), RNA-seq
(Smart-seq3 of the same study, same normalisation).
Metrics on test genes: stage specificity (centred across the 6 stages per gene) pooled Pearson and per stage; 8-cell - GV log2 FC
Pearson / Spearman; LAG: centred translation at stage i vs centred protein at stage i+1 (5 transitions pooled) - same-stage value for
comparison; markers: 30 test genes with the largest measured 8-cell - GV increase / decrease -> one-sided Mann-Whitney; level r per stage
and all-sample control; bootstrap (1000 over genes) RECIPE minus raw for the pooled specificity r.
Outputs OUT_DIR/eval/{metrics.csv, markers.csv, bootstrap.csv, cell8_gv_scatter.pdf/png}
Usage: embryo_riboitp_eval.py OUT_DIR"""
import glob, os, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu, pearsonr, spearmanr  # noqa: E402
R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"; D = Path(sys.argv[1]); TRUTH = os.environ.get("TRUTH", "kakihara2025")  # 7 Dec: kakihara2025 (default) | zhu2025 (PXD043363, DIA, MII..8C x 3)
E = D / ("eval" if TRUTH == "kakihara2025" else f"eval_{TRUTH}"); E.mkdir(exist_ok=True)
ST = ["GV", "MII", "1cell", "2cell", "4cell", "8cell"]
C = pd.read_csv(D / "cells.csv"); stg = C.stage.to_numpy(); raw = np.load(D / "raw_counts.npy")
RC = pd.read_csv(D / "rna_cells.csv"); rna = np.load(D / "rna_counts.npy")
G0 = pd.read_csv(D / "fold0/genes.csv"); genes = G0.transcript_id.to_numpy(); labelled = G0.split.ne("unlabelled").to_numpy()
test_fold = np.full(len(genes), -1)
for k in range(5):
    g = pd.read_csv(D / f"fold{k}/genes.csv"); test_fold[g.split.eq("test").to_numpy()] = k
def by_stage_protein(P):
    Q = np.maximum(np.exp2(P.astype(np.float64)) - 1, 0); return pd.DataFrame({s: np.log2(Q[stg == s].mean(0) + 1e-3) for s in ST}, index=genes)
def pooled(name):
    out = pd.DataFrame(np.nan, index=genes, columns=ST)
    for k in range(5):
        f = D / f"fold{k}/{name}.npy"; m = test_fold == k
        if f.exists() and m.any(): out.loc[m, :] = by_stage_protein(np.load(f)).loc[m, :].to_numpy()
    return out
def norm_means(cnt, labels):
    tot = cnt.sum(0); n = cnt / np.where(tot > 0, tot, 1) * np.median(tot[tot > 0]); M = pd.DataFrame({s: n[:, labels == s].mean(1) for s in ST}, index=genes)
    return np.log2(M + 0.1 * np.median(M.values[M.values > 0]))
METH = {}
for f in sorted(glob.glob(str(D / "fold0/prediction_seed*.npy"))):
    s = Path(f).stem.replace("prediction_seed", ""); METH[f"RECIPE seed {s}"] = pooled(f"prediction_seed{s}")
METH["RECIPE no head"] = pooled("prediction_nohead"); METH["Label proteome (ceiling)"] = pd.DataFrame({s: G0.label.to_numpy() for s in ST}, index=genes); METH["Ribo-ITP (raw)"] = norm_means(raw.astype(np.float64), stg)
METH["RNA-seq"] = norm_means(rna.astype(np.float64), RC.stage.to_numpy())
# truth
ref = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); prot2tx = dict(zip(ref.protein_id_x.str.split(".").str[0], ref.transcript_id.str.split(".").str[0]))
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot
pg = pd.read_csv(TV / "kakihara2025_embryo/proteinGroups_Wholeembryo_2021_03ver.txt", sep="\t", low_memory=False)
pg = pg[(pg.Reverse != "+") & (pg["Potential contaminant"] != "+") & (pg["Only identified by site"] != "+")]
def pg_tx(ids):
    for a in str(ids).split(";"):
        if a.startswith("CON__") or a.startswith("REV__"): continue
        a = a.split("|")[1] if "|" in a else a  # 'sp|Q5U405|TMPSD_MOUSE' -> Q5U405
        p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return None
pg["tx"] = pg["Majority protein IDs"].map(pg_tx); pg = pg.dropna(subset=["tx"])
T = pd.DataFrame({s: np.log2(pg[[f"LFQ intensity {s}_1", f"LFQ intensity {s}_2"]].replace(0, np.nan)).mean(1).to_numpy() for s in ST}, index=pg.tx.to_numpy())
T = T[~T.index.duplicated()].reindex(genes)
STT = ST  # stages with truth
if TRUTH == "zhu2025":  # Zhu et al. 2025 Cell, DIA (Spectronaut PG report), 3 replicates; stage = mean of log2 over replicates with >= 2 valid
    z = pd.read_excel(TV / "zhu2025_embryo_pxd043363/20220917_mice_21sample_timePoint_PGsReport.xlsx", sheet_name="data")
    z["tx"] = z["UniProt"].map(pg_tx); z = z.dropna(subset=["tx"]); STT = ["MII", "1cell", "2cell", "4cell", "8cell"]
    ZC = {"MII": "MII", "1cell": "L1C", "2cell": "L2C", "4cell": "4C", "8cell": "8C"}; T = pd.DataFrame(index=z.tx.to_numpy())
    for s_, c in ZC.items():
        L = np.log2(z[[f"mice_{c}_{i}" for i in (1, 2, 3)]].apply(pd.to_numeric, errors="coerce").replace(0, np.nan)); T[s_] = L.mean(1).where(L.notna().sum(1) >= 2).to_numpy()
    T = T[~T.index.duplicated()].reindex(genes)
F0 = STT[0]  # baseline stage for the late - early contrast (GV for Kakihara, MII for Zhu)
T = T[STT]; m = labelled & T.notna().all(1).to_numpy() & (test_fold >= 0)
print(f"genes {len(genes)}, labelled {labelled.sum()}, test genes with all-stage truth {m.sum()}", flush=True)
cen = lambda M: M.sub(M.mean(1), axis=0)  # noqa: E731
Tc = cen(T[m]); tf = (T["8cell"] - T[F0])[m]; rows, mk, bs = [], [], []
for mn, M in METH.items():
    M = M[STT]; Mc = cen(M[m]); pf = (M["8cell"] - M[F0])[m]; nT = len(STT) - 1
    lag = pearsonr(np.concatenate([Mc[STT[i]].to_numpy() for i in range(nT)]), np.concatenate([Tc[STT[i + 1]].to_numpy() for i in range(nT)]))[0]
    same = pearsonr(np.concatenate([Mc[STT[i + 1]].to_numpy() for i in range(nT)]), np.concatenate([Tc[STT[i + 1]].to_numpy() for i in range(nT)]))[0]
    rows.append({"method": mn, "n_genes": int(m.sum()), "stage_spec_r_pooled": pearsonr(Mc.values.ravel(), Tc.values.ravel())[0],
                 **{f"spec_r_{s}": pearsonr(Mc[s], Tc[s])[0] for s in STT}, "cell8_GV_pearson": pearsonr(pf, tf)[0], "cell8_GV_spearman": spearmanr(pf, tf)[0],
                 "lag_r_translation_i_vs_protein_i+1": lag, "same_stage_r_i+1": same,
                 **{f"level_r_{s}": pearsonr(M[m][s], T[m][s])[0] for s in STT}, f"level_r_allsamples_{F0}": pearsonr(M[m].mean(1), T[m][F0])[0]})
    for d, top in (("up", tf.nlargest(30).index), ("down", tf.nsmallest(30).index)):
        rest = tf.index.difference(top)
        mk.append({"method": mn, "set": f"8cell-{F0} top30 {d}", "P": mannwhitneyu(pf[top], pf[rest], alternative="greater" if d == "up" else "less").pvalue,
                   "median_diff": float(pf[top].median() - pf[rest].median())})
rng = np.random.default_rng(0); idx = np.arange(int(m.sum())); Rc = cen(METH["Ribo-ITP (raw)"][STT][m]).values
for mn in [k for k in METH if k.startswith("RECIPE")]:
    Mc = cen(METH[mn][STT][m]).values; d = []
    for _ in range(1000):
        b = rng.choice(idx, len(idx)); d.append(pearsonr(Mc[b].ravel(), Tc.values[b].ravel())[0] - pearsonr(Rc[b].ravel(), Tc.values[b].ravel())[0])
    d = np.array(d); bs.append({"method": mn, "diff_mean": d.mean(), "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5), "P_recipe_le_raw": (d <= 0).mean()})
MT, MK, BS = pd.DataFrame(rows), pd.DataFrame(mk), pd.DataFrame(bs)
MT.to_csv(E / "metrics.csv", index=False); MK.to_csv(E / "markers.csv", index=False); BS.to_csv(E / "bootstrap.csv", index=False)
pd.set_option("display.width", 260); print(MT.round(3).to_string(index=False)); print(MK.pivot(index="method", columns="set", values="P").map(lambda v: f"{v:.1e}").to_string())
print(BS.round(4).to_string(index=False))
rec = [k for k in METH if k.startswith("RECIPE seed")][0]; fig, axes = plt.subplots(1, 4, figsize=(9.5, 2.5))
for ax, mn in zip(axes, (rec, "RECIPE no head", "Ribo-ITP (raw)", "RNA-seq")):
    pf = (METH[mn]["8cell"] - METH[mn][F0])[m]; ax.scatter(pf, tf, s=4, lw=0, alpha=0.6, color="#C8553D")
    ax.set_title(f"{mn}\nr = {pearsonr(pf, tf)[0]:.3f} (n = {int(m.sum())})", fontsize=6.5)
    ax.set_xlabel(f"8-cell − {F0} log2 (predicted / input)", fontsize=6); ax.set_ylabel(f"8-cell − {F0} log2 protein ({TRUTH})", fontsize=6)
    ax.tick_params(labelsize=6); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(E / f"cell8_gv_scatter.{ext}", dpi=220, bbox_inches="tight")
