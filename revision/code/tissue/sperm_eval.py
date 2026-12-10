"""7 Dec: stage evaluation of sperm_recipe.py outputs (external validation B). Same metrics as embryo_riboitp_eval.py.
Truth (never used in training): Li et al. 2022 TMT10 of FACS-purified germ cells (PXD020874, MaxQuant 'Reporter intensity corrected <c> Goup<g>').
Channel -> stage (inferred from marker proteins before evaluation: Dmrt1/Zbtb16, Sycp3/Sycp1, Acrv1/Tnp1, Prm2/Odf1/Akap4; see HANDOFF 7 Dec):
channels 1/5 spermatogonia (no Ribo-seq, not used), 2/6 spermatocytes, 3/7 round spermatids, 4/8 elongated spermatids, in both TMT groups.
log2 reporter intensity, median-centred per channel; stage = mean of its 4 channels (2 per group x 2 groups); proteins with all 4 channels valid.
Methods: RECIPE (each seed; protein scale mean over the stage's libraries, log2), RECIPE no head, raw Ribo-seq (library-size normalised mean,
log2(x + 0.1 * median)), RNA-seq of the same cells (authors' CDS counts, same normalisation).
Metrics on test genes (every labelled gene tested once): level r per stage; stage specificity (centred across the 3 stages per gene) pooled
and per stage; Elongated - Spermatocyte log2 FC Pearson / Spearman; markers (30 largest increases / decreases); bootstrap (1000 over genes)
RECIPE minus raw for the pooled specificity r.
Outputs OUT_DIR/eval/{metrics.csv, markers.csv, bootstrap.csv}. Usage: sperm_eval.py OUT_DIR"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"; D = Path(sys.argv[1]); E = D / "eval"; E.mkdir(exist_ok=True)
ST = ["Spermatocyte", "Round", "Elongated"]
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
METH["RECIPE no head"] = pooled("prediction_nohead"); METH["Label proteome (ceiling)"] = pd.DataFrame({s: G0.label.to_numpy() for s in ST}, index=genes); METH["Ribo-seq (raw)"] = norm_means(raw.astype(np.float64), stg)
METH["RNA-seq"] = norm_means(rna.astype(np.float64), RC.stage.to_numpy())
# truth
ref = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); prot2tx = dict(zip(ref.protein_id_x.str.split(".").str[0], ref.transcript_id.str.split(".").str[0]))
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot
sym2tx = {}
for s_, t_ in zip(bm[bm.tx.isin(set(ref.transcript_id.str.split(".").str[0]))].symbol, bm[bm.tx.isin(set(ref.transcript_id.str.split(".").str[0]))].tx): sym2tx.setdefault(s_, t_)
pg = pd.read_csv(TV / "sperm_li2022_pxd020874/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+") & (pg.get("Only identified by site") != "+")]
def pg_tx(row):
    for a in str(row["Majority protein IDs"]).split(";"):
        a = a.split("|")[1] if "|" in a else a; p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return sym2tx.get(str(row["Gene names"]).split(";")[0])
pg["tx"] = pg.apply(pg_tx, axis=1); pg = pg.dropna(subset=["tx"])
CH = {"Spermatocyte": (2, 6), "Round": (3, 7), "Elongated": (4, 8)}
Lc = {}
for s, chs in CH.items():
    cols = [f"Reporter intensity corrected {c} Goup{g}" for g in (1, 2) for c in chs]
    L = np.log2(pg[cols].replace(0, np.nan)); L = L - L.median(); Lc[s] = L.mean(1).where(L.notna().all(1))
T = pd.DataFrame({s: Lc[s].to_numpy() for s in ST}, index=pg.tx.to_numpy()); T = T[~T.index.duplicated()].reindex(genes)
m = labelled & T.notna().all(1).to_numpy() & (test_fold >= 0)
print(f"genes {len(genes)}, labelled {labelled.sum()}, test genes with all-stage truth {m.sum()}", flush=True)
cen = lambda M: M.sub(M.mean(1), axis=0)  # noqa: E731
Tc = cen(T[m]); tf = (T["Elongated"] - T["Spermatocyte"])[m]; rows, mk, bs = [], [], []
for mn, M in METH.items():
    Mc = cen(M[m]); pf = (M["Elongated"] - M["Spermatocyte"])[m]
    rows.append({"method": mn, "n_genes": int(m.sum()), "stage_spec_r_pooled": pearsonr(Mc.values.ravel(), Tc.values.ravel())[0],
                 **{f"spec_r_{s}": pearsonr(Mc[s], Tc[s])[0] for s in ST}, "elong_sc_pearson": pearsonr(pf, tf)[0], "elong_sc_spearman": spearmanr(pf, tf)[0],
                 **{f"level_r_{s}": pearsonr(M[m][s], T[m][s])[0] for s in ST}})
    for d, top in (("up", tf.nlargest(30).index), ("down", tf.nsmallest(30).index)):
        rest = tf.index.difference(top)
        mk.append({"method": mn, "set": f"Elongated-Spermatocyte top30 {d}", "P": mannwhitneyu(pf[top], pf[rest], alternative="greater" if d == "up" else "less").pvalue,
                   "median_diff": float(pf[top].median() - pf[rest].median())})
rng = np.random.default_rng(0); idx = np.arange(int(m.sum())); Rc = cen(METH["Ribo-seq (raw)"][m]).values
for mn in [k for k in METH if k.startswith("RECIPE")]:
    Mc = cen(METH[mn][m]).values; d = []
    for _ in range(1000):
        b = rng.choice(idx, len(idx)); d.append(pearsonr(Mc[b].ravel(), Tc.values[b].ravel())[0] - pearsonr(Rc[b].ravel(), Tc.values[b].ravel())[0])
    d = np.array(d); bs.append({"method": mn, "diff_mean": d.mean(), "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5), "P_recipe_le_raw": (d <= 0).mean()})
MT, MK, BS = pd.DataFrame(rows), pd.DataFrame(mk), pd.DataFrame(bs)
MT.to_csv(E / "metrics.csv", index=False); MK.to_csv(E / "markers.csv", index=False); BS.to_csv(E / "bootstrap.csv", index=False)
pd.set_option("display.width", 260); print(MT.round(3).to_string(index=False)); print(MK.pivot(index="method", columns="set", values="P").map(lambda v: f"{v:.1e}").to_string())
print(BS.round(4).to_string(index=False))
