"""7 Dec: state evaluation of hspc_recipe.py outputs (external validation B primary). Same metrics as sperm_eval.py / embryo_riboitp_eval.py.
Truth (never used in training): Zaro et al. 2020 eLife supplementary file 1 'Table 1 Individual Runs' (adult runs only); state value = log2 mean of
the state's runs (>= 2 non-zero), LT-HSC = HSC, MPP = MPPa + MPPb + MPPc runs pooled (pre-specified; GEO gives no MPP gating).
Methods: RECIPE (each seed; protein scale mean over the state's libraries, log2), RECIPE no head, raw Ribo-seq (library-size normalised mean).
Metrics on test genes: level r per state; specificity (centred across the 6 states) pooled / per state; MEP - LT-HSC log2 FC; markers; bootstrap.
Outputs OUT_DIR/eval/{metrics.csv, markers.csv, bootstrap.csv}. Usage: hspc_eval.py OUT_DIR"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"; D = Path(sys.argv[1]); E = D / "eval"; E.mkdir(exist_ok=True)
ST = ["LT.HSC", "MPP", "CLP", "CMP", "GMP", "MEP"]; LATE, EARLY = "MEP", "LT.HSC"
C = pd.read_csv(D / "cells.csv"); stg = C.stage.to_numpy(); raw = np.load(D / "raw_counts.npy")
HAS_RNA = (D / "rna_counts.npy").exists()
if HAS_RNA: RC = pd.read_csv(D / "rna_cells.csv"); rna = np.load(D / "rna_counts.npy")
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
if HAS_RNA: METH["RNA-seq"] = norm_means(rna.astype(np.float64), RC.stage.to_numpy())
# truth: Zaro 2020 adult runs per state
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
ref = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); utx = set(ref.transcript_id.str.split(".").str[0]); sym2tx = {}
for s_, t_ in zip(bm[bm.tx.isin(utx)].symbol, bm[bm.tx.isin(utx)].tx): sym2tx.setdefault(s_, t_)
Z = pd.read_excel(TV / "zaro2020_hspc_elife/elife-62210-supp1-v1.xlsx", sheet_name="Table 1 Individual Runs")
Z = Z[Z.iloc[:, 0].map(lambda v: isinstance(v, str))].set_index(Z.columns[0]); Z = Z[[c for c in Z.columns if not str(c).startswith("Old")]].apply(pd.to_numeric, errors="coerce")
Z = Z[Z.index.isin(sym2tx.keys())]; Z.index = [sym2tx[x] for x in Z.index]; Z = Z[~Z.index.duplicated()].replace(0, np.nan)
PFX = {"LT.HSC": ("HSC ",), "MPP": ("MPPa ", "MPPb ", "MPPc "), "CLP": ("CLP ",), "CMP": ("CMP ",), "GMP": ("GMP ",), "MEP": ("MEP ",)}
T = pd.DataFrame(index=Z.index)
for s_, pf in PFX.items():
    L = Z[[c for c in Z.columns if str(c).startswith(pf)]]; T[s_] = np.log2(L.mean(1)).where(L.notna().sum(1) >= 2)
T = T.reindex(genes)
m = labelled & T.notna().all(1).to_numpy() & (test_fold >= 0)
print(f"genes {len(genes)}, labelled {labelled.sum()}, test genes with all-stage truth {m.sum()}", flush=True)
cen = lambda M: M.sub(M.mean(1), axis=0)  # noqa: E731
Tc = cen(T[m]); tf = (T[LATE] - T[EARLY])[m]; rows, mk, bs = [], [], []
for mn, M in METH.items():
    Mc = cen(M[m]); pf = (M[LATE] - M[EARLY])[m]
    rows.append({"method": mn, "n_genes": int(m.sum()), "stage_spec_r_pooled": pearsonr(Mc.values.ravel(), Tc.values.ravel())[0],
                 **{f"spec_r_{s}": pearsonr(Mc[s], Tc[s])[0] for s in ST}, "late_early_pearson": pearsonr(pf, tf)[0], "late_early_spearman": spearmanr(pf, tf)[0],
                 **{f"level_r_{s}": pearsonr(M[m][s], T[m][s])[0] for s in ST}})
    for d, top in (("up", tf.nlargest(30).index), ("down", tf.nsmallest(30).index)):
        rest = tf.index.difference(top)
        mk.append({"method": mn, "set": f"{LATE}-{EARLY} top30 {d}", "P": mannwhitneyu(pf[top], pf[rest], alternative="greater" if d == "up" else "less").pvalue,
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
