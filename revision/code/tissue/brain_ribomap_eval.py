"""7 Dec: external cell-type validation of RECIPE on RIBOmap mouse brain (outputs of brain_ribomap_recipe.py).
Truth (never used in training): acutely isolated cell-type proteomes of Sharma et al. 2015 (same MaxQuant search as the whole-brain label):
Brain Astrocytes / Brain Microglia / Brain Neurons / Brain Oligodendrocytes (LFQ, >= 2 of 3 valid); secondary: cultured cells
(Astrocytes, adult Microglia, Neurons div15, Oligodendrocytes div04).
RIBOmap level_2 -> type: Astrocyte, Microglia, Oligodendrocyte, neurons = Telencephalon projecting / interneurons, Di/Mesencephalon,
Cholinergic... (other types not compared).
Per type and method: RECIPE (each phase-2 seed; protein scale, mean of 2^P - 1 over the type's cells, log2), raw RIBOmap (library-size
normalised mean, log2(x + 0.1 * median)), STARmap RNA (rep2 cells of the same types, same normalisation).
Metrics, per gene set (test genes = held out of the whole-brain label; all labelled; unlabelled):
  specificity r  : values centred across the 4 types per gene; Pearson over gene x type pairs and per type over genes
  level r        : per type, Pearson of log levels over genes
  markers        : per type, the 50 test genes most specific in the measured proteome (centred) -> one-sided Mann-Whitney of the
                   method's centred value vs the other test genes
  bootstrap (1000 over genes) of RECIPE minus raw RIBOmap specificity r
Outputs: OUT_DIR/eval/{metrics.csv, per_type.csv, markers.csv, bootstrap.csv, specificity_scatter.pdf/png}
Usage: brain_ribomap_eval.py OUT_DIR"""
import glob, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu, pearsonr  # noqa: E402
R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"; D = Path(sys.argv[1]); E = D / "eval"; E.mkdir(exist_ok=True)
G = pd.read_csv(D / "genes.csv"); C = pd.read_csv(D / "cells.csv"); raw = np.load(D / "raw_counts.npy")
NEUR = {"Telencephalon projecting neurons", "Telencephalon interneurons", "Di/Mesencephalon neurons"}
def typ(l2):
    if l2 in ("Astrocyte", "Microglia", "Oligodendrocyte"): return l2
    if l2 in NEUR or str(l2).startswith("Cholinergic"): return "Neuron"
    return None
TYPES = ["Astrocyte", "Microglia", "Neuron", "Oligodendrocyte"]; ct = C.level_2.map(typ).to_numpy()

def norm(cnt):  # genes x cells -> library-size normalised
    tot = cnt.sum(0); return cnt / np.where(tot > 0, tot, 1) * np.median(tot[tot > 0])
def type_means(Mn, labels):
    out = pd.DataFrame({t: Mn[:, labels == t].mean(1) for t in TYPES}, index=G.transcript_id); return np.log2(out + 0.1 * np.median(out.values[out.values > 0]))

METH = {"RIBOmap (raw)": type_means(norm(raw), ct)}
METH["Label proteome (ceiling)"] = pd.DataFrame({t: G.label.to_numpy() for t in TYPES}, index=G.transcript_id)  # 7 Dec: training label as predictor = abundance ceiling
for f in sorted(glob.glob(str(D / "prediction_seed*.npy"))):
    s = Path(f).stem.replace("prediction_seed", ""); P = np.maximum(np.exp2(np.load(f).astype(np.float64)) - 1, 0).T
    METH[f"RECIPE seed {s}"] = pd.DataFrame({t: np.log2(P[:, ct == t].mean(1) + 1e-3) for t in TYPES}, index=G.transcript_id)
if (D / "prediction_nohead.npy").exists():  # base + deviation without the phase-2 head (same protein-scale aggregation)
    P = np.maximum(np.exp2(np.load(D / "prediction_nohead.npy").astype(np.float64)) - 1, 0).T
    METH["RECIPE no head"] = pd.DataFrame({t: np.log2(P[:, ct == t].mean(1) + 1e-3) for t in TYPES}, index=G.transcript_id)
# STARmap RNA (rep2) for the same genes
meta = pd.read_csv(TV / "ribomap/tissue_metadata.csv", skiprows=[1]).set_index("NAME"); st = meta[(meta.protocol == "STARmap") & meta.level_2.map(typ).notna()]
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
sym2tx = {}
for s_, t_ in zip(bm[bm.tx.isin(set(G.transcript_id))].symbol, bm[bm.tx.isin(set(G.transcript_id))].tx): sym2tx.setdefault(s_, t_)
import scipy.sparse as sp  # noqa: E402
z_ = np.load(TV / "ribomap/ribomap_starmap_raw.npz", allow_pickle=False); M_ = sp.csr_matrix((z_["data"], z_["indices"], z_["indptr"]), shape=tuple(z_["shape"]))
ci = pd.Index(z_["cells"]).get_indexer(st.index); assert (ci >= 0).all(); S = pd.DataFrame(M_[:, ci].toarray(), index=z_["genes"], columns=st.index)
S = S[S.index.isin(sym2tx.keys())]; S.index = [sym2tx[x] for x in S.index]; S = S.groupby(level=0).sum().reindex(G.transcript_id).fillna(0)
METH["STARmap RNA"] = type_means(norm(S[st.index].to_numpy(np.float64)), st.level_2.map(typ).to_numpy())
# truth: Sharma cell types
pg = pd.read_csv(TV / "sharma2015/singleshot/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+") & (pg.get("Only identified by site") != "+")]
ref = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); prot2tx = dict(zip(ref.protein_id_x.str.split(".").str[0], ref.transcript_id.str.split(".").str[0]))
up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot
def pg_tx(row):
    for a in str(row["Majority protein IDs"]).split(";"):
        p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return sym2tx.get(str(row["Gene names"]).split(";")[0])
pg["tx"] = pg.apply(pg_tx, axis=1); n_pg = len(pg); pg = pg.dropna(subset=["tx"])
TRUTH = {"isolated": {"Astrocyte": "Brain Astrocytes", "Microglia": "Brain Microglia", "Neuron": "Brain Neurons", "Oligodendrocyte": "Brain Oligodendrocytes"},
         "cultured": {"Astrocyte": "Astrocytes", "Microglia": "adult Microglia", "Neuron": "Neurons div15", "Oligodendrocyte": "Oligodendrocytes div04"}}
TR = {}
for k, mp in TRUTH.items():
    T = pd.DataFrame(index=pg.tx.unique())
    for t, nm in mp.items():
        L = pg[[f"LFQ intensity {nm} {i}" for i in (1, 2, 3)]].replace(0, np.nan); v = L.mean(1).where(L.notna().sum(1) >= 2)
        T[t] = pd.Series(v.to_numpy(), index=pg.tx).groupby(level=0).max()
    TR[k] = np.log2(T.reindex(G.transcript_id))
print(f"Sharma protein groups {n_pg}, mapped to the mouse universe {len(pg)} ({len(pg) / n_pg:.1%}); RIBOmap genes {len(G)}, "
      f"with isolated-cell truth for all 4 types {int(TR['isolated'].notna().all(1).sum())}", flush=True)

cen = lambda M: M.sub(M.mean(1), axis=0)  # noqa: E731
rows, prow, mrows, brow = [], [], [], []
SETS = {"test": G.split.eq("test").to_numpy(), "all labelled": G.split.ne("unlabelled").to_numpy(), "unlabelled": G.split.eq("unlabelled").to_numpy()}
for tk, T in TR.items():
    okT = T.notna().all(1).to_numpy()
    for sn, sm in SETS.items():
        m = sm & okT; Tc = cen(T[m])
        for mn, M in METH.items():
            Mc = cen(M[m]); r = pearsonr(Mc.values.ravel(), Tc.values.ravel())[0]
            rows.append({"truth": tk, "genes": sn, "method": mn, "n_genes": int(m.sum()), "specificity_r_pooled": r,
                         **{f"spec_r_{t}": pearsonr(Mc[t], Tc[t])[0] for t in TYPES}, **{f"level_r_{t}": pearsonr(M[m][t], T[m][t])[0] for t in TYPES}})
            if sn == "test":
                for t in TYPES:
                    top = Tc[t].nlargest(50).index; rest = Tc.index.difference(top)
                    mrows.append({"truth": tk, "method": mn, "type": t, "P_markers_higher": mannwhitneyu(Mc.loc[top, t], Mc.loc[rest, t], alternative="greater").pvalue,
                                  "median_diff": float(Mc.loc[top, t].median() - Mc.loc[rest, t].median())})
        if sn == "test":
            rng = np.random.default_rng(0); idx = np.arange(int(m.sum())); Rc = cen(METH["RIBOmap (raw)"][m]).values
            for mn in [k for k in METH if k.startswith("RECIPE")]:
                Mc = cen(METH[mn][m]).values; d = []
                for _ in range(1000):
                    b = rng.choice(idx, len(idx)); d.append(pearsonr(Mc[b].ravel(), Tc.values[b].ravel())[0] - pearsonr(Rc[b].ravel(), Tc.values[b].ravel())[0])
                d = np.array(d); brow.append({"truth": tk, "method": mn, "diff_mean": d.mean(), "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5), "P_recipe_le_raw": (d <= 0).mean()})
MT, MK, BS = pd.DataFrame(rows), pd.DataFrame(mrows), pd.DataFrame(brow)
MT.to_csv(E / "metrics.csv", index=False); MK.to_csv(E / "markers.csv", index=False); BS.to_csv(E / "bootstrap.csv", index=False)
pd.set_option("display.width", 250)
print(MT[["truth", "genes", "method", "n_genes", "specificity_r_pooled"] + [f"spec_r_{t}" for t in TYPES] + [f"level_r_{t}" for t in TYPES]].round(3).to_string(index=False))
print(MK.pivot_table(index=["truth", "method"], columns="type", values="P_markers_higher").map(lambda v: f"{v:.1e}").to_string())
print(BS.round(4).to_string(index=False))
# figure: specificity scatter on test genes, isolated cells (RECIPE first seed vs raw RIBOmap vs STARmap)
T = TR["isolated"]; m = SETS["test"] & T.notna().all(1).to_numpy(); Tc = cen(T[m]); rec = [k for k in METH if k.startswith("RECIPE")][0]
fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.6)); col = {"Astrocyte": "#4F7CAC", "Microglia": "#E3A66F", "Neuron": "#C8553D", "Oligodendrocyte": "#5B9E6F"}
for ax, mn in zip(axes, (rec, "RIBOmap (raw)", "STARmap RNA")):
    Mc = cen(METH[mn][m])
    for t in TYPES: ax.scatter(Mc[t], Tc[t], s=3, lw=0, alpha=0.5, color=col[t], label=t)
    r = pearsonr(Mc.values.ravel(), Tc.values.ravel())[0]; ax.set_title(f"{mn}\nr = {r:.3f} (n = {int(m.sum())} test genes x 4)", fontsize=6.5)
    ax.set_xlabel("predicted / measured translation,\ncell-type-centred log2", fontsize=6); ax.set_ylabel("isolated-cell proteome,\ncell-type-centred log2", fontsize=6)
    ax.tick_params(labelsize=6); ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=5.5, markerscale=3); fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(E / f"specificity_scatter.{ext}", dpi=220, bbox_inches="tight")
