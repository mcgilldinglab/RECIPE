"""8 Dec (user: non-scatter panels / more analyses for the main figure). RIBOmap mouse brain, RECIPE single-cell predictions of one run (the
label is the same for every cell type, so cell-type differences come only from the single cells). Truth = acutely isolated cell-type
proteomes (Sharma et al. 2015). TEST genes (never a label) with truth in all 4 types unless stated.
  e1 4x4 heatmap: Pearson r between predicted cell-type profiles and measured cell-type proteomes (each gene centred over the 4 types).
  e2 single-cell assignment: each cell's predicted profile (centred over cells) is matched to the most correlated measured cell-type
     proteome -> confusion matrix (rows annotated type, columns assigned), accuracy and balanced accuracy; RIBOmap input in the CSV.
  e3 clustered heatmap: the test genes with the largest measured differences between cell types; measured | predicted, row z-scores,
     rows ordered by hierarchical clustering of the measured profile.
  e4 UMAP of single cells from the predicted proteome (all genes), coloured by annotated cell type; k-means (k = number of types) ARI.
NOTE: with head_mode 'gene' the cell-to-cell variation of the prediction is lambda x the input deviation, so e2/e4 structure is inherited
from the RIBOmap input (reported in the CSV). Usage: fig6_brain_extra.py RUN_DIR OUT_DIR"""
import glob, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.cluster.hierarchy import leaves_list, linkage  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score  # noqa: E402

R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"
D, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 6})
TYPES = ["Astrocyte", "Microglia", "Neuron", "Oligodendrocyte"]; COL = {"Astrocyte": "#4F7CAC", "Microglia": "#E3A66F", "Neuron": "#C8553D", "Oligodendrocyte": "#5B9E6F"}
ISO = {"Astrocyte": "Brain Astrocytes", "Microglia": "Brain Microglia", "Neuron": "Brain Neurons", "Oligodendrocyte": "Brain Oligodendrocytes"}
NEUR = {"Telencephalon projecting neurons", "Telencephalon interneurons", "Di/Mesencephalon neurons"}
def typ(l2):
    if l2 in ("Astrocyte", "Microglia", "Oligodendrocyte"): return l2
    if l2 in NEUR or str(l2).startswith("Cholinergic"): return "Neuron"
    return None
G = pd.read_csv(D / "genes.csv"); C = pd.read_csv(D / "cells.csv"); ct = C.level_2.map(typ).to_numpy(); raw = np.load(D / "raw_counts.npy")
runs = [np.load(f).astype(np.float64) for f in sorted(glob.glob(str(D / "prediction_seed*.npy")))]; Plog = sum(runs) / len(runs)  # cells x genes, log2 scale
# truth
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
ref = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); prot2tx = dict(zip(ref.protein_id_x.str.split(".").str[0], ref.transcript_id.str.split(".").str[0]))
up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot
sym2tx = {}
for s_, t_ in zip(bm[bm.tx.isin(set(G.transcript_id))].symbol, bm[bm.tx.isin(set(G.transcript_id))].tx): sym2tx.setdefault(s_, t_)
pg = pd.read_csv(TV / "sharma2015/singleshot/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+") & (pg.get("Only identified by site") != "+")]
def pg_tx(row):
    for a in str(row["Majority protein IDs"]).split(";"):
        p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return sym2tx.get(str(row["Gene names"]).split(";")[0])
pg["tx"] = pg.apply(pg_tx, axis=1); pg = pg.dropna(subset=["tx"])
T = pd.DataFrame(index=G.transcript_id)
for t, nm in ISO.items():
    L = pg[[f"LFQ intensity {nm} {i}" for i in (1, 2, 3)]].replace(0, np.nan); v = L.mean(1).where(L.notna().sum(1) >= 2)
    T[t] = np.log2(pd.Series(v.to_numpy(), index=pg.tx).groupby(level=0).max()).reindex(G.transcript_id)
import os; GENES = os.environ.get("GENES", "test")  # 8 Dec: test | all (all genes with truth: the label is the same for every cell type, so it carries no cell-type information)
te = ((G.split.eq("test") if GENES == "test" else G.split.ne("__none__")) & T.notna().all(1).to_numpy()).to_numpy(); n = int(te.sum()); typed = pd.notna(ct)
Tc = T[te].sub(T[te].mean(1), axis=0).to_numpy()  # genes x 4
lin = np.maximum(np.exp2(Plog) - 1, 0)
Pt = np.column_stack([np.log2(lin[ct == t][:, te].mean(0) + 1) for t in TYPES]); Ptc = Pt - Pt.mean(1, keepdims=True)
tot = raw.sum(0); Xn = np.log2(raw / np.where(tot > 0, tot, 1) * np.median(tot[tot > 0]) + 1).T  # cells x genes, RIBOmap input
rows = []
# e1
M = np.array([[pearsonr(Ptc[:, i], Tc[:, j])[0] for j in range(4)] for i in range(4)])
fig, ax = plt.subplots(figsize=(2.0, 1.8)); im = ax.imshow(M, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
for i in range(4):
    for j in range(4): ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if abs(M[i, j]) > 0.35 else "black")
ax.set_xticks(range(4), [f"{t}" for t in TYPES], rotation=40, ha="right"); ax.set_yticks(range(4), TYPES)
ax.set_xlabel("Measured proteome (isolated cells)"); ax.set_ylabel("RECIPE prediction"); ax.set_title(f"Cell-type protein differences\n({n} {'test ' if GENES == 'test' else ''}proteins, centred per protein)")
fig.colorbar(im, ax=ax, shrink=0.7, label="Pearson r"); fig.savefig(OUT / "Fig6e1_celltype_matrix.pdf", bbox_inches="tight"); fig.savefig(OUT / "Fig6e1_celltype_matrix.png", dpi=250, bbox_inches="tight"); plt.close(fig)
rows += [{"analysis": "e1 matrix", "row": TYPES[i], "col": TYPES[j], "value": M[i, j]} for i in range(4) for j in range(4)]
# e2
def assign(Y):
    Yc = Y[typed][:, te]; Yc = Yc - Yc.mean(0, keepdims=True); Yc = Yc - Yc.mean(1, keepdims=True); Z = (Tc - Tc.mean(0)) / Tc.std(0)
    S = (Yc / (Yc.std(1, keepdims=True) + 1e-9)) @ Z / Yc.shape[1]; return np.array(TYPES)[S.argmax(1)]
truth_lab = ct[typed]
for name, Y in (("RECIPE", Plog), ("RIBOmap input", Xn)):
    a = assign(Y); acc = float((a == truth_lab).mean()); bal = balanced_accuracy_score(truth_lab, a)
    rows.append({"analysis": "e2 assignment", "row": name, "col": "accuracy", "value": acc}); rows.append({"analysis": "e2 assignment", "row": name, "col": "balanced_accuracy", "value": bal})
    if name == "RECIPE":
        CM = pd.crosstab(pd.Series(truth_lab, name="annotated"), pd.Series(a, name="assigned")).reindex(index=TYPES, columns=TYPES).fillna(0); CMf = CM.div(CM.sum(1), axis=0)
        fig, ax = plt.subplots(figsize=(2.0, 1.8)); im = ax.imshow(CMf.values, cmap="Purples", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4): ax.text(j, i, f"{CMf.values[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if CMf.values[i, j] > 0.5 else "black")
        ax.set_xticks(range(4), TYPES, rotation=40, ha="right"); ax.set_yticks(range(4), TYPES); ax.set_xlabel("Closest measured cell-type proteome"); ax.set_ylabel("Annotated cell type")
        ax.set_title(f"Single cells matched to proteomes\nbalanced accuracy {bal:.2f} (chance 0.25)"); fig.colorbar(im, ax=ax, shrink=0.7, label="Fraction of cells")
        fig.savefig(OUT / "Fig6e2_cell_assignment.pdf", bbox_inches="tight"); fig.savefig(OUT / "Fig6e2_cell_assignment.png", dpi=250, bbox_inches="tight"); plt.close(fig)
        rows += [{"analysis": "e2 confusion (row-normalised)", "row": i, "col": j, "value": CMf.loc[i, j]} for i in TYPES for j in TYPES]
# e3
K = 40; sd = Tc.std(1); top = np.argsort(-sd)[:K]; z = lambda A: (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-9)  # noqa: E731
Zm, Zp = z(Tc[top]), z(Ptc[top]); order = leaves_list(linkage(Zm, "average", metric="correlation")); sym = G.symbol.to_numpy()[te][top]
fig, axs = plt.subplots(1, 2, figsize=(2.6, 4.2), sharey=True)
for ax, Z_, ttl in ((axs[0], Zm, "Measured"), (axs[1], Zp, "RECIPE")):
    im = ax.imshow(Z_[order], aspect="auto", cmap="RdBu_r", vmin=-1.5, vmax=1.5); ax.set_xticks(range(4), [t[:5] for t in TYPES], rotation=60, ha="right"); ax.set_title(ttl)
axs[0].set_yticks(range(K), sym[order], fontsize=4.5, style="italic"); fig.colorbar(im, ax=axs, shrink=0.4, label="Row z-score")
rr = np.array([pearsonr(Zm[i], Zp[i])[0] for i in range(K)]); fig.suptitle(f"{K} {'test ' if GENES == 'test' else ''}proteins with the largest cell-type differences\nper-protein r median {np.median(rr):.2f}", fontsize=6)
fig.savefig(OUT / "Fig6e3_heatmap.pdf", bbox_inches="tight"); fig.savefig(OUT / "Fig6e3_heatmap.png", dpi=250, bbox_inches="tight"); plt.close(fig)
rows.append({"analysis": "e3 heatmap", "row": f"top{K}", "col": "median per-protein r", "value": float(np.median(rr))})
rows.append({"analysis": "e3 heatmap", "row": f"top{K}", "col": "fraction r > 0", "value": float((rr > 0).mean())})
# e4
import umap  # noqa: E402
lab4 = np.where(typed, ct, "Other")
for name, Y in (("RECIPE", Plog), ("RIBOmap input", Xn)):
    pcs = PCA(30, random_state=0).fit_transform(Y - Y.mean(0)); km = KMeans(4, n_init=10, random_state=0).fit_predict(pcs[typed])
    rows.append({"analysis": "e4 k-means ARI (4 types)", "row": name, "col": "ARI", "value": adjusted_rand_score(ct[typed], km)})
    if name == "RECIPE":
        E = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(pcs)
        fig, ax = plt.subplots(figsize=(2.2, 2.0)); ax.scatter(*E[~typed].T, s=0.5, color="#D9D9D9", lw=0, rasterized=True, label="Other")
        for t in TYPES: ax.scatter(*E[ct == t].T, s=0.6, color=COL[t], lw=0, rasterized=True, label=t)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2"); ax.set_title(f"Predicted single-cell proteome\n({len(Y):,} cells, {Y.shape[1]:,} proteins)")
        ax.legend(frameon=False, markerscale=6, fontsize=5, loc="upper left", bbox_to_anchor=(1, 1)); [ax.spines[s].set_visible(False) for s in ("top", "right")]
        fig.savefig(OUT / "Fig6e4_umap.pdf", bbox_inches="tight", dpi=300); fig.savefig(OUT / "Fig6e4_umap.png", dpi=250, bbox_inches="tight"); plt.close(fig)
pd.DataFrame(rows).to_csv(OUT / "Fig6e_brain_extra_stats.csv", index=False)
S = pd.DataFrame(rows); print(S[~S.analysis.str.startswith("e2 confusion")].round(3).to_string(index=False)); print("test genes", n, "| run", D)
