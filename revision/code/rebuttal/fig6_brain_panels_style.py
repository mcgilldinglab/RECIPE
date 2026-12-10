"""9 Dec (user: same style as the original Figure 6a): mouse brain RIBOmap, own-type design (runs r5_own_<T>: cells of type T, label = T's
isolated proteome on training genes, Sharma et al. 2015). Per cell type: RECIPE pseudo-bulk prediction (log2(mean predicted protein + 1),
label scale) vs measured protein log2(LFQ / median + 1) (median over the type's quantified proteins, the label transform), training genes
('Known') and test genes ('Unmeasured'). Drawn exactly as Fig. 6a (fig6_abc_panels.py): 6 x 6 in, GridSpec 4 x 4, scatter #C7B0C4 alpha 0.6,
marginal histograms #BFD2DF, dashed diagonal, seaborn regression line, Pearson r and P. Usage: fig6_brain_panels_style.py OUT_DIR"""
import glob, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
import numpy as np, pandas as pd, seaborn as sns  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402
R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"; RT = R / "revision/server_b/results/tissue_ribomap"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["ps.fonttype"] = 42; mpl.rcParams["font.family"] = "sans-serif"; mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans"]
TYPES = ["Astrocyte", "Microglia", "Neuron", "Oligodendrocyte"]
ISO = {"Astrocyte": "Brain Astrocytes", "Microglia": "Brain Microglia", "Neuron": "Brain Neurons", "Oligodendrocyte": "Brain Oligodendrocytes"}
NEUR = {"Telencephalon projecting neurons", "Telencephalon interneurons", "Di/Mesencephalon neurons"}
typ = lambda l2: l2 if l2 in ("Astrocyte", "Microglia", "Oligodendrocyte") else ("Neuron" if (l2 in NEUR or str(l2).startswith("Cholinergic")) else None)  # noqa: E731
def sci(p):
    if p < 1e-300: return "< 1 × 10$^{-300}$"
    m, e = f"{p:.2e}".split("e"); return f"= {float(m):.2f} × 10$^{{{int(e)}}}$"
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
ref = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); prot2tx = dict(zip(ref.protein_id_x.str.split(".").str[0], ref.transcript_id.str.split(".").str[0]))
up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot
pg = pd.read_csv(TV / "sharma2015/singleshot/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+") & (pg.get("Only identified by site") != "+")]
rows = []
for t in TYPES:
    D = RT / f"r5_own_{t}"; G = pd.read_csv(D / "genes.csv"); C = pd.read_csv(D / "cells.csv"); ct = (C.level_2.map(typ) == t).to_numpy()
    sym2tx = {}
    for s_, t_ in zip(bm[bm.tx.isin(set(G.transcript_id))].symbol, bm[bm.tx.isin(set(G.transcript_id))].tx): sym2tx.setdefault(s_, t_)
    def pg_tx(row):
        for a in str(row["Majority protein IDs"]).split(";"):
            p = up2prot.get(a.split("-")[0])
            if p in prot2tx: return prot2tx[p]
        return sym2tx.get(str(row["Gene names"]).split(";")[0])
    q = pg.copy(); q["tx"] = q.apply(pg_tx, axis=1); q = q.dropna(subset=["tx"])
    L = q[[f"LFQ intensity {ISO[t]} {i}" for i in (1, 2, 3)]].replace(0, np.nan); v = L.mean(1).where(L.notna().sum(1) >= 2)
    lfq = pd.Series(v.to_numpy(), index=q.tx).groupby(level=0).max().reindex(G.transcript_id).to_numpy()
    y_true = np.log2(lfq / np.nanmedian(lfq) + 1)
    P = sum(np.load(f, mmap_mode="r").astype(np.float32) for f in sorted(glob.glob(str(D / "prediction_seed*.npy")))) / len(glob.glob(str(D / "prediction_seed*.npy")))
    pb = np.log2(np.maximum(np.exp2(P[ct]) - 1, 0).mean(0) + 1)
    for name, sp_, ttl in (("known", "train", "Known"), ("unknown", "test", "Unmeasured")):
        idx = np.where(G.split.eq(sp_).to_numpy() & np.isfinite(y_true))[0]; yt, yp = y_true[idx], pb[idx]; r, p = pearsonr(yt, yp)
        fig = plt.figure(figsize=(6, 6)); gs = GridSpec(4, 4)
        ax = fig.add_subplot(gs[1:4, 0:3]); hx = fig.add_subplot(gs[0, 0:3], sharex=ax); hy = fig.add_subplot(gs[1:4, 3], sharey=ax)
        ax.scatter(yt, yp, alpha=0.6, color="#C7B0C4")
        mx = max(yt.max(), yp.max()); ax.plot([0, mx], [0, mx], ls="--", color="black")
        sns.regplot(x=yt, y=yp, scatter=False, color="black", ax=ax)
        ax.set_xlabel(f"Real {t} Protein Abundance", fontsize=12); ax.set_ylabel("Predicted Pseudo-bulk Protein Abundance", fontsize=12)
        ax.text(0.05, 0.9, f"$r$ = {r:.4f}", transform=ax.transAxes, fontsize=10); ax.text(0.05, 0.84, f"$P$ {sci(p)}", transform=ax.transAxes, fontsize=10)
        hx.hist(yt, bins=40, color="#BFD2DF", alpha=0.6); hy.hist(yp, bins=40, orientation="horizontal", color="#BFD2DF", alpha=0.6)
        hy.yaxis.set_visible(False); hx.set_ylabel("Frequency"); hx.xaxis.set_visible(False); hx.set_title(f"Mouse Brain RIBOmap - {t}\n({ttl} Proteins)", fontsize=11)
        fig.savefig(OUT / f"Fig6{'b' if name == 'known' else 'c'}_{name}_{t}.pdf", format="pdf", bbox_inches="tight"); plt.close(fig)
        rows.append({"cell_type": t, "genes": sp_, "n": len(idx), "pearson_r": r, "P": p})
S = pd.DataFrame(rows); S.to_csv(OUT / "Fig6bc_brain_own_stats.csv", index=False); print(S.to_string(index=False))
