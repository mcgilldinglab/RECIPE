"""8 Dec (user: spatial maps). RIBOmap mouse brain section (Zeng et al. 2023, rep1; coordinates tissue_spatial_RIBOmap_rep1.csv, Zenodo
8041114, md5 f8cf4725dc9855ffec76a452492ca905). Cells of the RECIPE run (RUN_DIR) coloured by predicted protein; all rep1 cells drawn as
the grey tissue outline. f1: annotated cell types. f2: for each of the four cell types, the protein with the most cell-type-specific
MEASURED abundance (isolated-cell proteome, Sharma 2015; protein centred over the 4 types, highest value of that type; test genes
preferred when one is within 0.5 log2 of the best), predicted protein (top) and RIBOmap translation input (bottom).
Usage: fig6_brain_spatial.py RUN_DIR OUT_DIR"""
import glob, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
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
SP = pd.read_csv(TV / "ribomap_spatial/tissue_spatial_RIBOmap_rep1.csv", skiprows=[1]).set_index("NAME")
G = pd.read_csv(D / "genes.csv"); C = pd.read_csv(D / "cells.csv"); xy = SP.loc[C.cell, ["X", "Y"]].to_numpy(float); ct = C.level_2.map(typ).to_numpy()
runs = [np.load(f).astype(np.float32) for f in sorted(glob.glob(str(D / "prediction_seed*.npy")))]; P = sum(runs) / len(runs)
raw = np.load(D / "raw_counts.npy"); tot = raw.sum(0); X = np.log2(raw / np.where(tot > 0, tot, 1) * np.median(tot[tot > 0]) + 1).T
# measured cell-type specificity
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
ok = T.notna().all(1).to_numpy(); Tc = T.sub(T.mean(1), axis=0)
pick = {}
for t in TYPES:
    det = (raw[:, ct == t] > 0).mean(1) >= 0.3  # 8 Dec: detected in >= 30% of the cells of the type (otherwise the map is flat)
    s = Tc[t].where(ok & det); best = s.max(); cand = s[(s >= best - 0.5) & G.split.eq("test").to_numpy()]
    tx = cand.idxmax() if len(cand) else s.idxmax(); pick[t] = int(np.where(G.transcript_id == tx)[0][0])
order = np.argsort(np.random.default_rng(0).random(len(C)))
def base(ax):
    ax.scatter(SP.X, SP.Y, s=0.05, color="#EDEDED", lw=0, rasterized=True); ax.set_aspect("equal"); ax.axis("off")
fig, ax = plt.subplots(figsize=(2.4, 1.6)); base(ax)
ax.scatter(*xy[pd.isna(ct)].T, s=0.12, color="#BDBDBD", lw=0, rasterized=True, label="Other")
for t in TYPES: ax.scatter(*xy[ct == t].T, s=0.15, color=COL[t], lw=0, rasterized=True, label=t)
ax.legend(frameon=False, markerscale=5, fontsize=5, loc="center left", bbox_to_anchor=(1, 0.5)); ax.set_title(f"RIBOmap mouse brain section ({len(C):,} cells)")
fig.savefig(OUT / "Fig6f1_spatial_celltypes.pdf", bbox_inches="tight", dpi=400); fig.savefig(OUT / "Fig6f1_spatial_celltypes.png", bbox_inches="tight", dpi=300); plt.close(fig)
fig, axs = plt.subplots(2, 4, figsize=(7.2, 2.9)); rows = []
for j, t in enumerate(TYPES):
    g = pick[t]; sym = G.symbol[g]; spl = G.split[g]
    for i, (M, lab) in enumerate(((P, "RECIPE predicted protein"), (X, "RIBOmap translation (input)"))):
        v = M[:, g].astype(float); lo, hi = np.percentile(v, [2, 98]); ax = axs[i, j]; base(ax)
        sc = ax.scatter(*xy[order].T, c=np.clip(v[order], lo, hi), s=0.5, cmap="magma_r" if i == 0 else "Greys", lw=0, rasterized=True, vmin=lo, vmax=hi)
        ax.set_title((f"$\\it{{{sym}}}$ · {t.lower()} · {spl} gene\n" if i == 0 else "") + lab, fontsize=6)
        cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.01); cb.ax.tick_params(labelsize=4.5)
        mean_by = {u: float(v[ct == u].mean()) for u in TYPES}; rows.append({"protein": sym, "split": spl, "enriched_in": t, "source": lab, **{f"mean_{u}": mean_by[u] for u in TYPES},
                                                                               "measured_centred": float(Tc[t].iloc[g]), "top_type": max(mean_by, key=mean_by.get)})
fig.savefig(OUT / "Fig6f2_spatial_proteins.pdf", bbox_inches="tight", dpi=400); fig.savefig(OUT / "Fig6f2_spatial_proteins.png", bbox_inches="tight", dpi=300); plt.close(fig)
S = pd.DataFrame(rows); S.to_csv(OUT / "Fig6f_spatial_stats.csv", index=False); print(S.round(2).to_string(index=False))
