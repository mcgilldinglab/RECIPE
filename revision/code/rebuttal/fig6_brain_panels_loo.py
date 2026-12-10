"""8 Dec (user: higher-ceiling proteome for Fig. 6b/c). RIBOmap mouse brain, RECIPE trained with LEAVE-ONE-CELL-TYPE-OUT labels: for cell type
t, the training label is the mean (geometric) of the acutely isolated proteomes of the OTHER three cell types (Sharma et al. 2015); the
proteome of t itself is never used. Runs results/tissue_ribomap/s0_p42brain_r4_loo_<t> (code/tissue/brain_ribomap_recipe.py LABEL=loo_<t>).
  b: training genes ("known": protein measured in the other cell types) - RECIPE (mean over cells of type t) vs measured protein of t;
  c: test genes ("unknown": never a label) - same.
Ceiling in the CSV: the label itself (other-3 mean) used as the predictor. Env DIRPAT selects the runs (r5_loo_{t} or r5_own_{t}). Usage: fig6_brain_panels_loo.py OUT_DIR"""
import glob, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402

R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"; SB = R / "revision/server_b"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
import os; DIRPAT = os.environ.get("DIRPAT", "r5_loo_{t}")  # 9 Dec: r5_loo_{t} (leave-one-type-out) | r5_own_{t} (own-type label, part of the proteins held out)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 7})
TYPES = ["Astrocyte", "Microglia", "Neuron", "Oligodendrocyte"]
PL = {"Astrocyte": "astrocytes", "Microglia": "microglia", "Neuron": "neurons", "Oligodendrocyte": "oligodendrocytes"}
ISO = {"Astrocyte": "Brain Astrocytes", "Microglia": "Brain Microglia", "Neuron": "Brain Neurons", "Oligodendrocyte": "Brain Oligodendrocytes"}
NEUR = {"Telencephalon projecting neurons", "Telencephalon interneurons", "Di/Mesencephalon neurons"}
def typ(l2):
    if l2 in ("Astrocyte", "Microglia", "Oligodendrocyte"): return l2
    if l2 in NEUR or str(l2).startswith("Cholinergic"): return "Neuron"
    return None
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
ref = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); prot2tx = dict(zip(ref.protein_id_x.str.split(".").str[0], ref.transcript_id.str.split(".").str[0]))
up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot
pg = pd.read_csv(TV / "sharma2015/singleshot/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+") & (pg.get("Only identified by site") != "+")]
sym2tx_all = {}
for s_, t_ in zip(bm[bm.tx.isin(set(ref.transcript_id.str.split(".").str[0]))].symbol, bm[bm.tx.isin(set(ref.transcript_id.str.split(".").str[0]))].tx): sym2tx_all.setdefault(s_, t_)
def pg_tx(row):
    for a in str(row["Majority protein IDs"]).split(";"):
        p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return sym2tx_all.get(str(row["Gene names"]).split(";")[0])
pg["tx"] = pg.apply(pg_tx, axis=1); pg = pg.dropna(subset=["tx"])
TRUTH = {}
for t, nm in ISO.items():
    L = pg[[f"LFQ intensity {nm} {i}" for i in (1, 2, 3)]].replace(0, np.nan); v = L.mean(1).where(L.notna().sum(1) >= 2)
    TRUTH[t] = np.log2(pd.Series(v.to_numpy(), index=pg.tx).groupby(level=0).max())
rows, panels = [], {}
for t in TYPES:
    D = SB / "results/tissue_ribomap" / DIRPAT.format(t=t); G = pd.read_csv(D / "genes.csv"); C = pd.read_csv(D / "cells.csv"); ct = C.level_2.map(typ).to_numpy()
    runs = []
    for f in sorted(glob.glob(str(D / "prediction_seed*.npy"))):
        P = np.maximum(np.exp2(np.load(f).astype(np.float64)) - 1, 0).T; runs.append(np.log2(P[:, ct == t].mean(1) + 1))  # 9 Dec: label scale log2(mean + 1) >= 0
    pred = pd.Series(sum(runs) / len(runs), index=G.transcript_id); y_t = TRUTH[t].reindex(G.transcript_id)
    for sp_ in ("train", "test"):
        mm = G.split.eq(sp_).to_numpy() & y_t.notna().to_numpy(); x, y = y_t[mm].to_numpy(), pred[mm].to_numpy(); r, p = pearsonr(x, y)
        ceil = pearsonr(x, G.label.to_numpy()[mm])[0]; panels[(sp_, t)] = (x, y, r, p, int(mm.sum()))
        rows.append({"genes": sp_, "cell_type": t, "n_genes": int(mm.sum()), "r_RECIPE": r, "P_RECIPE": p, "r_label_as_predictor (ceiling)": ceil,
                     "n_runs": len(runs)})
def pad(a):
    lo, hi = float(np.min(a)), float(np.max(a)); d = 0.04 * (hi - lo); return lo - d, hi + d
for panel, sp_, lab in (("b", "train", "Training genes"), ("c", "test", "Test genes (unmeasured)")):
    for t in TYPES:
        x, y, r, p, nn = panels[(sp_, t)]; xa = np.r_[panels[("train", t)][0], panels[("test", t)][0]]; ya = np.r_[panels[("train", t)][1], panels[("test", t)][1]]
        fig = plt.figure(figsize=(1.9, 2.0)); ax = fig.add_axes([0.24, 0.25, 0.72, 0.56])
        ax.scatter(x, y, s=4 if nn > 300 else 6, color="#C7B0C4", lw=0.2, edgecolor="#8E6F8B", alpha=0.6 if nn > 300 else 0.85)
        k_, b_ = np.polyfit(x, y, 1); xs = np.linspace(*pad(xa), 10); ax.plot(xs, k_ * xs + b_, color="#5A3D57", lw=0.8); ax.set_xlim(pad(xa)); ax.set_ylim(pad(ya))
        ax.set_xlabel(f"Measured protein abundance\n(isolated {PL[t]}, log$_2$ LFQ)", fontsize=6); ax.set_ylabel("RECIPE predicted protein\nlog$_2$(x / median + 1)", fontsize=6)
        ps_ = f"{p:.1e}".split("e"); ax.set_title(f"{t}\n{lab} (n = {nn})\n$r$ = {r:.2f}, $P$ = {float(ps_[0]):.1f} × 10$^{{{int(ps_[1])}}}$", fontsize=6)
        ax.tick_params(labelsize=5.5); ax.spines[["top", "right"]].set_visible(False)
        stem = f"Fig6{panel}_{'known' if sp_ == 'train' else 'unknown'}_{t}"; fig.savefig(OUT / f"{stem}.pdf"); fig.savefig(OUT / f"{stem}.png", dpi=250); plt.close(fig)
S = pd.DataFrame(rows); S.to_csv(OUT / "Fig6bc_brain_stats.csv", index=False); print(S.round(3).to_string(index=False))
