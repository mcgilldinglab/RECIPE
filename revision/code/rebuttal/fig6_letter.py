"""10 Dec 2026 (user: Figure 6 on US Letter, height free, Arial 7 pt, scatter colours of the original Fig. 6a; add a spatial map with the
four predicted cell types in colour and all other cells grey). One matplotlib page, every panel drawn at its final size (no scaling).
  a  HEK293T scRibo-seq: pseudo-bulk prediction vs bulk proteome, all / unmeasured genes (split 6, stage-2 seed 15; fig6_abc_panels.py)
  b  RIBOmap mouse brain section (rep1, all cells): astrocytes, microglia, neurons, oligodendrocytes in colour, other cells grey
  c  RIBOmap brain, own-type design, unmeasured (test) proteins per cell type (fig6_brain_panels_style.py; mean of seeds 0/8/15)
  d  scRNA-seq (nanoSPINS) within condition, e cross condition: gene-level split 6, mean of seeds 0/8/15, one point per cell x protein
Scatter style of the original 6a (2504...大图mask.ipynb c59/c61): points #C7B0C4 alpha 0.6, marginal histograms #BFD2DF alpha 0.6 (40 bins),
dashed y = x, seaborn regression line with 95% band, 'Correlation' and P text. Usage: fig6_letter.py OUT_PDF [HEIGHT_IN]"""
import glob, os, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np, pandas as pd, seaborn as sns  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402

R = Path("/lustre10/scratch/luyingsu/recipe"); SB = R / "revision/server_b"; TV = R / "public/tissue_validation"; A = R / "from_A_round2/proj"
OUT = Path(sys.argv[1]); H = float(sys.argv[2]) if len(sys.argv) > 2 else 8.6
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
FS = 7
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"],
                     "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2, "axes.titlepad": 3})
SC, HC = "#C7B0C4", "#BFD2DF"
TYPES = ["Astrocyte", "Microglia", "Neuron", "Oligodendrocyte"]
TCOL = {"Astrocyte": "#3F7FB5", "Microglia": "#E3A33B", "Neuron": "#C26FA4", "Oligodendrocyte": "#2E9C7A"}  # muted Okabe-Ito hues
NEUR = {"Telencephalon projecting neurons", "Telencephalon interneurons", "Di/Mesencephalon neurons"}
typ = lambda l2: l2 if l2 in ("Astrocyte", "Microglia", "Oligodendrocyte") else ("Neuron" if (l2 in NEUR or str(l2).startswith("Cholinergic")) else None)  # noqa: E731


def ptex(p):
    if p < 1e-300: return "$P$ < 1 × 10$^{-300}$"
    m, e = f"{p:.2e}".split("e"); return f"$P$ = {float(m):.2f} × 10$^{{{int(e)}}}$"


def marginal(fig, rect, x, y, xlabel, ylabel, title=None, color=SC, diag_from_zero=True, headroom=0.0):
    """Exactly the original 6a layout (6 x 6 in figure, GridSpec(4, 4), default spacing 0.2, scatter s = 36, regplot, 40-bin histograms),
    shrunk uniformly: rect = (x0, y0, G) in inches, G = side of the square 4 x 4 grid (original 4.65 in); text stays 7 pt."""
    x0, y0, G = rect; k = G / 4.65
    g = GridSpec(4, 4, figure=fig, left=x0 / W, right=(x0 + G) / W, bottom=y0 / H, top=(y0 + G) / H, wspace=0.2, hspace=0.2)
    ax = fig.add_subplot(g[1:4, 0:3]); hx = fig.add_subplot(g[0, 0:3], sharex=ax); hy = fig.add_subplot(g[1:4, 3], sharey=ax)
    ax.scatter(x, y, s=36 * k * k, alpha=0.6, color=color, lw=0, rasterized=True)
    lo = 0 if diag_from_zero else min(x.min(), y.min()); mx = max(x.max(), y.max())
    ax.plot([lo, mx], [lo, mx], ls="--", color="black", lw=max(1.5 * k, 0.6))
    sns.regplot(x=x, y=y, scatter=False, color="black", ax=ax, line_kws={"lw": max(1.5 * k, 0.8)}, seed=0)
    r, p = pearsonr(x, y)
    ax.text(0.05, 0.96, f"Correlation: {r:.4f}\n{ptex(p)}", transform=ax.transAxes, va="top", linespacing=1.35)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    hx.hist(x, bins=40, color=HC, alpha=0.6); hy.hist(y, bins=40, orientation="horizontal", color=HC, alpha=0.6)
    hy.yaxis.set_visible(False); hx.set_ylabel("Frequency"); hx.xaxis.set_visible(False)
    hx.yaxis.set_major_locator(MaxNLocator(2)); hy.xaxis.set_major_locator(MaxNLocator(2))
    if headroom: y0_, y1_ = ax.get_ylim(); ax.set_ylim(y0_, y1_ + headroom * (y1_ - y0_))  # space for the r / P text
    if title: hx.set_title(title, linespacing=1.15)
    return r, p, len(x)


stats = []
# ---------- a: HEK293T (fig6_abc_panels.py, split 6, stage-2 seed 15)
meta = pd.read_csv(A / "brforepridictmeta_dataall.csv", index_col=0); meta = meta[~meta.index.duplicated()]
expn = pd.read_csv(A / "data/sc11619genes422cell_normalized.csv", index_col=0).fillna(0).T; genes = expn.columns.str.split(".").str[0]
P = pd.read_csv(SB / os.environ.get("FIG6A_PRED", "results/confirm_new_splits_r4L1/s6/single_cell_v2/prediction_condition_seed15.csv"), index_col=0); P.columns = P.columns.str.split(".").str[0]  # 12 Dec: FIG6A_PRED (k sensitivity)
P = P.loc[:, ~P.columns.duplicated()].reindex(index=expn.index, columns=genes).fillna(0); rich = (meta.reindex(P.index).fraction == "Rich").to_numpy()
cds = pd.read_csv(R / "RECIPE/data/pausing/cds_annotations.csv"); cds["tx"] = cds.transcript_id_x.astype(str).str.split(".").str[0]
nc3 = cds.drop_duplicates("tx").set_index("tx").NC3.reindex(genes).fillna(0); y_bulk = np.log2(nc3 / np.median(pd.read_csv(R / "RECIPE/data/bulk/human_reference.csv").NC3) + 1).to_numpy()
valid = np.where(nc3.values != 0)[0]
sp6 = pd.read_csv(SB / "results/sc_unified_split/single_cell_split_rs6.csv").sort_values("node_index")
assert (sp6.transcript_id.astype(str).str.split(".").str[0].to_numpy() == np.asarray(genes)).all(); te = np.where(sp6.split.to_numpy() == "test")[0]
pb = P[rich].mean(0).to_numpy()
# ---------- c: brain own-type, test genes
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
ref = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); prot2tx = dict(zip(ref.protein_id_x.str.split(".").str[0], ref.transcript_id.str.split(".").str[0]))
up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot
pg = pd.read_csv(TV / "sharma2015/singleshot/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+") & (pg.get("Only identified by site") != "+")]
ISO = {"Astrocyte": "Brain Astrocytes", "Microglia": "Brain Microglia", "Neuron": "Brain Neurons", "Oligodendrocyte": "Brain Oligodendrocytes"}
BR = {}
for t in TYPES:
    D = SB / f"results/tissue_ribomap/r5_own_{t}"; G = pd.read_csv(D / "genes.csv"); C = pd.read_csv(D / "cells.csv"); ct = (C.level_2.map(typ) == t).to_numpy()
    sym2tx = {}
    for s_, t_ in zip(bm[bm.tx.isin(set(G.transcript_id))].symbol, bm[bm.tx.isin(set(G.transcript_id))].tx): sym2tx.setdefault(s_, t_)
    def pg_tx(row):
        for a in str(row["Majority protein IDs"]).split(";"):
            p = up2prot.get(a.split("-")[0])
            if p in prot2tx: return prot2tx[p]
        return sym2tx.get(str(row["Gene names"]).split(";")[0])
    q = pg.copy(); q["tx"] = q.apply(pg_tx, axis=1); q = q.dropna(subset=["tx"])
    L = q[[f"LFQ intensity {ISO[t]} {i}" for i in (1, 2, 3)]].replace(0, np.nan); v = L.mean(1).where(L.notna().sum(1) >= 2)
    lfq = pd.Series(v.to_numpy(), index=q.tx).groupby(level=0).max().reindex(G.transcript_id).to_numpy(); y_true = np.log2(lfq / np.nanmedian(lfq) + 1)
    fs = sorted(glob.glob(str(D / "prediction_seed*.npy"))); Pb = sum(np.load(f, mmap_mode="r").astype(np.float32) for f in fs) / len(fs)
    pbb = np.log2(np.maximum(np.exp2(Pb[ct]) - 1, 0).mean(0) + 1); idx = np.where(G.split.eq("test").to_numpy() & np.isfinite(y_true))[0]
    BR[t] = (y_true[idx], pbb[idx]); print(t, "seeds", [Path(f).stem for f in fs], flush=True)
# ---------- d/e: scRNA-seq split 6, seeds 0/8/15
IN = SB / "results/scrna_genesplit/split_s6/fig6de_pairs"; SEEDS = (0, 8, 15)
def scr(sc):
    T = [pd.read_csv(IN / f"seed{t}/seed{t}_{sc}_all.csv") for t in SEEDS]; assert all(np.allclose(t.real, T[0].real) for t in T)
    return T[0].real.to_numpy(float), np.mean([t.pred.to_numpy(float) for t in T], 0)
# ---------- b: spatial
SP = pd.read_csv(TV / "ribomap_spatial/tissue_spatial_RIBOmap_rep1.csv", skiprows=[1]); SP["t"] = SP.level_2.map(typ)

# ================= page (inches; every 4 x 4 grid square, as the original 6a)
W = 7.5; Gc = 1.30; Ga = Gc                     # grid side: row 1 (a), rows 2-3 (c, d, e)
ROW1 = 0.12 + 0.30 + Ga + 0.40; ROWc = 0.30 + Gc + 0.50; H = ROW1 + 2 * ROWc + 0.20
mpl.rcParams["lines.linewidth"] = 1.0
fig = plt.figure(figsize=(W, H)); LET = []
y1 = H - 0.12 - 0.30 - Ga                        # bottom of row-1 grids
for k_, (idx, nm) in enumerate(((valid, "All"), (te, "Unmeasured"))):
    x0 = 0.58 + k_ * (Gc + 0.56)
    st = marginal(fig, (x0, y1, Ga), y_bulk[idx], pb[idx], "Real Bulk Protein Abundance", "Predicted Pseudo-bulk\nProtein Abundance",
                  f"HEK293T Single-cell Ribo-seq\n(Control Group - {nm})", headroom=0.3); stats.append(("a", f"HEK293T {nm}", *st))
LET += [("a", 0.05, H - 0.12)]
bx0 = 0.58 + 2 * (Gc + 0.56) - 0.35; axb = fig.add_axes([bx0 / W, (y1 - 0.30) / H, 2.25 / W, (Ga + 0.45) / H])  # b = two scatter slots
axb.set_aspect("equal"); axb.axis("off")
o = SP[SP.t.isna()]; axb.scatter(o.X, o.Y, s=0.08, color="#D3D3D3", lw=0, rasterized=True)
for t in ("Neuron", "Oligodendrocyte", "Astrocyte", "Microglia"):  # abundant types first, rare types on top
    d = SP[SP.t == t]; axb.scatter(d.X, d.Y, s={"Neuron": 0.12, "Oligodendrocyte": 0.2, "Astrocyte": 0.3, "Microglia": 0.5}[t], color=TCOL[t], lw=0, rasterized=True)
from matplotlib.lines import Line2D  # noqa: E402
hs = [Line2D([], [], ls="", marker="o", ms=3.5, color=TCOL[t], label=t) for t in TYPES] + [Line2D([], [], ls="", marker="o", ms=3.5, color="#D3D3D3", label="Other cells")]
axb.legend(handles=hs, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), ncol=1, handletextpad=0.1, labelspacing=0.5)
axb.set_title(f"Mouse Brain RIBOmap section\n({len(SP):,} cells)", linespacing=1.15); LET += [("b", bx0, H - 0.12)]
yc = y1 - 0.40 - 0.15 - 0.30 - Gc               # bottom of row-2 grids
for k_, t in enumerate(TYPES):
    st = marginal(fig, (0.58 + k_ * (Gc + 0.56), yc, Gc), *BR[t], f"Real {t}\nProtein Abundance", "Predicted protein\nabundance",
                  f"RIBOmap {t}\n(Unmeasured Proteins)", color=TCOL[t], headroom=0.3); stats.append(("c", t, *st))
LET += [("c", 0.05, yc + Gc + 0.30)]
yd = yc - 0.50 - 0.15 - 0.30 - Gc
for k_, (sc, src, tgt, ttl) in enumerate((("svec_on_svec_test", "SVEC", "SVEC", "within"), ("c10_on_c10_test", "C10", "C10", "within"),
                                          ("svec_model_on_c10_test", "SVEC", "C10", "cross"), ("c10_model_on_svec_test", "C10", "SVEC", "cross"))):
    x, y = scr(sc)
    st = marginal(fig, (0.58 + k_ * (Gc + 0.56), yd, Gc), x, y, f"Real protein expression\nof {tgt} cells", f"Predicted protein\n({src} model)",
                  f"scRNA-seq (nanoSPINS)\n{src} model → {tgt} cells", diag_from_zero=False, headroom=0.3); stats.append(("d" if ttl == "within" else "e", f"{src}->{tgt}", *st))
LET += [("d", 0.05, yd + Gc + 0.30), ("e", 0.58 + 2 * (Gc + 0.56) - 0.50, yd + Gc + 0.30)]
for c_, xx, yy in LET: fig.text(xx / W, yy / H, c_, fontsize=FS, fontweight="bold", va="top")
fig.savefig(OUT, dpi=600); fig.savefig(str(OUT).replace(".pdf", "_preview.png"), dpi=200)
S = pd.DataFrame(stats, columns=["panel", "item", "pearson_r", "P", "n"]); S.to_csv(str(OUT).replace(".pdf", "_stats.csv"), index=False); print(S.to_string(index=False))
