"""T18 (28 Nov, user): Figure 2 redrawn in the style and size of the original figure
(deliverables_round2/figures/oldfigure/riboseq_figure2.pdf, 612 x 619 pt), with the revised results. Only the results change.

Layout and style were measured from the original PDF: every axes is placed at the original page coordinates (pt), all text is 7 pt
Arial (Liberation Sans fallback; tick labels of a/f 6.7 pt), panel letters 11 pt bold, math text in the same font, frames 1.5 pt.
The whole figure is one matplotlib canvas, so nothing is rescaled and the font sizes are the same in every panel.
- a/f  'Predicted vs Real Protein Abundance (<cell>)': scatter (purple), regression line (black, as the original: no identity line),
       top histogram green, right histogram blue, 'r = ', 'P < 1x10^-300'. Data: prediction from rKD2 vs measured KD3, all proteins,
       log2(x/median + 1) (same inputs and statistics as fig2_abfg_panels_*.py).
- b/g  'Distribution of Deviations': |Ribo-seq - Real| (purple) vs |Predicted Protein - Real| (blue), no outliers, one-sided Welch
       (Ribo-seq deviation > prediction deviation), bracket with P.
- c/h  'RRHO NC vs KD Concordance (<cell>)': map from rrho_hypermat_oldorient.R (NC end at the origin, as the original), author's
       palette, colour bar, arrows and NC/KD corner labels.
- d/i  GO:MF bars from the <panel>_stats.csv of the GO step (values unchanged), terms in alphabetical order from the bottom, framed axes.
- e/j  Venn of the significant GO terms from <panel>_stats.csv (counts and one-sided hypergeometric P unchanged), areas proportional.
Usage: fig2_oldstyle.py OUT_PDF LIMMA_DIR GO_DIR RRHO_DIR"""
import sys
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
import numpy as np, pandas as pd
from scipy.stats import pearsonr, ttest_ind

OUT, FC, GO, RR = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]); OUT.parent.mkdir(parents=True, exist_ok=True)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
FONT = ["Arial", "Liberation Sans"]
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": FONT, "font.size": 7,
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                     "mathtext.bf": "Liberation Sans:bold", "axes.linewidth": 1.5, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5})
W, H = 612.0, 618.934                       # original page (pt)
INK, GREY = "#231f20", "#404041"
SCAT, HISTX, HISTY = "#C3ABC1", "#A7BDA9", "#A3C0D2"          # sampled from the original
BOX_RIBO, BOX_PRED = "#C4ABC2", "#90BBD0"
GO_REAL, GO_PRED = "#9ABC9C", "#8FB9CD"
VENN_REAL, VENN_PRED, TXT_REAL, TXT_PRED = "#82A880", "#80ABB8", "#458144", "#357CA2"
RRHO_CMAP = LinearSegmentedColormap.from_list("rrho", ["#A9D2E0", "#99BED2", "#C88ABE", "#D384CA"], N=100)   # author's palette
CELL = {"human": "HEK293T", "mouse": "C18"}
DY = {"human": 0.0, "mouse": 307.6}         # vertical offset of the mouse rows in the original (f-j vs a-e)

fig = plt.figure(figsize=(W / 72, H / 72))
ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W); ov.set_ylim(H, 0); ov.axis("off"); ov.set_zorder(10); ov.patch.set_alpha(0)


def ax_at(x0, y0, x1, y1):
    a = fig.add_axes([x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H]); a.patch.set_alpha(0); return a


def txt(x, y, s, **k):
    k.setdefault("va", "top"); k.setdefault("ha", "center"); k.setdefault("color", INK); ov.text(x, y, s, **k)


def sci(p, op="="):
    if p < 1e-300:
        return r"$\mathit{P}$ < 1×10$^{-300}$"
    m, e = f"{p:.2e}".split("e")
    return rf"$\mathit{{P}}$ {op} {float(m):.2f}×10$^{{{int(e)}}}$"


def frame(a, color=INK, lw=1.5):
    for s in a.spines.values():
        s.set_linewidth(lw); s.set_color(color)


rows = []
for sp in ("human", "mouse"):
    dy = DY[sp]
    t = pd.concat([pd.read_csv(FC / f"{sp}_limma_measured.input.csv", index_col=0).KD3,
                   pd.read_csv(FC / f"{sp}_limma_B_fig2.input.csv", index_col=0).KD2.rename("pred"),
                   pd.read_csv(FC / f"{sp}_limma_riboseq.input.csv", index_col=0).rKD2], axis=1).dropna()
    yt, yp, rb = t.KD3.to_numpy(), t.pred.to_numpy(), t.rKD2.to_numpy()
    r, p = pearsonr(yt, yp)
    # ---- a / f: scatter with marginal histograms
    sc = ax_at(29.9, 53.6 + dy, 125.2, 148.2 + dy); hx = ax_at(29.9, 20.8 + dy, 125.2, 48.5 + dy); hy = ax_at(131.1, 53.6 + dy, 159.0, 148.2 + dy)
    sc.scatter(yt, yp, s=6, color=SCAT, alpha=0.7, linewidths=0, rasterized=True)
    k, b0 = np.polyfit(yt, yp, 1); xs = np.array([yt.min(), yt.max()]); sc.plot(xs, k * xs + b0, color=INK, lw=1.4)
    lo = min(yt.min(), yp.min()); hi = max(yt.max(), yp.max()); pad = 0.04 * (hi - lo)
    sc.set_xlim(lo - pad, hi + pad); sc.set_ylim(lo - pad, hi + pad)
    sc.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8)); sc.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    sc.tick_params(labelsize=6.7); sc.text(0.05, 0.96, f"r = {r:.4f}", transform=sc.transAxes, va="top", fontsize=7)
    sc.text(0.05, 0.87, sci(p, "<" if p < 1e-300 else "="), transform=sc.transAxes, va="top", fontsize=6.7)
    hx.hist(yt, bins=40, color=HISTX, edgecolor="#8FA791", linewidth=0.3); hx.set_xlim(sc.get_xlim()); hx.set_xticks([])
    hy.hist(yp, bins=40, orientation="horizontal", color=HISTY, edgecolor="#86A6BA", linewidth=0.3); hy.set_ylim(sc.get_ylim()); hy.set_yticks([])
    hx.tick_params(labelsize=6.7, pad=1); hy.tick_params(labelsize=6.7, pad=1)
    def nice(m):  # largest 1/2/2.5/5 x 10^k not above the maximum count: two ticks (0 and this), as the original (0, 500)
        e = 10 ** np.floor(np.log10(m)); return max(c * e for c in (1, 2, 2.5, 5, 10) if c * e <= m)
    hx.set_yticks([0, nice(hx.get_ylim()[1])]); hy.set_xticks([0, nice(hy.get_xlim()[1])])
    sc.tick_params(pad=1, length=2)
    for a in (sc, hx, hy):
        frame(a)
    txt(83.3, 2.1 + dy, f"Predicted vs Real Protein Abundance\n({CELL[sp]})", linespacing=1.05)
    txt(77.5, 158.6 + dy, "Real Protein Abundance"); txt(10.6, 100.9 + dy, "Predicted Protein Abundance", rotation=90, va="center")
    # ---- b / g: absolute deviations, one-sided Welch
    dr, dp = np.abs(rb - yt), np.abs(yp - yt)
    tt, pv = ttest_ind(dr, dp, alternative="greater", equal_var=False)
    bx = ax_at(202.9, 22.0 + dy, 378.0, 149.4 + dy)
    bp = bx.boxplot([dr, dp], patch_artist=True, widths=0.27, showfliers=False,
                    medianprops=dict(color=INK, linewidth=1.0), whiskerprops=dict(color=INK, linewidth=1.0),
                    capprops=dict(color=INK, linewidth=1.0), boxprops=dict(linewidth=0))
    for patch, c in zip(bp["boxes"], (BOX_RIBO, BOX_PRED)):
        patch.set_facecolor(c)
    wtop = max(w.get_ydata().max() for w in bp["whiskers"])
    yb = wtop * 1.035; bx.plot([1, 1, 2, 2], [yb - 0.03 * wtop, yb, yb, yb - 0.03 * wtop], color=INK, lw=1.0)
    bx.text(1.5, yb * 1.012, sci(pv, "<" if pv < 1e-300 else "=") if pv < 0.05 else "NA", ha="center", va="bottom", fontsize=7)
    bx.set_ylim(-0.02 * wtop, wtop * 1.16); bx.set_xlim(0.5, 2.5)
    bx.set_xticks([1, 2], ["|Ribo-seq - Real|", "|Predicted Protein - Real|"]); bx.tick_params(axis="x", pad=6)
    bx.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2.5, 5, 10])); frame(bx)
    txt(290.4, 1.3 + dy, "Distribution of Deviations"); txt(182.5, 85.4 + dy, "Deviation from Real Protein Abundance", rotation=90, va="center")
    # ---- c / h: RRHO, NC at the origin
    h = pd.read_csv(RR / f"{sp}_rrho_hypermat_NCorigin.csv").to_numpy()
    im_ax = ax_at(422.0, 20.1 + dy, 562.4, 148.9 + dy); cax = ax_at(567.7, 19.6 + dy, 583.0, 148.7 + dy)
    im = im_ax.imshow(h.T, origin="lower", cmap=RRHO_CMAP, interpolation="bilinear", aspect="auto", extent=(0, 1, 0, 1), vmin=0, vmax=h.max())
    im_ax.set_xticks([0, 1], ["NC", "KD"]); im_ax.set_yticks([0, 1], ["NC", "KD"]); frame(im_ax, lw=0.5)
    cb = fig.colorbar(im, cax=cax); cb.outline.set_linewidth(0.5); cb.ax.tick_params(labelsize=7, width=0.8, length=2.5)
    cb.ax.yaxis.set_major_locator(MaxNLocator(nbins=8, integer=True, steps=[1, 2, 5, 10]))
    ov.annotate("", xy=(540.0, 154.4 + dy), xytext=(446.1, 154.4 + dy), arrowprops=dict(arrowstyle="-|>", lw=0.75, color="black", mutation_scale=5))
    ov.annotate("", xy=(415.0, 38.0 + dy), xytext=(415.0, 131.9 + dy), arrowprops=dict(arrowstyle="-|>", lw=0.75, color="black", mutation_scale=5))
    txt(492.2, 1.3 + dy, f"RRHO NC vs KD Concordance ({CELL[sp]})"); txt(492.9, 158.0 + dy, "Real Protein Abundance")
    txt(401.5, 84.2 + dy, "Predicted Protein Abundance", rotation=90, va="center")
    # ---- d / i: GO:MF bars (terms alphabetical from the bottom, as the original)
    pd_, pe = ("d", "e") if sp == "human" else ("i", "j")
    bar = pd.read_csv(GO / f"{pd_}_stats.csv").fillna({"real_neg_log10_padj": 0, "predicted_neg_log10_padj": 0})
    bar = bar.assign(key=bar.term_name.str.lower()).sort_values("key").reset_index(drop=True)
    gy0, gy1 = (194.9, 285.3) if sp == "human" else (194.9 + dy, 286.8 + dy)
    gl = ax_at(148.6, gy0, 257.4, gy1); gr = ax_at(265.2, gy0, 373.8, gy1); y = np.arange(len(bar))
    gl.barh(y, bar.real_neg_log10_padj.clip(lower=0), color=GO_REAL, height=0.8); gl.invert_xaxis(); gl.set_yticks(y, bar.term_name)
    gr.barh(y, bar.predicted_neg_log10_padj.clip(lower=0), color=GO_PRED, height=0.8); gr.set_yticks(y, [""] * len(y)); gr.tick_params(axis="y", length=0)
    for a in (gl, gr):
        a.set_ylim(-0.6, len(bar) - 0.4); frame(a, GREY); a.tick_params(colors=GREY, labelcolor=GREY, labelsize=7)
        a.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True, steps=[1, 2, 5, 10])); a.set_xlabel(r"-log$_{10}$ ($\mathit{P}_{adj}$)", labelpad=1)
    txt(203.0, gy0 - 24.7, "GO Terms Enriched in\nReal Downregulated Proteins", linespacing=1.05)
    txt(319.5, gy0 - 24.7, "GO Terms Enriched in\nPredicted Downregulated Proteins", linespacing=1.05)
    # ---- e / j: Venn of significant GO terms, areas proportional
    v = pd.read_csv(GO / f"{pe}_stats.csv").iloc[0]
    nA, nB, x = int(v.real_terms), int(v.predicted_terms), int(v.shared)
    kr = 52.0 / np.sqrt(max(nA, nB)); ra, rb_ = kr * np.sqrt(nA), kr * np.sqrt(nB); target = np.pi * kr ** 2 * x

    def lens(d):
        if d >= ra + rb_: return 0.0
        if d <= abs(ra - rb_): return np.pi * min(ra, rb_) ** 2
        a1 = ra ** 2 * np.arccos((d ** 2 + ra ** 2 - rb_ ** 2) / (2 * d * ra)); a2 = rb_ ** 2 * np.arccos((d ** 2 + rb_ ** 2 - ra ** 2) / (2 * d * rb_))
        return a1 + a2 - 0.5 * np.sqrt(max((-d + ra + rb_) * (d + ra - rb_) * (d - ra + rb_) * (d + ra + rb_), 0))
    lo_, hi_ = abs(ra - rb_), ra + rb_
    for _ in range(100):
        mid = (lo_ + hi_) / 2; lo_, hi_ = (mid, hi_) if lens(mid) > target else (lo_, mid)
    d = (lo_ + hi_) / 2; cy = 243.5 if sp == "human" else 556.0   # circle centres of the original e / j
    cxa = 493.0 - (ra + d + rb_) / 2 + ra; cxb = cxa + d
    ov.add_patch(Circle((cxa, cy), ra, color=VENN_REAL, alpha=0.5, lw=0)); ov.add_patch(Circle((cxb, cy), rb_, color=VENN_PRED, alpha=0.45, lw=0))
    for xx, s in (((cxa - ra + cxb - rb_) / 2, nA - x), ((cxb - rb_ + cxa + ra) / 2, x), ((cxa + ra + cxb + rb_) / 2, nB - x)):
        txt(xx, cy, str(s), va="center", fontweight="bold")
    txt(491.0, 171.4 + dy, "Gene Ontology enrichment analysis")
    txt(404.7, 190.4 + dy, "Real GO terms", ha="left", color=TXT_REAL); txt(587.0, 291.2 + dy, "Predicted GO terms", ha="right", color=TXT_PRED)
    txt(590.0, 192.7 + dy, sci(float(v.hypergeom_P_one_sided)), ha="right")
    rows.append({"species": sp, "n": len(t), "pearson_r": r, "pearson_P": p, "median_absdiff_riboseq": np.median(dr), "median_absdiff_recipe": np.median(dp),
                 "welch_t": tt, "welch_P_one_sided": pv, "rrho_max": float(h.max()), "go_terms_real": nA, "go_terms_predicted": nB, "go_shared": x,
                 "venn_P": float(v.hypergeom_P_one_sided), "go_bar_terms": len(bar)})
for l, (x0, y0) in zip("abcdefghij", [(9.0, -2.0), (179.7, -2.0), (399.0, -2.0), (8.7, 168.1), (399.0, 168.1),
                                       (10.1, 306.9), (179.7, 306.9), (398.7, 306.9), (10.6, 475.3), (400.7, 475.3)]):
    txt(x0, y0 + 1.8, l, ha="left", fontsize=11, fontweight="bold")
fig.savefig(OUT, format="pdf"); fig.savefig(OUT.with_suffix(".png"), dpi=200)
S = pd.DataFrame(rows); S.to_csv(OUT.with_name(OUT.stem + "_stats.csv"), index=False); print(S.to_string(index=False))
