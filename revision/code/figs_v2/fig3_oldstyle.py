"""T18 (28 Nov, user): Figure 3 (held-out / unknown proteins, Module A) redrawn in the style and size of the original figure
(deliverables_round2/figures/oldfigure/riboseq_figure3.pdf, 612 x 616 pt), with the revised results. Only the results change.
Same approach as fig2_oldstyle.py (one matplotlib canvas, every axes at the original page coordinates, 7 pt Arial / Liberation Sans,
11 pt bold letters, math text in the same font); geometry, frame width (0.8 pt), label colours and Venn sizes measured from the original Fig. 3.
- a/f  'Predicted vs Real Protein Abundance (<cell>)': independent test proteins of the Module A run (predictions.csv, split == test), KD:
       y_true_KD vs recipe_KD; scatter, regression line, top histogram green, right histogram blue; Pearson r (two-sided P).
- b/g  'Distribution of Deviations': |ribo_raw_KD - y_true_KD| vs |recipe_KD - y_true_KD| on the same proteins, one-sided Welch.
- c/h  RRHO from rrho_hypermat_oldorient.R (model tag A_fig3; NC end at the origin), author's palette, colour bar, arrows.
- d/i  GO:MF bars from <panel>_stats.csv of the GO step (unchanged values), terms alphabetical from the bottom.
- e/j  Venn of the significant GO terms from <panel>_stats.csv, areas proportional.
Usage: fig3_oldstyle.py OUT_PDF PRED_HUMAN_CSV PRED_MOUSE_CSV GO_DIR RRHO_DIR"""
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

OUT, PRED, GO, RR = Path(sys.argv[1]), {"human": Path(sys.argv[2]), "mouse": Path(sys.argv[3])}, Path(sys.argv[4]), Path(sys.argv[5])
OUT.parent.mkdir(parents=True, exist_ok=True)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 7,
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                     "mathtext.bf": "Liberation Sans:bold", "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5})
W, H = 612.0, 616.151
INK = "#231f20"
SCAT, HISTX, HISTY = "#C3ABC1", "#A7BDA9", "#A3C0D2"
BOX_RIBO, BOX_PRED = "#C1AAC0", "#8EB8CC"            # vector fills of the original Fig. 3
GO_REAL, GO_PRED = "#9ABC9C", "#8FB9CD"
VENN_REAL, VENN_PRED, TXT_REAL, TXT_PRED = "#82A880", "#80ABB8", "#458144", "#357CA2"
RRHO_CMAP = LinearSegmentedColormap.from_list("rrho", ["#A9D2E0", "#99BED2", "#C88ABE", "#D384CA"], N=100)
# geometry of the original Fig. 3 (page pt, origin top left)
G = {"human": dict(cell="HEK293T", sc=(28.7, 53.1, 123.3, 147.2), hx=(28.7, 19.9, 123.3, 47.6), hy=(128.9, 53.1, 156.8, 147.2), ta=(80.6, 1.6),
                   xa=(80.6, 155.3), ya=(9.3, 100.2), box=(205.3, 19.9, 381.3, 147.1), tb=(293.3, 1.6), yb=(178.5, 80.8),
                   img=(423.4, 20.5, 560.0, 145.5), cb=(567.0, 20.0, 581.9, 145.5), arx=(450.8, 533.7, 151.2), ary=(415.9, 126.9, 44.1),
                   tc=(494.6, 1.6), xc=(494.5, 153.9), yc=(403.4, 83.2), gl=(119.3, 185.4, 239.4, 288.6), gr=(250.0, 185.4, 370.1, 288.6),
                   tgo=(179.8, 312.0, 166.5), te=(495.7, 166.5), real=(409.3, 189.2), predl=(590.4, 290.0), pv=(590.5, 191.3), vc=(491.7, 242.6), vr=54.4,
                   go="d", venn="e"),
     "mouse": dict(cell="C18", sc=(28.5, 362.7, 123.0, 456.6), hx=(28.5, 328.6, 123.0, 357.1), hy=(128.6, 362.7, 156.4, 456.6), ta=(80.6, 310.8),
                   xa=(80.6, 466.1), ya=(10.3, 409.5), box=(195.4, 329.3, 370.9, 456.8), tb=(283.5, 310.8), yb=(179.5, 391.6),
                   img=(423.2, 330.0, 560.8, 456.5), cb=(570.1, 329.8, 585.3, 455.9), arx=(446.9, 538.4, 463.1), ary=(414.8, 441.4, 349.9),
                   tc=(492.4, 310.8), xc=(495.5, 464.7), yc=(403.5, 393.5), gl=(117.4, 493.8, 239.2, 596.8), gr=(249.9, 493.8, 371.7, 596.8),
                   tgo=(177.8, 310.0, 475.8), te=(496.6, 479.4), real=(410.4, 498.6), predl=(593.6, 599.5), pv=(591.7, 498.8), vc=(496.0, 551.8), vr=49.4,
                   go="i", venn="j")}
LETTERS = {"a": (6.7, -1.7), "b": (176.5, -1.7), "c": (400.9, -1.7), "d": (5.9, 162.2), "e": (399.9, 162.2),
           "f": (7.7, 307.6), "g": (176.5, 307.6), "h": (400.6, 307.6), "i": (7.7, 474.1), "j": (401.7, 475.9)}

fig = plt.figure(figsize=(W / 72, H / 72))
ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W); ov.set_ylim(H, 0); ov.axis("off"); ov.set_zorder(10); ov.patch.set_alpha(0)


def ax_at(r):
    x0, y0, x1, y1 = r; a = fig.add_axes([x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H]); a.patch.set_alpha(0); return a


def txt(x, y, s, **k):
    k.setdefault("va", "top"); k.setdefault("ha", "center"); k.setdefault("color", INK); ov.text(x, y, s, **k)


def sci(p, op="="):
    if p < 1e-300:
        return r"$\mathit{P}$ < 1×10$^{-300}$"
    m, e = f"{p:.2e}".split("e")
    return rf"$\mathit{{P}}$ {op} {float(m):.2f}×10$^{{{int(e)}}}$"


def frame(a, lw=0.8):
    for s in a.spines.values():
        s.set_linewidth(lw); s.set_color(INK)


def nice(m):
    e = 10 ** np.floor(np.log10(m)); return max(c * e for c in (1, 2, 2.5, 5, 10) if c * e <= m)


rows = []
for sp, g in G.items():
    t = pd.read_csv(PRED[sp]); t = t[t.split == "test"]
    yt, yp, rb = t.y_true_KD.to_numpy(), t.recipe_KD.to_numpy(), t.ribo_raw_KD.to_numpy()
    r, p = pearsonr(yt, yp)
    # ---- a / f
    sc, hx, hy = ax_at(g["sc"]), ax_at(g["hx"]), ax_at(g["hy"])
    sc.scatter(yt, yp, s=7, color=SCAT, alpha=0.75, linewidths=0, rasterized=True)
    k, b0 = np.polyfit(yt, yp, 1); xs = np.array([yt.min(), yt.max()]); sc.plot(xs, k * xs + b0, color=INK, lw=1.4)
    lo = min(yt.min(), yp.min()); hi = max(yt.max(), yp.max()); pad = 0.04 * (hi - lo)
    sc.set_xlim(lo - pad, hi + pad); sc.set_ylim(lo - pad, hi + pad)
    sc.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8)); sc.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    sc.tick_params(labelsize=6.6, pad=1, length=2)
    sc.text(0.05, 0.96, f"r = {r:.4f}", transform=sc.transAxes, va="top", fontsize=7); sc.text(0.05, 0.87, sci(p), transform=sc.transAxes, va="top", fontsize=6.6)
    hx.hist(yt, bins=40, color=HISTX, edgecolor="#8FA791", linewidth=0.3); hx.set_xlim(sc.get_xlim()); hx.set_xticks([])
    hy.hist(yp, bins=40, orientation="horizontal", color=HISTY, edgecolor="#86A6BA", linewidth=0.3); hy.set_ylim(sc.get_ylim()); hy.set_yticks([])
    hx.tick_params(labelsize=6.6, pad=1); hy.tick_params(labelsize=6.6, pad=1)
    hx.set_yticks([0, nice(hx.get_ylim()[1])]); hy.set_xticks([0, nice(hy.get_xlim()[1])])
    for a in (sc, hx, hy):
        frame(a)
    txt(*g["ta"], f"Predicted vs Real Protein Abundance\n({g['cell']})", linespacing=1.05)
    txt(*g["xa"], "Real Protein Abundance"); txt(g["ya"][0], g["ya"][1], "Predicted Protein Abundance", rotation=90, va="center")
    # ---- b / g
    dr, dp = np.abs(rb - yt), np.abs(yp - yt)
    tt, pv = ttest_ind(dr, dp, alternative="greater", equal_var=False)
    bx = ax_at(g["box"])
    bp = bx.boxplot([dr, dp], patch_artist=True, widths=0.27, showfliers=False, medianprops=dict(color=INK, linewidth=1.0),
                    whiskerprops=dict(color=INK, linewidth=1.0), capprops=dict(color=INK, linewidth=1.0), boxprops=dict(linewidth=0))
    for patch, c in zip(bp["boxes"], (BOX_RIBO, BOX_PRED)):
        patch.set_facecolor(c)
    wtop = max(w.get_ydata().max() for w in bp["whiskers"]); yb = wtop * 1.035
    bx.plot([1, 1, 2, 2], [yb - 0.03 * wtop, yb, yb, yb - 0.03 * wtop], color=INK, lw=0.8)
    bx.text(1.5, yb * 1.012, sci(pv) if pv < 0.05 else "NA", ha="center", va="bottom", fontsize=7)
    bx.set_ylim(-0.02 * wtop, wtop * 1.16); bx.set_xlim(0.5, 2.5)
    bx.set_xticks([1, 2], ["|Ribo-seq - Real|", "|Predicted Protein - Real|"]); bx.tick_params(axis="x", pad=6)
    bx.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10])); bx.yaxis.set_major_formatter("{x:.1f}"); frame(bx)
    # T18 (29 Nov): y label placed from the box edge (the fixed position overlapped the tick labels in g)
    txt(*g["tb"], "Distribution of Deviations"); txt(g["box"][0] - 21, g["yb"][1], "Deviation from Real Protein Abundance", rotation=90, va="center")
    # ---- c / h
    h = pd.read_csv(RR / f"{sp}_rrho_hypermat_NCorigin.csv").to_numpy()
    im_ax, cax = ax_at(g["img"]), ax_at(g["cb"])
    im = im_ax.imshow(h.T, origin="lower", cmap=RRHO_CMAP, interpolation="bilinear", aspect="auto", extent=(0, 1, 0, 1), vmin=0, vmax=h.max())
    im_ax.set_xticks([0, 1], ["NC", "KD"]); im_ax.set_yticks([0, 1], ["NC", "KD"]); frame(im_ax, lw=0.75)
    cb = fig.colorbar(im, cax=cax); cb.outline.set_linewidth(0.75); cb.ax.tick_params(labelsize=7, width=0.8, length=2.5)
    cb.ax.yaxis.set_major_locator(MaxNLocator(nbins=8, integer=True, steps=[1, 2, 5, 10]))
    x0, x1, y = g["arx"]; ov.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", lw=0.75, color="black", mutation_scale=5))
    x, y0, y1 = g["ary"]; ov.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="-|>", lw=0.75, color="black", mutation_scale=5))
    txt(*g["tc"], f"RRHO NC vs KD Concordance ({g['cell']})"); txt(*g["xc"], "Real Protein Abundance")
    txt(g["yc"][0], g["yc"][1], "Predicted Protein Abundance", rotation=90, va="center")
    # ---- d / i
    bar = pd.read_csv(GO / f"{g['go']}_stats.csv").fillna({"real_neg_log10_padj": 0, "predicted_neg_log10_padj": 0})
    bar = bar.assign(key=bar.term_name.str.lower()).sort_values("key").reset_index(drop=True)
    gl, gr = ax_at(g["gl"]), ax_at(g["gr"]); yy = np.arange(len(bar))
    gl.barh(yy, bar.real_neg_log10_padj.clip(lower=0), color=GO_REAL, height=0.8); gl.invert_xaxis(); gl.set_yticks(yy, bar.term_name)
    gr.barh(yy, bar.predicted_neg_log10_padj.clip(lower=0), color=GO_PRED, height=0.8); gr.set_yticks(yy, [""] * len(yy)); gr.tick_params(axis="y", length=0)
    for a in (gl, gr):
        a.set_ylim(-0.6, len(bar) - 0.4); frame(a); a.tick_params(labelsize=7)
        a.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True, steps=[1, 2, 5, 10])); a.set_xlabel(r"-log$_{10}$ ($\mathit{P}_{adj}$)", labelpad=1)
    cl, cr, ty = g["tgo"]
    txt(cl, ty, "GO Terms Enriched in\nReal Downregulated Proteins", linespacing=1.05); txt(cr, ty, "GO Terms Enriched in\nPredicted Downregulated Proteins", linespacing=1.05)
    # ---- e / j
    v = pd.read_csv(GO / f"{g['venn']}_stats.csv").iloc[0]
    nA, nB, x = int(v.real_terms), int(v.predicted_terms), int(v.shared)
    kr = g["vr"] / np.sqrt(max(nA, nB)); ra, rb_ = kr * np.sqrt(nA), kr * np.sqrt(nB); target = np.pi * kr ** 2 * x

    def lens(d):
        if d >= ra + rb_: return 0.0
        if d <= abs(ra - rb_): return np.pi * min(ra, rb_) ** 2
        a1 = ra ** 2 * np.arccos((d ** 2 + ra ** 2 - rb_ ** 2) / (2 * d * ra)); a2 = rb_ ** 2 * np.arccos((d ** 2 + rb_ ** 2 - ra ** 2) / (2 * d * rb_))
        return a1 + a2 - 0.5 * np.sqrt(max((-d + ra + rb_) * (d + ra - rb_) * (d - ra + rb_) * (d + ra + rb_), 0))
    lo_, hi_ = abs(ra - rb_), ra + rb_
    for _ in range(100):
        mid = (lo_ + hi_) / 2; lo_, hi_ = (mid, hi_) if lens(mid) > target else (lo_, mid)
    d = (lo_ + hi_) / 2; cx0, cy = g["vc"]; cxa = cx0 - (ra + d + rb_) / 2 + ra; cxb = cxa + d
    ov.add_patch(Circle((cxa, cy), ra, color=VENN_REAL, alpha=0.5, lw=0)); ov.add_patch(Circle((cxb, cy), rb_, color=VENN_PRED, alpha=0.45, lw=0))
    for xx, s in (((cxa - ra + cxb - rb_) / 2, nA - x), ((cxb - rb_ + cxa + ra) / 2, x), ((cxa + ra + cxb + rb_) / 2, nB - x)):
        txt(xx, cy, str(s), va="center", fontweight="bold")
    txt(*g["te"], "Gene Ontology enrichment analysis")
    txt(*g["real"], "Real GO terms", ha="left", color=TXT_REAL); txt(*g["predl"], "Predicted GO terms", ha="right", color=TXT_PRED)
    txt(*g["pv"], sci(float(v.hypergeom_P_one_sided)), ha="right")
    rows.append({"species": sp, "n_test": len(t), "pearson_r": r, "pearson_P": p, "median_absdiff_riboseq": np.median(dr), "median_absdiff_recipe": np.median(dp),
                 "welch_t": tt, "welch_P_one_sided": pv, "rrho_max": float(h.max()), "go_terms_real": nA, "go_terms_predicted": nB, "go_shared": x,
                 "venn_P": float(v.hypergeom_P_one_sided), "go_bar_terms": len(bar), "predictions": str(PRED[sp])})
for l, (x0, y0) in LETTERS.items():
    txt(x0, y0 + 1.8, l, ha="left", fontsize=11, fontweight="bold")
# T18 (29 Nov): GO term labels that would run past the left page edge are shrunk (only those) until they fit (>= 2 pt from the edge)
fig.canvas.draw()
for a in fig.axes:
    for lab in a.get_yticklabels():
        while lab.get_text() and lab.get_window_extent().x0 / fig.dpi * 72 < 2 and lab.get_fontsize() > 4.5:
            lab.set_fontsize(lab.get_fontsize() - 0.2); fig.canvas.draw()
fig.savefig(OUT, format="pdf"); fig.savefig(OUT.with_suffix(".png"), dpi=200)
S = pd.DataFrame(rows); S.to_csv(OUT.with_name(OUT.stem + "_stats.csv"), index=False); print(S.drop(columns="predictions").to_string(index=False))
