"""T18 (29 Nov, user): Supplementary Figs. S2a/b and S3a/b (Ribo-seq-based DEP overlap, HEK293T) redrawn in the style and at the position of
the original panels (recipe_supplementary.pdf pages 35/36 = PDF pages 2/3), with the revised models; panels c-f (RNA-seq) stay as published
until the RNA-seq notebooks are available. Only the results change.
- Inputs = the limma tables of the revised main figures (not median-aligned, as the notebooks): S2 = Fig. 2 Module B human seed 12
  (log2fc_concordance_oldppi_nbsl20_h12m7/human_limma_B_fig2.csv), S3 = Fig. 3 Module A published checkpoint seed 15, all proteins
  (log2fc_concordance_fig3_h15pub_m15/human_limma_A_fig3.csv); measured = human_limma_measured.csv (same file in both folders).
- DEPs as the Methods (user 29 Nov: keep the original definition): limma P.Value < 0.05 and logFC < -0.25 (down) / > 0.25 (up), measured and
  predicted defined independently. (The published S2a used logFC > 0.2 for the measured up set; the published Venns used another down set.)
- a: UpSet of the four sets, the eight intersections of the published panel in its order (down&down, predicted down & real up, real down &
  predicted up, up&up, then each set alone); set-size bars; colours/geometry of the published panel.
- b: Venn of real vs predicted down DEPs, area-proportional (circle areas = set sizes, lens = overlap), colours with alpha 0.5 as the original;
  one-sided hypergeometric P with the 7,132 proteins tested as background (the published values imply backgrounds of ~26,600 proteins).
Outputs (OUT_DIR): S2.pdf / S3.pdf (whole page: original page with a/b replaced), S2_ab_overlay.pdf / S3_ab_overlay.pdf, S23_ab_stats.csv.
Usage: supp_s23_ab_oldstyle.py OUT_DIR"""
import sys
from pathlib import Path
import fitz
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import hypergeom  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
R = Path("/scratch/luyingsu/recipe"); P = R / "revision/server_b/results/v2_reruns/pausefix"
SUPP = R / "recipe_supplementary.pdf"
INP = {"S2": (P / "log2fc_concordance_oldppi_nbsl20_h12m7", "B_fig2", 1, "Fig. 2 Module B human seed 12 (all proteins)"),
       "S3": (P / "log2fc_concordance_fig3_h15pub_m15", "A_fig3", 2, "Fig. 3 Module A published checkpoint seed 15 (all proteins)")}
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 5.35,
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})
W, H = 612.0, 792.0
INK, FRAME, TICK, BARLAB = "#231f20", "#010202", "#505051", "#9992ab"
SETCOL = ["#a5d5a4", "#8abed1", "#edbea5", "#c395bd"]            # real down, predicted down, real up, predicted up (published fills)
SETLAB = ["Real Down-regulated Protein", "Predicted Down-regulated Protein", "Real Up-regulated Protein", "Predicted Up-regulated Protein"]
DOT_ON, DOT_OFF, STRIPE = "#3c3d3e", "#cbccce", "#f4f4f4"            # stripe = rendered colour of the published panel
V_REAL, V_PRED, T_REAL, T_PRED = "#83a880", "#81abb8", "#458144", "#357ca2"
COLS = [(0, 1), (1, 2), (0, 3), (2, 3), (0,), (1,), (2,), (3,)]          # intersections in the published order
# geometry of the published panels (page pt, origin top left)
G = {"S2": dict(letter_a=(73.3, 70.2), letter_b=(281.4, 70.2), ta=(181.8, 73.5), box=(196.7, 83.4, 272.6, 144.3), colx=[205.3, 214.0, 221.7, 229.2, 237.9, 246.6, 255.4, 264.1],
                rows=[150.4, 161.7, 173.1, 184.4], stripe_h=11.35, labx=156.1, setr=192.7, setw_max=35.9, seth=4.6, setaxis_y=190.1, setax_l=155.0, ylab_x=174.6,
                tb=(345.0, 73.3), vc=(344.1, 136.7), vR=35.0, vreal=(289.5, 92.0), vpred=(337.4, 172.1), vp=(362.9, 92.2), redact_a=(66, 66, 281, 205.5), redact_b=(280, 66, 415, 205.5)),
     "S3": dict(letter_a=(73.8, 71.2), letter_b=(289.1, 71.2), ta=(182.0, 73.9), box=(194.5, 82.7, 276.2, 151.9), colx=[201.7, 210.8, 220.5, 230.6, 239.7, 248.8, 258.0, 267.1],
                rows=[158.8, 171.7, 184.7, 197.6], stripe_h=12.95, labx=159.0, setr=191.4, setw_max=27.6, seth=6.3, setaxis_y=204.2, setax_l=162.9, ylab_x=172.3,
                tb=(348.15, 74.4), vc=(347.35, 143.7), vR=35.0, vreal=(292.6, 92.3), vpred=(338.3, 189.5), vp=(365.6, 92.6), redact_a=(66, 66, 288, 216.8), redact_b=(287, 66, 407, 216.8))}


def sci3(p):
    if p < 1e-300:
        return r"$\mathit{P}$ < 1×10$^{-300}$"
    m, e = f"{p:.3e}".split("e")
    return rf"$\mathit{{P}}$ = {m}×10$^{{{int(e)}}}$"


def nice_step(m):
    for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000):
        if m / s <= 4.5: return s
    return 1000


rows = []
for fig_name, (L, tag, pg, desc) in INP.items():
    g = G[fig_name]
    meas = pd.read_csv(L / "human_limma_measured.csv", index_col=0); pred = pd.read_csv(L / f"human_limma_{tag}.csv", index_col=0)
    idx = meas.index.intersection(pred.index); meas, pred = meas.loc[idx], pred.loc[idx]
    S = [set(idx[(t["P.Value"] < 0.05) & (t.logFC < -0.25 if d == "down" else t.logFC > 0.25)]) for t, d in ((meas, "down"), (pred, "down"), (meas, "up"), (pred, "up"))]
    memb = pd.DataFrame({k: idx.isin(list(s)) for k, s in enumerate(S)}, index=idx)
    counts = []
    for c in COLS:
        m = np.ones(len(idx), bool)
        for k in range(4):
            m &= memb[k].to_numpy() if k in c else ~memb[k].to_numpy()
        counts.append(int(m.sum()))
    other = len(idx) - sum(counts) - int((~memb.any(axis=1)).sum())          # memberships outside the eight published columns
    a, b_, k = len(S[0]), len(S[1]), len(S[0] & S[1]); N = len(idx)
    pv = hypergeom.sf(k - 1, N, a, b_)
    rows.append({"figure": fig_name, "model": desc, "n_proteins": N, **{f"set_{SETLAB[i]}": len(S[i]) for i in range(4)},
                 **{"col_" + "&".join(SETLAB[i].split()[0][0] + SETLAB[i].split()[1][0] for i in c): n for c, n in zip(COLS, counts)},
                 "memberships_outside_columns": other, "venn_real_only": a - k, "venn_overlap": k, "venn_predicted_only": b_ - k, "venn_hypergeom_P": pv,
                 "venn_hypergeom_P_background_26600_as_published": hypergeom.sf(k - 1, 26600, a, b_)})

    fig = plt.figure(figsize=(W / 72, H / 72)); fig.patch.set_alpha(0)
    ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W); ov.set_ylim(H, 0); ov.axis("off"); ov.patch.set_alpha(0)
    T = lambda x, y, s, **kw: ov.text(x, y, s, **{"va": "top", "ha": "center", "color": INK, **kw})
    # ---- a: UpSet
    x0, y0, x1, y1 = g["box"]; ymax = max(counts) * 1.15; sy = (y1 - y0) / ymax
    ov.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=FRAME, lw=0.8))
    step = nice_step(ymax)
    for v in np.arange(0, ymax, step):
        yy = y1 - v * sy; ov.plot([x0 - 0.7, x0], [yy, yy], color="#343536", lw=0.8); T(x0 - 3.3, yy, f"{int(v)}", ha="right", va="center", color=TICK)
    T(g["ylab_x"], (y0 + y1) / 2, "Intersection Size", rotation=90, va="center", color=FRAME)
    for xc, n in zip(g["colx"], counts):
        ov.add_patch(Rectangle((xc - 2.6, y1 - n * sy), 5.2, n * sy, facecolor=BARLAB, edgecolor="none"))
        T(xc, y1 - n * sy - 0.6, f"{n}", va="bottom", color=BARLAB)
    for k_, yr in enumerate(g["rows"]):
        if k_ % 2 == 1: ov.add_patch(Rectangle((x0, yr - g["stripe_h"] / 2), x1 - x0, g["stripe_h"], facecolor=STRIPE, edgecolor="none", zorder=0))
        T(g["labx"], yr, SETLAB[k_], ha="right", va="center")
    for xc, c in zip(g["colx"], COLS):
        for k_, yr in enumerate(g["rows"]):
            ov.add_patch(Circle((xc, yr), 0.65, facecolor=DOT_ON if k_ in c else DOT_OFF, edgecolor="none", zorder=3))
        if len(c) == 2: ov.plot([xc, xc], [g["rows"][c[0]], g["rows"][c[1]]], color=DOT_ON, lw=1.14, zorder=2)
    smax = max(len(s) for s in S); ss = g["setw_max"] / smax
    for k_, yr in enumerate(g["rows"]):
        w_ = len(S[k_]) * ss; ov.add_patch(Rectangle((g["setr"] - w_, yr - g["seth"] / 2), w_, g["seth"], facecolor=SETCOL[k_], edgecolor="none"))
    ov.plot([g["setax_l"], g["setr"] + 1.8], [g["setaxis_y"]] * 2, color=FRAME, lw=0.49)
    sst = next(s_ for s_ in (50, 100, 200, 250, 500, 1000) if s_ * ss >= 9.5)          # >= 9.5 pt between set-size ticks
    for v in np.arange(0, smax + 1, sst):
        xx = g["setr"] - v * ss
        if xx < g["setax_l"] - 0.5: continue
        ov.plot([xx, xx], [g["setaxis_y"], g["setaxis_y"] + 0.6], color="#343536", lw=0.8); T(xx, g["setaxis_y"] + 1.3, f"{int(v)}", color=TICK)
    T((g["setax_l"] + g["setr"]) / 2 + 2, g["setaxis_y"] + 8.1, "Set Size", color=FRAME)
    T(g["ta"][0], g["ta"][1], "Overlap of Measured and Predicted DEPs in HEK293T Cells (Ribo-seq)")
    T(g["letter_a"][0], g["letter_a"][1], "a", ha="left", fontsize=8.41, fontweight="bold")
    # ---- b: area-proportional Venn of the down DEPs
    rL, rR = g["vR"] * np.sqrt(a / max(a, b_)), g["vR"] * np.sqrt(b_ / max(a, b_)); target = np.pi * g["vR"] ** 2 * k / max(a, b_)

    def lens(d):
        if d >= rL + rR: return 0.0
        if d <= abs(rL - rR): return np.pi * min(rL, rR) ** 2
        a1 = np.arccos((d * d + rL * rL - rR * rR) / (2 * d * rL)); a2 = np.arccos((d * d + rR * rR - rL * rL) / (2 * d * rR))
        return rL * rL * a1 + rR * rR * a2 - 0.5 * np.sqrt((-d + rL + rR) * (d + rL - rR) * (d - rL + rR) * (d + rL + rR))
    lo, hi = abs(rL - rR), rL + rR
    for _ in range(200):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if lens(mid) > target else (lo, mid)
    dd = (lo + hi) / 2; cx, cy = g["vc"]
    xl, xr = cx - (dd + rL + rR) / 2 + rL, cx + (dd + rL + rR) / 2 - rR
    ov.add_patch(Circle((xl, cy), rL, facecolor=V_REAL, alpha=0.5, edgecolor="none")); ov.add_patch(Circle((xr, cy), rR, facecolor=V_PRED, alpha=0.5, edgecolor="none"))
    T(((xl - rL) + (xr - rR)) / 2, cy, f"{a - k}", va="center", fontweight="bold", color=FRAME)
    T(((xr - rR) + (xl + rL)) / 2, cy, f"{k}", va="center", fontweight="bold", color=FRAME)
    T(((xl + rL) + (xr + rR)) / 2, cy, f"{b_ - k}", va="center", fontweight="bold", color=FRAME)
    T(g["vreal"][0], g["vreal"][1], "Real Downregulated", ha="left", color=T_REAL); T(g["vpred"][0], g["vpred"][1], "Predicted Downregulated", ha="left", color=T_PRED)
    T(g["vp"][0], g["vp"][1], sci3(pv), ha="left")
    T(g["tb"][0], g["tb"][1], "Overlap of Downregulated Proteins")
    T(g["letter_b"][0], g["letter_b"][1], "b", ha="left", fontsize=8.41, fontweight="bold")
    fig.savefig(OUT / f"{fig_name}_ab_overlay.pdf", format="pdf", transparent=True); plt.close(fig)
    # ---- whole page: published page with a/b redacted and the new panels placed on top
    doc = fitz.open(); doc.insert_pdf(fitz.open(SUPP), from_page=pg, to_page=pg); page = doc[0]
    for r in (g["redact_a"], g["redact_b"]):
        page.add_redact_annot(fitz.Rect(*r), fill=(1, 1, 1))
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED, text=fitz.PDF_REDACT_TEXT_REMOVE)
    page.show_pdf_page(page.rect, fitz.open(OUT / f"{fig_name}_ab_overlay.pdf"), 0)
    doc.save(OUT / f"{fig_name}.pdf", garbage=4, deflate=True)
    page.get_pixmap(dpi=200).save(OUT / f"{fig_name}.png")
    print(fig_name, rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT / "S23_ab_stats.csv", index=False)
