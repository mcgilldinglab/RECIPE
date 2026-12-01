"""T18 v3 (30 Nov, user decision): S3 d/e on the VALIDATION split of the seed-15 unknown-protein model (split == "val", n = 1,188;
proteins not used for training, used only for early stopping) instead of the test split; c/f unchanged (all 7,132 proteins); S2 unchanged.
Alternative numbers in the stats table: test split and all proteins. Otherwise identical to supp_s23_cf_oldstyle_v2.py.
T18 v2 (30 Nov): as supp_s23_cf_oldstyle.py with (i) e whiskers = 0.365 x IQR, the rule of the published panel (its RNA-seq box, identical data,
ends at 1.157 = Q3 + 0.365 IQR; the predicted box likewise), (ii) e x labels at the published positions, (iii) d tick/label spacing; plus
alternative S3 d/e numbers (validation split, all proteins) in the stats table.
T18 (30 Nov, user): Supplementary Figs. S2c-f and S3c-f (RNA-seq panels, HEK293T) redrawn in the style and at the position of the original
panels (recipe_supplementary.pdf PDF pages 2/3), with the RNA-seq RECIPE models re-run on the original network (code/rebuttal/
s7_rnaseq_recipe_known.py, s7_rnaseq_recipe.py). Pages are rebuilt from the original page: a/b = the revised overlay of supp_s23_ab_oldstyle.py
(revised_supplementary_seed15/S23_ab/S{2,3}_ab_overlay.pdf, unchanged), c-f = this script. Only the results change.
- S2 (proteins seen in training; notebook 2511RNASEQ预测已知.ipynb): model = known-protein RNA-seq model seed 12 (the notebook seed),
  results/s7_rnaseq_recipe_known_oldppi/seed12. c/f: DEPs from limma on the predictions of the six RNA-seq replicates (pred NC1-3 vs KD1-3;
  replicate_predictions.csv); d: predicted (input a293T-KD2) vs measured KD3, all 7,132 proteins; e: |RNA-seq - real| vs |predicted - real|.
- S3 (unmeasured proteins): model = unknown-protein RNA-seq model seed 15 (user: human unknown = 15), results/s7_rnaseq_recipe_oldppi/seed15
  (+ replicate predictions results/s7_rnaseq_recipe_oldppi_seed15_replicates). d/e on its held-out test proteins (n = 595); c/f on all 7,132
  proteins (as the revised S3a/b and the published S3c/f set sizes).
- Inputs on the log2(x / median + 1) scale of the notebooks; d/e use the notebook's training-cell test definition (x = a293T-KD2, y = KD3).
- DEPs as the Methods (user 29 Nov): limma P.Value < 0.05 and logFC < -0.25 / > 0.25; measured = human_limma_measured.csv (same file as S2a/b);
  Venn area-proportional, one-sided hypergeometric P with the 7,132 proteins tested as background; UpSet: the eight intersections of the
  published panel in its order. d: Pearson r, P from the t distribution (two-sided). e: one-sided Welch t-test (legend), whiskers 1.5 x IQR.
Outputs (OUT_DIR): S2.pdf / S3.pdf / .png (whole page), S{2,3}_cf_overlay.pdf, S23_cf_stats.csv, limma tables.
Usage: supp_s23_cf_oldstyle.py OUT_DIR"""
import os, subprocess, sys
from pathlib import Path
import fitz
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import hypergeom, pearsonr, ttest_ind  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
R = Path("/scratch/luyingsu/recipe"); SB = R / "revision/server_b"; RES = SB / "results"
SUPP = R / "recipe_supplementary.pdf"
AB = SB / "deliverables_round2/revised_supplementary_seed15/S23_ab"
MEAS = RES / "v2_reruns/pausefix/log2fc_concordance_oldppi_nbsl20_h12m7/human_limma_measured.csv"
RSCRIPT = "/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Compiler/gcccore/r/4.4.0/bin/Rscript"
RENV = dict(os.environ, R_LIBS_USER="/scratch/luyingsu/recipe/rlib",
            R_LIBS_SITE="/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Compiler/gcc12/r-bundle-bioconductor/3.20")
LIMMA_R = r'''
suppressPackageStartupMessages(library(limma))
a <- commandArgs(trailingOnly = TRUE)
x <- as.matrix(read.csv(a[1], row.names = 1, check.names = FALSE))
g <- factor(ifelse(grepl("KD", colnames(x)), "KD", "NC"), levels = c("NC", "KD"))
d <- model.matrix(~0 + g); colnames(d) <- levels(g)
f <- eBayes(contrasts.fit(lmFit(x, d), makeContrasts(KD - NC, levels = d)))
t <- topTable(f, coef = 1, number = Inf, adjust.method = "BH", sort.by = "none")
write.csv(t, a[2])
'''
INP = {"S2": dict(pg=1, model="known-protein RNA-seq model, seed 12 (all proteins)", reps=RES / "s7_rnaseq_recipe_known_oldppi/seed12/replicate_predictions.csv",
                  pred=RES / "s7_rnaseq_recipe_known_oldppi/seed12/predictions.csv", de_split=None),
       "S3": dict(pg=2, model="unknown-protein RNA-seq model, seed 15 (d/e: validation proteins, n = 1,188)", reps=RES / "s7_rnaseq_recipe_oldppi_seed15_replicates/replicate_predictions.csv",
                  pred=RES / "s7_rnaseq_recipe_oldppi/seed15/predictions.csv", de_split="val")}
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 5.35,
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
                     "axes.linewidth": 0.61, "xtick.major.width": 0.61, "ytick.major.width": 0.61, "xtick.major.size": 1.8, "ytick.major.size": 1.8,
                     "xtick.major.pad": 0.6, "ytick.major.pad": 1.2, "axes.edgecolor": "#231f20", "xtick.color": "#231f20", "ytick.color": "#231f20"})
W, H = 612.0, 792.0
INK, FRAME, TICK, BARLAB = "#231f20", "#010202", "#505051", "#9992ab"
SETCOL = ["#a5d5a4", "#8abed1", "#edbea5", "#c395bd"]
SETLAB = ["Real Down-regulated Protein", "Predicted Down-regulated Protein", "Real Up-regulated Protein", "Predicted Up-regulated Protein"]
DOT_ON, DOT_OFF, STRIPE = "#3c3d3e", "#cbccce", "#f4f4f4"
V_REAL, V_PRED, T_REAL, T_PRED = "#83a880", "#81abb8", "#458144", "#357ca2"
SC_COL, HX_COL, HY_COL, BOX1, BOX2 = "#bfa9bf", "#b8c7ba", "#b3cad8", "#bea8be", "#8eb9cd"   # rendered colours of the published panels
COLS = [(0, 1), (1, 2), (0, 3), (2, 3), (0,), (1,), (2,), (3,)]
# geometry of the published panels (page pt, origin top left) from recipe_supplementary.pdf (words / vector frames)
G = {"S2": dict(redact_ab=[(66, 66, 281, 205.5), (280, 66, 415, 205.5)],
                redact=[(419, 86, 550, 186), (66, 222.2, 207, 348), (205, 220.5, 343, 343), (344, 219, 545, 343)],
                vc=(477.35, 136.8), vR=33.0, vreal=(421.1, 92.8), vpred=(467.7, 173.4), vp=(496.6, 92.8),
                d_main=(91.3, 251.3, 173.4, 332.8), d_hx=(91.3, 222.5, 173.4, 246.5), d_hy=(178.2, 251.3, 202.3, 332.8), d_xl=(-0.264, 6.115), d_yl=(-0.333, 6.04),
                d_txt=(95.8, 252.4), d_xlab=(144.2, 340.2), d_ylab=77.15,
                e_frame=(225.3, 222.4, 341.4, 332.7), e_x=(258.7, 308.8), e_w=19.1, e_yl=(-0.072, 1.291), e_ylab=211.1, e_med=0.76, e_lab=(255.7, 311.6), e_laby=334.4,
                box=(465.6, 220.5, 537.1, 281.3), colx=[473.3, 481.1, 488.9, 496.6, 504.4, 512.15, 519.9, 527.65], rows=[287.4, 298.7, 310.1, 321.4],
                stripe_h=11.3, labx=425.4, setr=461.5, setw_max=34.9, seth=4.5, setaxis_y=327.1, setax_l=424.8, ylab_x=444.9),
     "S3": dict(redact_ab=[(66, 66, 288, 216.8), (287, 66, 407, 216.8)],
                redact=[(418, 85, 550, 200), (66, 234.3, 205, 361), (205, 233.5, 344, 357), (345.5, 230.5, 545, 362)],
                vc=(473.65, 141.75), vR=33.0, vreal=(420.4, 89.9), vpred=(466.1, 188.6), vp=(488.2, 90.7),
                d_main=(89.8, 263.8, 170.9, 344.3), d_hx=(89.8, 235.4, 170.9, 259.1), d_hy=(175.6, 263.8, 199.5, 344.3), d_xl=(-0.331, 6.071), d_yl=(-0.334, 6.059),
                d_txt=(94.0, 265.1), d_xlab=(129.6, 351.4), d_ylab=78.55,
                e_frame=(228.0, 234.8, 340.3, 345.3), e_x=(258.0, 311.3), e_w=20.9, e_yl=(-0.036, 1.2855), e_ylab=212.1, e_med=1.53, e_lab=(258.15, 312.7), e_laby=347.2,
                box=(463.8, 235.6, 538.3, 300.1), colx=[471.9, 480.15, 488.4, 496.65, 504.85, 513.1, 521.35, 529.6], rows=[306.6, 318.6, 330.7, 342.7],
                stripe_h=12.05, labx=427.5, setr=461.2, setw_max=30.6, seth=4.85, setaxis_y=348.7, setax_l=429.1, ylab_x=442.3)}


def sci(p, sym="="):
    if p < 1e-300:
        return r"$\mathit{P}$ < 1×10$^{-300}$"
    m, e = f"{p:.2e}".split("e")
    return rf"$\mathit{{P}}$ {sym} {m}×10$^{{{int(e)}}}$"


def sci3(p):
    if p < 1e-300:
        return r"$\mathit{P}$ < 1×10$^{-300}$"
    m, e = f"{p:.3e}".split("e")
    return rf"$\mathit{{P}}$ = {m}×10$^{{{int(e)}}}$"


def nice_step(m):
    for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000):
        if m / s <= 4.5: return s
    return 1000


def limma(mat, path):
    mat.to_csv(path.with_suffix(".input.csv")); (OUT / "limma.R").write_text(LIMMA_R)
    subprocess.run([RSCRIPT, str(OUT / "limma.R"), str(path.with_suffix(".input.csv")), str(path)], check=True, env=RENV)
    return pd.read_csv(path, index_col=0)


def axes_at(fig, r):                       # page rectangle (x0, y0, x1, y1; top-left origin) -> figure axes
    x0, y0, x1, y1 = r
    return fig.add_axes([x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H])


meas_all = pd.read_csv(MEAS, index_col=0)
rows = []
for fig_name, cfg in INP.items():
    g = G[fig_name]
    rep = pd.read_csv(cfg["reps"]).set_index("transcript_id")
    mat = rep[[f"pred_{s}{i}" for s in ("NC", "KD") for i in (1, 2, 3)]].rename(columns=lambda c: c.replace("pred_", ""))
    pred = limma(mat, OUT / f"{fig_name}_limma_predicted_rnaseq.csv")
    idx = meas_all.index.intersection(pred.index); meas, pred = meas_all.loc[idx], pred.loc[idx]
    S = [set(idx[(t["P.Value"] < 0.05) & (t.logFC < -0.25 if d == "down" else t.logFC > 0.25)]) for t, d in ((meas, "down"), (pred, "down"), (meas, "up"), (pred, "up"))]
    memb = pd.DataFrame({k: idx.isin(list(s)) for k, s in enumerate(S)}, index=idx)
    counts = []
    for c in COLS:
        m = np.ones(len(idx), bool)
        for k in range(4):
            m &= memb[k].to_numpy() if k in c else ~memb[k].to_numpy()
        counts.append(int(m.sum()))
    a, b_, k = len(S[0]), len(S[1]), len(S[0] & S[1]); N = len(idx)
    pv = hypergeom.sf(k - 1, N, a, b_)
    # d / e data
    pr = pd.read_csv(cfg["pred"])
    if cfg["de_split"]: pr = pr[pr.split == cfg["de_split"]]
    yt, yp, xr = pr.y_KD.to_numpy(), pr.pred_KD.to_numpy(), pr.rna_KD2.to_numpy()
    r_, p_r = pearsonr(yt, yp)
    dev_rna, dev_pred = np.abs(xr - yt), np.abs(yp - yt)
    p_e = ttest_ind(dev_rna, dev_pred, equal_var=False, alternative="greater").pvalue
    alt = {}
    if cfg["de_split"]:
        pa = pd.read_csv(cfg["pred"])
        for nm, sel in (("test", pa.split == "test"), ("all", np.ones(len(pa), bool))):
            q = pa[sel]; ra = np.abs(q.rna_KD2 - q.y_KD); pp_ = np.abs(q.pred_KD - q.y_KD)
            alt.update({f"alt_{nm}_n": int(sel.sum()), f"alt_{nm}_d_r": pearsonr(q.y_KD, q.pred_KD)[0], f"alt_{nm}_d_P": pearsonr(q.y_KD, q.pred_KD)[1],
                        f"alt_{nm}_e_median_rna": float(ra.median()), f"alt_{nm}_e_median_pred": float(pp_.median()),
                        f"alt_{nm}_e_P": ttest_ind(ra, pp_, equal_var=False, alternative="greater").pvalue})
    rows.append({"figure": fig_name, "model": cfg["model"], "n_proteins_DEP": N, **{f"set_{SETLAB[i]}": len(S[i]) for i in range(4)},
                 **{"col_" + "&".join(SETLAB[i].split()[0][0] + SETLAB[i].split()[1][0] for i in c): n for c, n in zip(COLS, counts)},
                 "venn_real_only": a - k, "venn_overlap": k, "venn_predicted_only": b_ - k, "venn_hypergeom_P": pv,
                 "d_n": len(yt), "d_pearson_r": r_, "d_P": p_r, "e_median_abs_RNAseq_minus_real": float(np.median(dev_rna)),
                 "e_median_abs_pred_minus_real": float(np.median(dev_pred)), "e_mean_abs_RNAseq": float(dev_rna.mean()), "e_mean_abs_pred": float(dev_pred.mean()),
                 "e_welch_one_sided_P": p_e, **alt})

    fig = plt.figure(figsize=(W / 72, H / 72)); fig.patch.set_alpha(0)
    ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W); ov.set_ylim(H, 0); ov.axis("off"); ov.patch.set_alpha(0)
    T = lambda x, y, s, **kw: ov.text(x, y, s, **{"va": "top", "ha": "center", "color": INK, **kw})  # noqa: E731
    # ---- c: area-proportional Venn of the down DEPs (RNA-seq)
    rL, rR = g["vR"] * np.sqrt(a / max(a, b_)), g["vR"] * np.sqrt(b_ / max(a, b_)); target = np.pi * g["vR"] ** 2 * k / max(a, b_)

    def lens(dd):
        if dd >= rL + rR: return 0.0
        if dd <= abs(rL - rR): return np.pi * min(rL, rR) ** 2
        a1 = np.arccos((dd * dd + rL * rL - rR * rR) / (2 * dd * rL)); a2 = np.arccos((dd * dd + rR * rR - rL * rL) / (2 * dd * rR))
        return rL * rL * a1 + rR * rR * a2 - 0.5 * np.sqrt((-dd + rL + rR) * (dd + rL - rR) * (dd - rL + rR) * (dd + rL + rR))
    lo, hi = abs(rL - rR), rL + rR
    for _ in range(200):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if lens(mid) > target else (lo, mid)
    dd = (lo + hi) / 2; cx, cy = g["vc"]
    xl, xr_ = cx - (dd + rL + rR) / 2 + rL, cx + (dd + rL + rR) / 2 - rR
    ov.add_patch(Circle((xl, cy), rL, facecolor=V_REAL, alpha=0.5, edgecolor="none")); ov.add_patch(Circle((xr_, cy), rR, facecolor=V_PRED, alpha=0.5, edgecolor="none"))
    T(((xl - rL) + (xr_ - rR)) / 2, cy, f"{a - k}", va="center", fontweight="bold", color=FRAME)
    T(((xr_ - rR) + (xl + rL)) / 2, cy, f"{k}", va="center", fontweight="bold", color=FRAME)
    T(((xl + rL) + (xr_ + rR)) / 2, cy, f"{b_ - k}", va="center", fontweight="bold", color=FRAME)
    T(g["vreal"][0], g["vreal"][1], "Real Downregulated", ha="left", color=T_REAL); T(g["vpred"][0], g["vpred"][1], "Predicted Downregulated", ha="left", color=T_PRED)
    T(g["vp"][0], g["vp"][1], sci3(pv), ha="left")
    # ---- d: scatter + marginal histograms
    axm, axx, axy = axes_at(fig, g["d_main"]), axes_at(fig, g["d_hx"]), axes_at(fig, g["d_hy"])
    axm.scatter(yt, yp, s=2.2, color=SC_COL, alpha=0.6, linewidths=0, rasterized=True)
    sl, ic = np.polyfit(yt, yp, 1); xx = np.array([yt.min(), yt.max()])
    axm.plot(xx, sl * xx + ic, color=INK, lw=1.72, solid_capstyle="butt")
    axm.set_xlim(*g["d_xl"]); axm.set_ylim(*g["d_yl"]); axm.set_xticks(range(7)); axm.set_yticks(range(7))
    axm.text(g["d_txt"][0], g["d_txt"][1], f"r = {r_:.4f}", transform=ov.transData, va="top", ha="left", color=INK)
    axm.text(g["d_txt"][0], g["d_txt"][1] + 6.4, sci(p_r), transform=ov.transData, va="top", ha="left", color=INK)
    bins = 40
    axx.hist(yt, bins=bins, color=HX_COL, edgecolor="#9fb0a2", linewidth=0.2); axx.set_xlim(*g["d_xl"]); axx.set_xticks([])
    axy.hist(yp, bins=bins, orientation="horizontal", color=HY_COL, edgecolor="#93aebe", linewidth=0.2); axy.set_ylim(*g["d_yl"]); axy.set_yticks([])
    cmax = np.histogram(yt, bins=bins)[0].max(); hstep = 500 if cmax > 400 else 100 if cmax > 80 else 20
    axx.set_ylim(0, cmax * 1.08); axx.set_yticks([0, hstep] if hstep < cmax * 1.08 else [0])
    rmax = np.histogram(yp, bins=bins)[0].max(); vstep = 1000 if rmax > 1000 else 500 if rmax > 400 else 100 if rmax > 80 else 20
    axy.set_xlim(0, max(rmax * 1.05, vstep * 1.02)); axy.set_xticks([0, vstep])
    T(g["d_xlab"][0], g["d_xlab"][1], "Real Protein Abundance")
    T(g["d_ylab"], (g["d_main"][1] + g["d_main"][3]) / 2, "Predicted Protein Abundance", rotation=90, va="center")
    # ---- e: boxplot of deviations (one-sided Welch)
    axe = axes_at(fig, g["e_frame"])
    fx0, fx1 = g["e_frame"][0], g["e_frame"][2]
    xpos = [(x - fx0) / (fx1 - fx0) for x in g["e_x"]]; wid = g["e_w"] / (fx1 - fx0)
    bp = axe.boxplot([dev_rna, dev_pred], positions=xpos, widths=wid, patch_artist=True, showfliers=False, whis=0.365)
    for patch, col in zip(bp["boxes"], (BOX1, BOX2)):
        patch.set_facecolor(col); patch.set_edgecolor("none")
    for ln in bp["medians"]: ln.set_color(INK); ln.set_linewidth(g["e_med"])
    for ln in bp["whiskers"] + bp["caps"]: ln.set_color(INK); ln.set_linewidth(0.76)
    for cap in bp["caps"]:
        xd = cap.get_xdata(); m_ = xd.mean(); cap.set_xdata([m_ - wid * 0.15, m_ + wid * 0.15])
    top = max(c.get_ydata().max() for c in bp["caps"])
    ylo, yhi = g["e_yl"]
    if top > yhi - 0.12: yhi = top + 0.13; ylo = -0.055 * yhi            # extend the axis only if the new whiskers do not fit
    axe.set_xlim(0, 1); axe.set_ylim(ylo, yhi); axe.set_xticks([])
    for xc_, lab in zip(g["e_lab"], ["|RNA-seq - Real|", "|Predicted Protein - Real|"]): T(xc_, g["e_laby"], lab)
    axe.set_yticks(np.round(np.arange(0, yhi - 0.03, 0.2), 1)); axe.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))
    axe.tick_params(axis="x", length=0, pad=1.5)
    yb = top + 0.035 * (yhi - ylo); hb = 0.025 * (yhi - ylo)
    axe.plot([xpos[0], xpos[0], xpos[1], xpos[1]], [yb, yb + hb, yb + hb, yb], color=INK, lw=0.61)
    axe.text(np.mean(xpos), yb + hb + 0.004 * (yhi - ylo), sci(p_e, "="), ha="center", va="bottom", color=INK)
    T(g["e_ylab"], (g["e_frame"][1] + g["e_frame"][3]) / 2, "Deviation from Real Protein Abundance", rotation=90, va="center")
    # ---- f: UpSet (RNA-seq)
    x0, y0, x1, y1 = g["box"]; ymax = max(counts) * 1.15; sy = (y1 - y0) / ymax
    ov.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=FRAME, lw=0.8))
    step = nice_step(ymax)
    for v in np.arange(0, ymax, step):
        yy = y1 - v * sy; ov.plot([x0 - 0.7, x0], [yy, yy], color="#343536", lw=0.8); T(x0 - 3.3, yy, f"{int(v)}", ha="right", va="center", color=TICK)
    T(g["ylab_x"], (y0 + y1) / 2, "Intersection Size", rotation=90, va="center", color=FRAME)
    for xc, n in zip(g["colx"], counts):
        ov.add_patch(Rectangle((xc - 2.4, y1 - n * sy), 4.8, n * sy, facecolor=BARLAB, edgecolor="none"))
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
    sst = next(s_ for s_ in (50, 100, 200, 250, 500, 1000, 2000) if s_ * ss >= 9.5)
    for v in np.arange(0, smax + 1, sst):
        xx_ = g["setr"] - v * ss
        if xx_ < g["setax_l"] - 0.5: continue
        ov.plot([xx_, xx_], [g["setaxis_y"], g["setaxis_y"] + 0.6], color="#343536", lw=0.8); T(xx_, g["setaxis_y"] + 1.3, f"{int(v)}", color=TICK)
    T((g["setax_l"] + g["setr"]) / 2 + 2, g["setaxis_y"] + 8.1, "Set Size", color=FRAME)
    fig.savefig(OUT / f"{fig_name}_cf_overlay.pdf", format="pdf", transparent=True, dpi=600); plt.close(fig)
    # ---- whole page: published page with a-f redacted, revised a/b overlay + new c-f overlay
    doc = fitz.open(); doc.insert_pdf(fitz.open(SUPP), from_page=cfg["pg"], to_page=cfg["pg"]); page = doc[0]
    for r in g["redact_ab"] + g["redact"]:
        page.add_redact_annot(fitz.Rect(*r), fill=(1, 1, 1))
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED, text=fitz.PDF_REDACT_TEXT_REMOVE)
    page.show_pdf_page(page.rect, fitz.open(AB / f"{fig_name}_ab_overlay.pdf"), 0)
    page.show_pdf_page(page.rect, fitz.open(OUT / f"{fig_name}_cf_overlay.pdf"), 0)
    doc.save(OUT / f"{fig_name}.pdf", garbage=4, deflate=True)
    page.get_pixmap(dpi=200).save(OUT / f"{fig_name}.png")
    print(fig_name, rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT / "S23_cf_stats.csv", index=False)
