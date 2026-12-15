"""T18 (14 Dec, user: "用Rorqual版，按顺序做"): Figure 7 with the final single-cell benchmark (Rorqual 12 Dec, results/fig7_bench/final).
Copy of fig7_oldstyle.py; a-d unchanged except the panel titles (held-out instead of unmeasured proteins, R2 C4). The old e (single-cell,
all genes incl. training genes) is removed; the old f is replaced by e: HEK293T single-cell Ribo-seq, Pearson r of the Rich pseudo-bulk on
the 507 test genes, 10 gene splits (each the mean of 10 seeds) for RECIPE (r4L1, k = 3), its two ablations, the input pseudo-bulk without a
model, five gene-level and five per-cell baselines and scTranslator (author protocol, 10-seed ensemble); paired two-sided Wilcoxon over splits.
Original docstring of fig7_oldstyle.py:
T18 (10 Dec, user: "改成之前的风格排版"): revised Figure 7 a-f redrawn on one canvas in the layout of the published Figure 7
(code/riboseq_figure7banchmark.pdf: 633.59 pt wide; per panel three 84.65 x 118.3 pt axes 6.7 pt apart; columns at x = 30.4 / 355.5 pt;
rows at y = 21.3 / 194.5 / 353.2 pt from the top; boxed legend row (0.5 pt) between rows 1 and 2; bold 11 pt panel letters; 7 pt tick
labels, 6.8 pt titles, upright "Pearson r"; 6.6 pt method markers under the axes). Positions were read from the published PDF.
Data unchanged:
  a-d  exactly as fig7_panels_v9_sctseeds.py (its data part is executed: a/c RECIPE seeds 0 5 12 1105 1, b/d seeds 0-4; baselines =
       author's tables);
  e/f  RECIPE = rebuttal_v9/figs/Fig7/Fig7ef_RECIPE_runs.csv (Figure 6 chain scold_s15, stage-2 seeds 0 8 12 24 48), baselines =
       SC_BASE of rebuttal/fig7_benchmark_panels_v9.py (the author's hard-coded values).
Statistics as before (one-sided Welch t-test, RECIPE vs the method with the next-highest mean; values <= 0 not drawn, open blue circle
when a method has none). The published g/h (C10 / SVEC single-cell RNA-seq) are not part of the revised figure and are not drawn; the
page ends below row e/f.
Usage: fig7_oldstyle.py OUT_DIR (new folder)"""
import ast, math, sys, tempfile, warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtransforms  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
SB = Path("/scratch/luyingsu/recipe/revision/server_b")
FINAL = SB / "results/fig7_bench/final/per_split.csv"  # Rorqual summarize_fig7_final.py
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)

# ---------- data: a-d from fig7_panels_v9_sctseeds.py (data part only), e/f baselines from fig7_benchmark_panels_v9.py ----------
src = (HERE / "fig7_panels_v9_sctseeds.py").read_text()
data_part = src[: src.index("allstats, recipe_rows = [], []")]
ns = {"__name__": "fig7_data"}
_argv = sys.argv; sys.argv = ["x", tempfile.mkdtemp()]
exec(compile(data_part, "fig7_panels_v9_sctseeds.py", "exec"), ns)
sys.argv = _argv
FIN = pd.read_csv(FINAL).set_index("split"); assert len(FIN) == 10

METHODS, COLORS = ns["METHODS"], ns["COLORS"]
MKEYS = ["Pearson R", "Spearman R", "R2"]

# ---------- style (published Figure 7) ----------
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"],
                     "font.size": 7, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                     "mathtext.bf": "Liberation Sans:bold", "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8})
MTITLE = {"Pearson R": "Pearson r", "Spearman R": "Spearman r", "R2": "R$^2$"}
MARKERS = {"RECIPE": "o", "sctranslator": "H", "VanillaNN": "*", "KRR-new": "_", "XGBoost": "<", "RF": "s", "SVM": "p"}
MSIZE = {"RECIPE": 6.6, "sctranslator": 6.4, "VanillaNN": 8.0, "KRR-new": 7.0, "XGBoost": 6.4, "RF": 6.0, "SVM": 6.8}
TXT = 6.8
W_PT = 633.587
AX_W, AX_H, AX_GAP = 84.65, 118.3, 6.7
COL_X = (30.4, 355.5)
TOP = 4.0  # margin so the top letters are not clipped
ROW_Y = tuple(TOP + y for y in (21.3, 194.5, 353.2))
H_PT = 489.0 + TOP + 18.0  # ends below row e (+18 pt for the method labels of e)
fig = plt.figure(figsize=(W_PT / 72, H_PT / 72))


def axes_at(x, y_top, w, h):
    return fig.add_axes([x / W_PT, 1 - (y_top + h) / H_PT, w / W_PT, h / H_PT])


def welch_greater(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 2 or y.size < 2:
        return math.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return stats.ttest_ind(x, y, equal_var=False, alternative="greater").pvalue


def ptext(p):
    if not np.isfinite(p):
        return "NA"
    if p >= 0.05:
        return "ns"
    m, e = f"{p:.2e}".split("e")
    return f"$P$ = {float(m):.2f}×10$^{{{int(e)}}}$"


def draw_marker(ax, x, m, y_pt):
    tr = mtransforms.offset_copy(ax.get_xaxis_transform(), fig=fig, y=y_pt, units="points")
    kw = dict(marker=MARKERS[m], markersize=MSIZE[m], color=COLORS[m], linestyle="none", clip_on=False, transform=tr)
    if m == "KRR-new":
        kw.update(markeredgewidth=2.7)
    else:
        kw.update(markeredgewidth=0)
    ax.plot([x], [0], **kw)


def panel(letter, col, row, vals, title, ylabel, ylim=None, broken=None):
    x0, y0 = COL_X[col], ROW_Y[row]
    pos = np.arange(len(METHODS)) * 0.82
    rows = []
    for j, k in enumerate(MKEYS):
        x = x0 + j * (AX_W + AX_GAP)
        if broken:
            top_h = AX_H * 4.5 / 5.5 - 1.2; bot_h = AX_H - top_h - 2.4
            axes = [axes_at(x, y0, AX_W, top_h), axes_at(x, y0 + top_h + 2.4, AX_W, bot_h)]
        else:
            axes = [axes_at(x, y0, AX_W, AX_H)]
        pv = {m: np.asarray(vals[m][k], float) for m in METHODS}
        pv = {m: v[np.isfinite(v) & (v > 0)] for m, v in pv.items()}
        for i, ax in enumerate(axes):
            series = [v if v.size else np.array([np.nan]) for v in pv.values()]
            bp = ax.boxplot(series, patch_artist=True, widths=0.5, positions=pos, showfliers=False)
            for n, m in enumerate(METHODS):
                c = COLORS[m]
                bp["boxes"][n].set(facecolor=c, edgecolor=c, linewidth=0.8); bp["medians"][n].set(color=c, linewidth=0.9)
                for wl in bp["whiskers"][2 * n:2 * n + 2] + bp["caps"][2 * n:2 * n + 2]:
                    wl.set(color=c, linewidth=0.8)
            lo, hi = (broken[i]) if broken else ylim
            ax.set_ylim(lo, hi); ax.set_xlim(pos[0] - 0.55, pos[-1] + 0.55); ax.set_xticks(pos, [""] * len(pos))
            ax.tick_params(axis="y", labelsize=7, length=2, pad=2); ax.tick_params(axis="x", length=0)
            if j:
                ax.tick_params(axis="y", labelleft=False)
        bottom = axes[-1]; blo, bhi = bottom.get_ylim()
        for n, m in enumerate(METHODS):
            if pv[m].size == 0 or np.all(pv[m] < blo):
                bottom.scatter(pos[n], blo + 0.06 * (bhi - blo) * (3.5 if broken else 1), s=11, facecolors="none",
                               edgecolors="#7FB9D2", linewidths=0.7, zorder=4, clip_on=False)
            draw_marker(bottom, pos[n], m, -8.0)
        if broken:
            axes[0].spines["bottom"].set_visible(False); axes[1].spines["top"].set_visible(False)
            kw = dict(marker=[(-1, -0.45), (1, 0.45)], markersize=5, linestyle="none", color="k", mec="k", mew=0.8, clip_on=False)
            axes[0].plot([0, 1], [0, 0], transform=axes[0].transAxes, **kw); axes[1].plot([0, 1], [1, 1], transform=axes[1].transAxes, **kw)
        top = axes[0]
        top.set_title(MTITLE[k], fontsize=TXT, pad=1.8)
        ranked = sorted(((pv[m].mean(), m) for m in METHODS[1:] if pv[m].size), reverse=True)
        if ranked and pv["RECIPE"].size >= 2:
            other = ranked[0][1]; p = welch_greater(pv["RECIPE"], pv[other])
            lo, hi = top.get_ylim(); yr = hi - lo
            ymax = max(np.nanmax(v) for v in pv.values() if v.size)
            yb = min(max(ymax + 0.03 * yr, lo + 0.12 * yr), hi - 0.10 * yr); h = 0.025 * yr
            x2 = pos[METHODS.index(other)]
            top.plot([pos[0], pos[0], x2, x2], [yb, yb + h, yb + h, yb], color="black", lw=0.45)
            # label above the bracket; to the right of the RECIPE box if the box reaches above the bracket
            xt = pos[0] + 0.32 if pv["RECIPE"].max() > yb + h else pos[0] - 0.25
            top.text(xt, yb + h + 0.012 * yr, ptext(p), ha="left", va="bottom", fontsize=7)
            rows.append({"panel": letter, "metric": k, "RECIPE_mean": pv["RECIPE"].mean(), "RECIPE_n": pv["RECIPE"].size,
                         "second_best": other, "second_best_mean": pv[other].mean(), "second_best_n": pv[other].size,
                         "P_one_sided_welch": p})
        if j == 0:
            top.set_ylabel(ylabel, fontsize=TXT, labelpad=3)
            if broken:
                top.yaxis.set_label_coords(-0.27, 1 - AX_H / 2 / top_h, transform=top.transAxes)
    # panel title (centred over the three axes) and letter, as in the published figure
    fig.text((x0 + (3 * AX_W + 2 * AX_GAP) / 2) / W_PT, 1 - (y0 - 21.0) / H_PT,
             title, ha="center", va="top", fontsize=TXT)
    fig.text((6.2 if col == 0 else 326.5) / W_PT, 1 - (y0 - 24.5) / H_PT, letter, ha="left", va="top", fontsize=11, fontweight="bold")
    return rows


def light(c, a):
    rgb = np.array(mpl.colors.to_rgb(c)); return tuple(1 - a * (1 - rgb))


SC_COLS = [  # (column, label, colour, group)
    ("RECIPE", "RECIPE", COLORS["RECIPE"], ""), ("RECIPE_noPPI", "no PPI\nfeature", light(COLORS["RECIPE"], 0.6), "RECIPE ablations"),
    ("RECIPE_noHead", "no head", light(COLORS["RECIPE"], 0.35), "RECIPE ablations"), ("NoModel", "no model\n(input)", "#BDBDBD", ""),
] + [(f"{m}_gene", lab, COLORS[c], "gene level") for m, lab, c in (("VanillaNN", "VanillaNN", "VanillaNN"), ("KRR", "KRR", "KRR-new"),
                                                                   ("XGBoost", "XGBoost", "XGBoost"), ("RF", "RF", "RF"), ("SVM", "SVM", "SVM"))] \
  + [(f"{m}_percell", lab, light(COLORS[c], 0.55), "per cell") for m, lab, c in (("VanillaNN", "VanillaNN", "VanillaNN"), ("KRR", "KRR", "KRR-new"),
                                                                                ("XGBoost", "XGBoost", "XGBoost"), ("RF", "RF", "RF"), ("SVM", "SVM", "SVM"))] \
  + [("scTranslator_ens10", "scTranslator", COLORS["sctranslator"], "")]


def panel_sc(letter, y0):
    x0, x1 = 30.4, 622.7; w = x1 - x0
    top_h = AX_H * 0.74 - 1.2; bot_h = AX_H - top_h - 2.4
    axes = [axes_at(x0, y0, w, top_h), axes_at(x0, y0 + top_h + 2.4, w, bot_h)]
    pos = np.arange(len(SC_COLS)); vals = [FIN[c].to_numpy(float) for c, *_ in SC_COLS]
    for ax, (lo, hi) in zip(axes, ((0.62, 0.90), (-0.10, 0.12))):
        bp = ax.boxplot(vals, patch_artist=True, widths=0.5, positions=pos, showfliers=False)
        for n, (_, _, c, _) in enumerate(SC_COLS):
            bp["boxes"][n].set(facecolor=c, edgecolor=c, linewidth=0.8); bp["medians"][n].set(color="#555555", linewidth=0.9)
            for wl in bp["whiskers"][2 * n:2 * n + 2] + bp["caps"][2 * n:2 * n + 2]:
                wl.set(color=c, linewidth=0.8)
        ax.set_ylim(lo, hi); ax.set_xlim(-0.6, pos[-1] + 0.6); ax.set_xticks(pos, [""] * len(pos))
        ax.tick_params(axis="y", labelsize=7, length=2, pad=2); ax.tick_params(axis="x", length=0)
    axes[1].axhline(0, color="#999999", lw=0.4, ls=":")
    axes[0].spines["bottom"].set_visible(False); axes[1].spines["top"].set_visible(False)
    kw = dict(marker=[(-1, -0.45), (1, 0.45)], markersize=5, linestyle="none", color="k", mec="k", mew=0.8, clip_on=False)
    axes[0].plot([0, 1], [0, 0], transform=axes[0].transAxes, **kw); axes[1].plot([0, 1], [1, 1], transform=axes[1].transAxes, **kw)
    axes[0].set_title("Pearson r (held-out genes, 10 gene splits)", fontsize=TXT, pad=1.8)
    axes[0].set_ylabel("HEK293T Single-cell Ribo-seq Datasets", fontsize=TXT, labelpad=3)
    axes[0].yaxis.set_label_coords(-0.036, 1 - AX_H / 2 / top_h, transform=axes[0].transAxes)
    # method labels and groups under the axes
    tr = mtransforms.offset_copy(axes[1].get_xaxis_transform(), fig=fig, y=-3.0, units="points")
    for n, (_, lab, _, _) in enumerate(SC_COLS):
        axes[1].text(pos[n], 0, lab, transform=tr, ha="center", va="top", fontsize=6.3, linespacing=0.95, clip_on=False)
    trg = mtransforms.offset_copy(axes[1].get_xaxis_transform(), fig=fig, y=-19.0, units="points")
    for g in ("RECIPE ablations", "gene level", "per cell"):
        idx = [n for n, s in enumerate(SC_COLS) if s[3] == g]
        axes[1].plot([pos[idx[0]] - 0.3, pos[idx[-1]] + 0.3], [0, 0], transform=trg, color="black", lw=0.5, clip_on=False)
        tr2 = mtransforms.offset_copy(axes[1].get_xaxis_transform(), fig=fig, y=-20.5, units="points")
        axes[1].text((pos[idx[0]] + pos[idx[-1]]) / 2, 0, g, transform=tr2, ha="center", va="top", fontsize=6.3, clip_on=False)
    # brackets: RECIPE vs the second-best method (no-PPI ablation) and vs the best baseline; paired two-sided Wilcoxon over splits
    rec = vals[0]; rows = []; ax = axes[0]; lo, hi = ax.get_ylim(); yr = hi - lo
    base = [n for n, s in enumerate(SC_COLS) if s[3] in ("gene level", "per cell", "") and n > 0]
    second = max(range(1, len(SC_COLS)), key=lambda n: vals[n].mean()); best_base = max(base, key=lambda n: vals[n].mean())
    for k, n in enumerate(dict.fromkeys((second, best_base))):
        p = stats.wilcoxon(rec, vals[n]).pvalue
        yb = max(v.max() for v in vals) + (0.03 + 0.17 * k) * yr; h = 0.025 * yr
        ax.plot([pos[0], pos[0], pos[n], pos[n]], [yb, yb + h, yb + h, yb], color="black", lw=0.45)
        ax.text((pos[0] + pos[n]) / 2, yb + h + 0.01 * yr, ptext(p), ha="center", va="bottom", fontsize=7)
        rows.append({"panel": letter, "metric": "Pearson R (test genes, split means)", "RECIPE_mean": rec.mean(), "RECIPE_n": rec.size,
                     "second_best": SC_COLS[n][0], "second_best_mean": vals[n].mean(), "second_best_n": vals[n].size,
                     "P_one_sided_welch": np.nan, "P_wilcoxon_paired_two_sided": p, "RECIPE_better_splits": int((rec > vals[n]).sum())})
    for n in range(1, len(SC_COLS)):
        rows.append({"panel": letter, "metric": "Pearson R (all methods)", "second_best": SC_COLS[n][0], "second_best_mean": vals[n].mean(),
                     "second_best_n": vals[n].size, "RECIPE_mean": rec.mean(), "RECIPE_n": rec.size,
                     "P_wilcoxon_paired_two_sided": stats.wilcoxon(rec, vals[n]).pvalue, "RECIPE_better_splits": int((rec > vals[n]).sum())})
    fig.text((x0 + w / 2) / W_PT, 1 - (y0 - 21.0) / H_PT, UNM, ha="center", va="top", fontsize=TXT)
    fig.text(6.2 / W_PT, 1 - (y0 - 24.5) / H_PT, letter, ha="left", va="top", fontsize=11, fontweight="bold")
    return rows


known_h, _ = ns["known_panel"]("human"); unknown_h, _ = ns["unknown_panel"]("human")
known_m, _ = ns["known_panel"]("mouse"); unknown_m, _ = ns["unknown_panel"]("mouse")
ALL = "Predicted Protein Abundance for All Proteins"; UNM = "Predicted Protein Abundance for Held-out Proteins"
R = []
R += panel("a", 0, 0, known_h, ALL, "HEK293T Bulk Ribo-seq", ylim=(0.3, 1.1))
R += panel("b", 1, 0, unknown_h, UNM, "HEK293T Bulk Ribo-seq", ylim=(0.25, 1.0))
R += panel("c", 0, 1, known_m, ALL, "C18 Bulk Ribo-seq", ylim=(0.3, 1.1))
R += panel("d", 1, 1, unknown_m, UNM, "C18 Bulk Ribo-seq", ylim=(0.25, 1.0))
R += panel_sc("e", ROW_Y[2])

# legend row (boxed, between rows 1 and 2), positions from the published figure
LEG_Y0, LEG_Y1 = TOP + 155.1, TOP + 168.9
fig.add_artist(Rectangle((29.2 / W_PT, 1 - LEG_Y1 / H_PT), (622.7 - 29.2) / W_PT, (LEG_Y1 - LEG_Y0) / H_PT, transform=fig.transFigure,
                         fill=False, linewidth=0.5, edgecolor="black"))
MK_X = {"RECIPE": 43.4, "sctranslator": 125.2, "VanillaNN": 213.2, "KRR-new": 288.9, "XGBoost": 366.8, "RF": 480.3, "SVM": 565.2}
TX_X = {"RECIPE": 55.1, "sctranslator": 134.1, "VanillaNN": 222.4, "KRR-new": 296.9, "XGBoost": 377.8, "RF": 491.3, "SVM": 576.4}
yc = 1 - (LEG_Y0 + LEG_Y1) / 2 / H_PT
for m in METHODS:
    fig.add_artist(Line2D([MK_X[m] / W_PT], [yc], transform=fig.transFigure, marker=MARKERS[m], markersize=MSIZE[m] * 0.82,
                          color=COLORS[m], linestyle="none", markeredgewidth=2.2 if m == "KRR-new" else 0))
    fig.text(TX_X[m] / W_PT, yc, m, ha="left", va="center", fontsize=TXT)

fig.savefig(OUT / "Fig7.pdf"); fig.savefig(OUT / "Fig7.png", dpi=300); plt.close(fig)
S = pd.DataFrame(R); S.to_csv(OUT / "Fig7_stats.csv", index=False)
pd.set_option("display.width", 200); print(S.round(6).to_string(index=False))
print("saved", OUT / "Fig7.pdf")
