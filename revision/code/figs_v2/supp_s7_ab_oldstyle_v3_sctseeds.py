"""T18 v3 (1 Dec, user 30 Nov: RECIPE seeds = the scTranslator seeds 0, 5, 12, 1105 + 1 for the unrecorded seed; legends unchanged).
Known model: seed 0 -> seed0_restart2000 (as v2); seed 1 collapsed too -> restart rule seed + 1000, then + 2000 (first non-collapsed).
Unknown model: seeds 0, 5, 12, 1105, 1. Everything else as v2:
T18 v2 (30 Nov): as supp_s7_ab_oldstyle.py, panel b y axis extended to 0.857 (published 0.807) so that the P label does not overlap the title.
T18 (30 Nov, user): Supplementary Fig. S7a/b (RNA-seq benchmark, HEK293T) redrawn in the style and at the position of the original panels
(recipe_supplementary.pdf PDF page 7), RECIPE re-run on the original network (user 30 Nov: the known-protein PPI changed; RECIPE only, seeds
0 8 12 24 48). c/d (single-cell) unchanged. Only RECIPE changes; the baselines are the author's values (benchmark_code/
sctranslator_known_scrna_benchmark/plot_benchmark_panels_s6ab.py, S6A / S6B = published S7a / S7b), drawn as the author's script: boxes of the
positive values (whis 1.5, no fliers), one-sided Welch t-test of RECIPE vs the method with the next-highest mean (ns, P >= 0.05).
- a: known-protein RNA-seq model (code/rebuttal/s7_rnaseq_recipe_known.py; notebook 2511RNASEQ预测已知.ipynb), trained on all proteins of
  DDX20-NC (a293T-NC2 -> NC3), evaluated on all 7,132 proteins in DDX20-KD (a293T-KD2 -> KD3). Seeds 0 8 12 24 48; seed 0 collapsed at
  initialisation (training R^2 never above its start, NaN metrics), replaced by its restart with seed 2000 (results/.../seed0_restart2000).
- b: unknown-protein RNA-seq model (code/rebuttal/s7_rnaseq_recipe.py), KD values of the held-out test proteins (8.3 %, n = 595), seeds
  0 8 12 24 48.
Outputs (OUT_DIR): S7.pdf / S7.png (whole page), S7_ab_overlay.pdf, S7_ab_values.csv, S7_ab_pvalues.csv.
Usage: supp_s7_ab_oldstyle.py OUT_DIR"""
import json, math, sys, warnings
from pathlib import Path
import fitz
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
R = Path("/scratch/luyingsu/recipe"); RES = R / "revision/server_b/results"
SUPP = R / "recipe_supplementary.pdf"
def _ok(d):
    m = json.load(open(RES / "s7_rnaseq_recipe_known_oldppi" / d / "metrics.json"))["S7a_KD_all"]
    return m["pearson_r"] == m["pearson_r"] and m["R2"] > 0  # not collapsed (NaN r / constant output)
SEED1 = next(d for d in ("seed1_restart1001", "seed1_restart2001") if (RES / "s7_rnaseq_recipe_known_oldppi" / d / "metrics.json").exists() and _ok(d))
KNOWN = {0: "seed0_restart2000", 5: "seed5", 12: "seed12", 1105: "seed1105", 1: SEED1}
UNKNOWN = {s: f"seed{s}" for s in (0, 5, 12, 1105, 1)}
print("known runs:", KNOWN)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 5.35,
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic"})
W, H = 612.0, 792.0
INK = "#231f20"
METHODS = ["RECIPE", "sctranslator", "VanillaNN", "KRR-new", "XGBoost", "RF", "SVM"]
COL = {"RECIPE": (0.681, 0.64, 0.696), "sctranslator": (0.465, 0.69, 0.776), "VanillaNN": (0.333, 0.503, 0.61), "KRR-new": (0.631, 0.472, 0.652),
       "XGBoost": (0.511, 0.533, 0.693), "RF": (0.851, 0.798, 0.422), "SVM": (0.418, 0.697, 0.31)}     # rendered colours of the published panels
METRICS = [("Pearson R", "pearson_r"), ("Spearman R", "spearman_r"), ("R2", "R2")]
# author's baseline values (plot_benchmark_panels_s6ab.py; S6A = S7a, S6B = S7b), RECIPE replaced below
BASE = {"a": {"Pearson R": {"sctranslator": [0.9261, 0.9153, 0.9299, 0.9407, 0.9213], "VanillaNN": [0.6126, 0.6128, 0.6126, 0.6128, 0.6128],
                            "KRR-new": [0.6109] * 5, "XGBoost": [0.6010] * 5, "RF": [0.6090, 0.6110, 0.6080, 0.6090, 0.6100], "SVM": [0.6140] * 5},
              "Spearman R": {"sctranslator": [0.8371, 0.7556, 0.8042, 0.7979, 0.8180], "VanillaNN": [0.5465, 0.5464, 0.5461, 0.5465, 0.5465],
                             "KRR-new": [0.5466] * 5, "XGBoost": [0.5380] * 5, "RF": [0.5470, 0.5470, 0.5450, 0.5460, 0.5460], "SVM": [0.5490] * 5},
              "R2": {"sctranslator": [0.7536, 0.8090, 0.8513, 0.8537, 0.7866], "VanillaNN": [0.3751, 0.3753, 0.3751, 0.3754, 0.3753],
                     "KRR-new": [0.3731] * 5, "XGBoost": [0.3600] * 5, "RF": [0.3690, 0.3730, 0.3670, 0.3700, 0.3710], "SVM": [0.3660] * 5}},
        "b": {"Pearson R": {"sctranslator": [np.nan] * 5, "VanillaNN": [0.5650, 0.5973, 0.6635, 0.5861, 0.6791], "KRR-new": [0.5881, 0.5894, 0.6222, 0.5858, 0.5798],
                            "XGBoost": [0.5830, 0.6050, 0.6560, 0.5420, 0.5840], "RF": [0.6080, 0.6260, 0.6510, 0.5570, 0.5940], "SVM": [0.5980, 0.6390, 0.6600, 0.5650, 0.6030]},
              "Spearman R": {"sctranslator": [np.nan] * 5, "VanillaNN": [0.4842, 0.4946, 0.5622, 0.5490, 0.6097], "KRR-new": [0.5246, 0.5005, 0.5457, 0.5296, 0.5153],
                             "XGBoost": [0.4800, 0.5360, 0.5560, 0.4700, 0.4690], "RF": [0.4990, 0.5460, 0.5620, 0.4770, 0.4700], "SVM": [0.4930, 0.5490, 0.5620, 0.4940, 0.4780]},
              "R2": {"sctranslator": [np.nan] * 5, "VanillaNN": [0.3169, 0.3545, 0.4293, 0.3368, 0.4504], "KRR-new": [0.3458, 0.3469, 0.3845, 0.3428, 0.3352],
                     "XGBoost": [0.3400, 0.3660, 0.4200, 0.2750, 0.3400], "RF": [0.3690, 0.3910, 0.4170, 0.2960, 0.3520], "SVM": [0.3490, 0.4030, 0.4290, 0.2930, 0.3490]}}}
PUB_RECIPE = {"a": {"Pearson R": [0.9791, 0.9791, 0.9716, 0.9785, 0.9757], "Spearman R": [0.9604, 0.9614, 0.9489, 0.9592, 0.9561], "R2": [0.9558, 0.9559, 0.9418, 0.9545, 0.9496]},
              "b": {"Pearson R": [0.7359, 0.6844, 0.7336, 0.7043, 0.7248], "Spearman R": [0.6669, 0.6529, 0.6766, 0.6566, 0.6588], "R2": [0.5400, 0.4677, 0.5364, 0.4899, 0.5246]}}
# geometry of the published panels (page pt, top-left origin)
G = {"a": dict(fx=[(93.8, 158.8), (164.0, 228.9), (234.1, 299.1)], fy=(90.1, 187.2), yl=(0.321, 1.0775), yt=np.round(np.arange(0.4, 1.001, 0.1), 1), tick_x=90.7),
     "b": dict(fx=[(333.8, 398.3), (403.4, 467.9), (473.0, 537.5)], fy=(90.1, 186.5), yl=(0.2504, 0.8568), yt=np.round(np.arange(0.3, 0.801, 0.1), 1), tick_x=330.7)}  # v2: top +0.05 (new RECIPE max 0.761; P label clear of the subplot title)
REDACT = [(81.5, 90.0, 300.5, 187.6), (321.5, 90.0, 539.0, 187.6)]
OFF0, STEP, BW = 5.95, 8.85, 5.4

vals = {"a": {}, "b": {}}
rec_rows = []
for p_, (src, sub, key) in {"a": ("s7_rnaseq_recipe_known_oldppi", KNOWN, "S7a_KD_all"),
                            "b": ("s7_rnaseq_recipe_oldppi", UNKNOWN, "S7b_KD_test")}.items():
    ms = {s: json.load(open(RES / src / d / "metrics.json"))[key] for s, d in sub.items()}
    for mname, mk in METRICS:
        vals[p_][mname] = {"RECIPE": [ms[s][mk] for s in sub], **BASE[p_][mname]}
    for s, d in sub.items():
        rec_rows.append({"panel": p_, "seed": s, "run": f"{src}/{d}", "n": ms[s]["n"], **{mn: ms[s][mk] for mn, mk in METRICS}})
pd.DataFrame(rec_rows).to_csv(OUT / "S7_ab_values.csv", index=False)


def welch_greater(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float); x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    if x.size < 2 or y.size < 2: return math.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); st, p2 = stats.ttest_ind(x, y, equal_var=False)
    return p2 / 2 if st > 0 else 1 - p2 / 2


def ptxt(p):
    if not np.isfinite(p) or p >= 0.05: return "ns"
    m, e = f"{p:.2e}".split("e"); m = m.rstrip("0").rstrip(".")
    return rf"$\mathit{{P}}$ = {m}×10$^{{{int(e)}}}$"


fig = plt.figure(figsize=(W / 72, H / 72)); fig.patch.set_alpha(0)
ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W); ov.set_ylim(H, 0); ov.axis("off"); ov.patch.set_alpha(0)
prow = []
for p_, g in G.items():
    y0, y1 = g["fy"]; lo, hi = g["yl"]; Y = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)  # noqa: E731
    for j, (mname, _) in enumerate(METRICS):
        fx0, fx1 = g["fx"][j]
        ov.add_patch(plt.Rectangle((fx0, y0), fx1 - fx0, y1 - y0, fill=False, edgecolor=INK, lw=0.61))
        if j == 0:
            for t in g["yt"]:
                ov.plot([fx0 - 1.8, fx0], [Y(t)] * 2, color=INK, lw=0.61); ov.text(g["tick_x"], Y(t), f"{t:.1f}", ha="right", va="center", color=INK)
        for i, m in enumerate(METHODS):
            xc = fx0 + OFF0 + STEP * i; col = COL[m]
            v = np.asarray(vals[p_][mname][m], float); v = v[np.isfinite(v) & (v > 0)]
            if v.size == 0:                                     # sctranslator in b: values < 0 (published blue circle)
                ov.text(xc, Y(lo) - 13.0, "o", ha="center", va="center", color=col, fontsize=5.35); continue
            q1, med, q3 = np.percentile(v, [25, 50, 75]); iqr = q3 - q1
            wl, wh = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()
            ov.add_patch(plt.Rectangle((xc - BW / 2, Y(q3)), BW, max(Y(q1) - Y(q3), 0.05), facecolor=col, edgecolor=col, lw=0.61))
            ov.plot([xc - BW / 2, xc + BW / 2], [Y(med)] * 2, color=col, lw=0.69)
            for a_, b_ in ((wl, q1), (q3, wh)):
                if Y(a_) - Y(b_) > 0.01: ov.plot([xc, xc], [Y(a_), Y(b_)], color=col, lw=0.61)
            for w_ in (wl, wh): ov.plot([xc - 1.35, xc + 1.35], [Y(w_)] * 2, color=col, lw=0.61)
        # bracket: RECIPE vs runner-up (highest mean among the other methods)
        means = {m: np.nanmean([x for x in vals[p_][mname][m] if np.isfinite(x) and x > 0]) for m in METHODS[1:]
                 if any(np.isfinite(x) and x > 0 for x in vals[p_][mname][m])}
        ru = max(means, key=means.get); pv = welch_greater(vals[p_][mname]["RECIPE"], vals[p_][mname][ru])
        prow.append({"panel": p_, "metric": mname, "RECIPE_mean": float(np.mean(vals[p_][mname]["RECIPE"])), "comparison": ru, "comparison_mean": means[ru],
                     "test": "one-sided Welch t-test (RECIPE greater)", "P": pv,
                     "published_RECIPE_mean": float(np.mean(PUB_RECIPE[p_][mname])),
                     "published_P": welch_greater(PUB_RECIPE[p_][mname], vals[p_][mname][ru])})
        i_ru = METHODS.index(ru); xa, xb = fx0 + OFF0, fx0 + OFF0 + STEP * i_ru
        top = min(Y(max(vals[p_][mname]["RECIPE"])), Y(max(x for x in vals[p_][mname][ru] if np.isfinite(x))))
        yb = top - 1.6; yt_ = yb - 2.2
        ov.plot([xa, xa, xb, xb], [yb, yt_, yt_, yb], color=INK, lw=0.344)
        ov.text(xa - 5.2 if ptxt(pv) != "ns" else (xa + xb) / 2, yt_ - 0.5, ptxt(pv), ha="left" if ptxt(pv) != "ns" else "center", va="bottom", color=INK)
fig.savefig(OUT / "S7_ab_overlay.pdf", format="pdf", transparent=True); plt.close(fig)
pd.DataFrame(prow).to_csv(OUT / "S7_ab_pvalues.csv", index=False)
doc = fitz.open(); doc.insert_pdf(fitz.open(SUPP), from_page=6, to_page=6); page = doc[0]
for r in REDACT:
    page.add_redact_annot(fitz.Rect(*r), fill=(1, 1, 1))
page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED, text=fitz.PDF_REDACT_TEXT_REMOVE)
page.show_pdf_page(page.rect, fitz.open(OUT / "S7_ab_overlay.pdf"), 0)
doc.save(OUT / "S7.pdf", garbage=4, deflate=True); page.get_pixmap(dpi=200).save(OUT / "S7.png")
print(pd.DataFrame(prow).to_string()); print(pd.DataFrame(rec_rows).to_string())
