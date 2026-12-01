"""Response Figures R2, R3, R7 in the style of Figure R1: R², Pearson r, Spearman r, cosine similarity; RECIPE vs Ribo-seq
(calibrated on the training proteins); bars = mean ± SD over five seeds, dots = seeds; two-sided paired t-test over seeds
(same split and initialisation), italic P where P < 0.05, NA otherwise; Arial (fallback Liberation Sans).
Usage: fig_four_metrics.py R2|R3|R7 OUT_DIR"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ttest_rel  # noqa: E402

WHICH, OUT = sys.argv[1], Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
RES = Path("/scratch/luyingsu/recipe/revision/server_b/results")
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "mathtext.fontset": "custom",
                     "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "pdf.fonttype": 42, "font.size": 7,
                     "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False})
METRICS = (("r2", r"$R^2$"), ("pearson", r"Pearson $r$"), ("spearman", r"Spearman $r$"), ("cosine", "Cosine similarity"))
COL = {"RECIPE": "#2a78d6", "Ribo-seq": "#eb6834"}


def ptxt(p):
    if not np.isfinite(p) or p >= 0.05:
        return "NA"
    if p >= 1e-3:
        return r"$\mathit{P}$ =" + "\n" + f"{p:.2g}"
    m, e = f"{p:.1e}".split("e")
    return r"$\mathit{P}$ =" + "\n" + rf"{m} × 10$^{{{int(e)}}}$"


def panel(ax, groups, d, metric, ylab):
    """groups: list of (label, sub-dataframe) ; bars RECIPE / Ribo-seq per group"""
    xs, stats = [], []
    for g, (glab, s) in enumerate(groups):
        piv = s.pivot_table(index="seed", columns="method", values=metric)
        for k, m in enumerate(("RECIPE", "Ribo-seq")):
            x = g * 2.6 + k
            ax.bar(x, piv[m].mean(), yerr=piv[m].std(ddof=1), color=COL[m], width=0.8, label=m if g == 0 else None,
                   error_kw={"elinewidth": 0.6, "capsize": 1.5, "capthick": 0.6})
            ax.scatter(np.full(len(piv), x), piv[m], s=3, color="#0b0b0b", zorder=3, linewidths=0)
        p = ttest_rel(piv["RECIPE"], piv["Ribo-seq"]).pvalue
        top = max((piv.mean() + piv.std(ddof=1)).max(), piv.max().max())
        stats.append((g * 2.6 + 0.5, top, ptxt(p))); xs.append((g * 2.6 + 0.5, glab))
        d.append({"group": glab, "metric": metric, "RECIPE_mean": piv["RECIPE"].mean(), "RECIPE_sd": piv["RECIPE"].std(ddof=1),
                  "Ribo_mean": piv["Ribo-seq"].mean(), "Ribo_sd": piv["Ribo-seq"].std(ddof=1), "P": p, "label": ptxt(p)})
    lo = min(0, min(b.get_height() for b in ax.patches)); hi = max(t for _, t, _ in stats); span = hi - lo
    for x, t, lab in stats:
        ax.plot([x - 0.5, x - 0.5, x + 0.5, x + 0.5], [t + 0.04 * span, t + 0.07 * span, t + 0.07 * span, t + 0.04 * span], lw=0.5, color="black")
        ax.text(x, t + 0.09 * span, lab, ha="center", va="bottom", fontsize=5, linespacing=1.0)
    ax.set_ylim(lo, hi + 0.38 * span)
    ax.set_xticks([x for x, _ in xs], [l for _, l in xs]); ax.set_ylabel(ylab)


rows = []
if WHICH == "R2":
    df = pd.read_csv(RES / ("figR2_partial_low15_withrandomtest" + __import__("os").environ.get("FIG_SUFFIX", "")) / "metrics_long.csv")
    df = df[(df.cond == "KD") & (df.set == "all_test")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1))
    for ax, (m, lab) in zip(axes, METRICS):
        panel(ax, [("Human\n(HEK293T)", df[df.species == "human"]), ("Mouse\n(C18-4)", df[df.species == "mouse"])], rows, m, lab)
elif WHICH == "R3":
    df = pd.read_csv(RES / ("figR3_partial_depth" + __import__("os").environ.get("FIG_SUFFIX", "")) / "metrics_long.csv")
    df = df[(df.cond == "KD") & (df.set == "all_test")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1))
    for ax, (m, lab) in zip(axes, METRICS):
        panel(ax, [(f"{ng} ng", df[df.depth_ng == ng]) for ng in (500, 100, 20)], rows, m, lab)
        ax.set_xlabel("Proteins lost at injection amount", fontsize=6)
elif WHICH == "R7":
    df = pd.read_csv(RES / ("figR7_opencell_heldout" + __import__("os").environ.get("FIG_SUFFIX", "")) / "metrics_long.csv")
    fig, axes = plt.subplots(1, 4, figsize=(5.6, 2.1))
    for ax, (m, lab) in zip(axes, METRICS):
        panel(ax, [("OpenCell\ntest proteins", df)], rows, m, lab)
axes[0].legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(0, 1.32), ncol=2)
fig.tight_layout(w_pad=1.0)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"Fig{WHICH}_four_metrics.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight")
pd.DataFrame(rows).to_csv(OUT / f"Fig{WHICH}_four_metrics_stats.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string())
