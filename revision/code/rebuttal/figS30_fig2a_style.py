"""T18 (14 Dec, user: "Supplementary Fig. S30 也改成类似于我们figure2a的带回归线的散点图"). S30 redrawn in the style of Figure 2a
(code/figs_v2/fig2_oldstyle.py): purple scatter, black least-squares regression line, green top / blue right marginal histograms,
1.5-pt frames, 'r = ' and italic P (two-sided Pearson). Real (OpenCell) abundance on x, predicted on y, as Figure 2a.
Data and the protein set are those of figs_v5_v9.py fig_r9() (results/v2_reruns/base/undetected_public_validation_oldppi_20261130):
the 3,936 proteins that our MS did not detect, with Ribo-seq signal (rNC2 > 0) and an OpenCell log2 iBAQ. RECIPE = mean of five models
(original PPI network). Spearman r and its bootstrap CI (2,000 resamples, rng 0) are recomputed and written to the stats file.
Usage: figS30_fig2a_style.py OUT_DIR"""
import sys
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
SB = Path("/scratch/luyingsu/recipe/revision/server_b")
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"],
                     "font.size": 8, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                     "mathtext.bf": "Liberation Sans:bold", "axes.linewidth": 1.5, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5})
INK = "#231f20"; SCAT, HISTX, HISTY = "#C3ABC1", "#A7BDA9", "#A3C0D2"   # Figure 2a colours


def sci(p):
    if p < 1e-300:
        return r"$\mathit{P}$ < 1×10$^{-300}$"
    m, e = f"{p:.2e}".split("e")
    return rf"$\mathit{{P}}$ = {float(m):.2f}×10$^{{{int(e)}}}$"


def nice(m):
    e = 10 ** np.floor(np.log10(m)); return max(c * e for c in (1, 2, 2.5, 5, 10) if c * e <= m)


t = pd.read_csv(SB / "results/v2_reruns/base/undetected_public_validation_oldppi_20261130/node_table_with_predictions.csv")
q = t[(t.status == "MS-undetected") & (t.rNC2 > 0)].dropna(subset=["opencell_log2_ibaq"])
y = q.opencell_log2_ibaq.to_numpy(); a, b = q.recipe_pred_mean.to_numpy(), q.ribo_log2.to_numpy()
rng = np.random.default_rng(0); boots = []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y)); boots.append((spearmanr(a[i], y[i])[0], spearmanr(b[i], y[i])[0]))
boots = np.array(boots)

fig = plt.figure(figsize=(6.6, 3.1)); rows = []
for k, (x_pred, name, ylab) in enumerate(((a, "RECIPE", "Predicted Protein Abundance (RECIPE)"), (b, "Ribo-seq", "Ribo-seq (log$_2$)"))):
    x0 = 0.07 + k * 0.5
    sc = fig.add_axes([x0, 0.13, 0.30, 0.56]); hx = fig.add_axes([x0, 0.72, 0.30, 0.15]); hy = fig.add_axes([x0 + 0.315, 0.13, 0.07, 0.56])
    r, p = pearsonr(y, x_pred); rho = spearmanr(y, x_pred)[0]
    sc.scatter(y, x_pred, s=5, color=SCAT, alpha=0.7, linewidths=0, rasterized=True)
    kk, b0 = np.polyfit(y, x_pred, 1)
    px, py = 0.04 * np.ptp(y), 0.04 * np.ptp(x_pred)
    sc.set_xlim(y.min() - px, y.max() + px); sc.set_ylim(x_pred.min() - py, x_pred.max() + py)
    xs = np.array([max(y.min(), (sc.get_ylim()[0] - b0) / kk), y.max()]); sc.plot(xs, kk * xs + b0, color=INK, lw=1.4)  # clipped to the axes
    sc.xaxis.set_major_locator(MaxNLocator(nbins=6)); sc.yaxis.set_major_locator(MaxNLocator(nbins=6))
    sc.text(0.05, 0.96, f"r = {r:.4f}", transform=sc.transAxes, va="top", fontsize=8)
    sc.text(0.05, 0.87, sci(p), transform=sc.transAxes, va="top", fontsize=7.7)
    sc.text(0.05, 0.78, f"n = {len(y):,}", transform=sc.transAxes, va="top", fontsize=8)
    sc.set_xlabel("Real Protein Abundance (OpenCell log$_2$ iBAQ)"); sc.set_ylabel(ylab)
    hx.hist(y, bins=40, color=HISTX, edgecolor="#8FA791", linewidth=0.3); hx.set_xlim(sc.get_xlim()); hx.set_xticks([])
    hy.hist(x_pred, bins=40, orientation="horizontal", color=HISTY, edgecolor="#86A6BA", linewidth=0.3); hy.set_ylim(sc.get_ylim()); hy.set_yticks([])
    hx.set_yticks([0, nice(hx.get_ylim()[1])]); hy.set_xticks([0, nice(hy.get_xlim()[1])])
    for ax_ in (sc, hx, hy):
        for s in ax_.spines.values():
            s.set_linewidth(1.5); s.set_color(INK)
        ax_.tick_params(labelsize=7.5, pad=1, length=2)
    hx.set_title(f"{name} vs Real Protein Abundance\n(proteins undetected by our MS)", fontsize=8, pad=4)
    fig.text(x0 - 0.06, 0.96, "ab"[k], fontsize=11, fontweight="bold", va="top")
    rows.append({"method": name, "n": len(y), "pearson": r, "pearson_P": p, "slope": kk, "intercept": b0, "spearman": rho,
                 "spearman_ci_low": np.percentile(boots[:, k], 2.5), "spearman_ci_high": np.percentile(boots[:, k], 97.5)})
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"FigS30_fig2a_style.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
pd.DataFrame(rows).to_csv(OUT / "FigS30_fig2a_style_stats.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
