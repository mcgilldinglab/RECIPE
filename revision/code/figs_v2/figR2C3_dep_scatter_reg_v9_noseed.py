# T18 copy (14 Dec, user: no specific seed in figures or text): panel titles without the seed number; data and settings unchanged.
# T18 copy (30 Nov, letter v9): Figure 2 Module B nbsl human seed 12 / mouse seed 7 (nbsl20_h12m7 inputs). Otherwise identical to figR2C3_dep_scatter_reg_orig3.py.
# T18 copy (10 Nov, user): S17 scatter only (RRHO removed), Figure 2 models (human seed 10, mouse seed 15; *_oldppi_orig3), and the
# identity line replaced by the least-squares regression line of predicted on measured log2FC over the DEPs. Otherwise identical to figR2C3_dep_rrho_oldppi_orig3.py.
# T18 copy (9 Nov, user): mouse Fig. 2 seed 15 (inputs *_oldppi_orig3; moduleA_fig3_orig2 unchanged). Otherwise identical to figR2C3_dep_rrho_oldppi_orig2.py.
# T18 copy (9 Nov, user): Fig. 2 human 10 / mouse 10, Fig. 3 human 8 (published) / mouse 14; inputs *_oldppi_orig3. Otherwise identical to figR2C3_dep_rrho_oldppi_orig.py.
# T18 copy (9 Nov, user): published pausing columns; Fig. 2 Module B and Fig. 3 Module A both human seed 12 / mouse seed 7 (inputs *_oldppi_orig3). Otherwise identical to figR2C3_dep_rrho_oldppi_nckd.py.
# T18 copy (8 Nov, user): Fig. 2 = Module B human seed 2 (relabelled pausing) / mouse seed 0; Fig. 3 = Module A human 9 / mouse 13 (old PPI); inputs *_oldppi_nckd.
# T18 copy (8 Nov, user): Figure 2 model human seed 3, mouse seed 0 (inputs *_oldppi_nckd); otherwise identical to figR2C3_dep_rrho_oldppi.py.
# T18 copy (7 Nov): Figure 2 model = old unknown PPI Module B seed 3 (log2fc_concordance_oldppi_orig3 / topn_overlap_venn_medianaligned_oldppi_orig3); otherwise unchanged.
"""Supplementary Fig. S17 (R2C3, user 4 Nov): top, predicted vs measured KD/NC log2 fold change of the DEPs only; bottom, RRHO maps
(replacing the direction-agreement bars). Fully trained Module B (T15/T17): limma tables log2fc_concordance_oldppi_orig3 (MS) and
topn_overlap_venn_medianaligned_oldppi_orig3 (RECIPE, one prediction per Ribo-seq replicate, median-aligned); RRHO maps of the known model
from r2c2_rrho_user_Bfull.R (results/r2c2_rrho_oldppi_orig3, as Figure 2c/h). DEPs: MS limma unadjusted P < 0.05 and |log2FC| > 0.25.
Usage: figR2C3_dep_rrho_Bfull.py OUT_DIR"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
R = Path("/scratch/luyingsu/recipe/revision/server_b/results")
FC, AL, RR = R / "v2_reruns/pausefix/log2fc_concordance_oldppi_nbsl20_h12m7", R / "v2_reruns/pausefix/topn_overlap_venn_medianaligned_oldppi_nbsl20_h12m7", R / "r2c2_rrho_oldppi_nbsl20_h12m7_oldorient"
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["font.family"] = "sans-serif"; mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans"]
C_DOWN, C_UP = "#BFD2DF", "#C7B0C4"


def ptxt(p):
    if p < 1e-300:
        return "$P$ < 1 × 10$^{-300}$"
    m, e = f"{p:.1e}".split("e")
    return f"$P$ = {m} × 10$^{{{int(e)}}}$"


fig = plt.figure(figsize=(9, 4.6)); gs = fig.add_gridspec(1, 2, wspace=0.3); rows = []
SRC = {"human": (AL / "human_limma_B_fig2_medianaligned.csv", 12), "mouse": (AL / "mouse_limma_B_fig2_medianaligned.csv", 7)}
for j, (sp, title, rr) in enumerate((("human", "Human (HEK293T)", "known_human"), ("mouse", "Mouse (C18-4)", "known_mouse"))):
    m = pd.read_csv(FC / f"{sp}_limma_measured.csv", index_col=0)
    p = pd.read_csv(SRC[sp][0], index_col=0).reindex(m.index)
    dep = ((m["P.Value"] < 0.05) & (m.logFC.abs() > 0.25)).to_numpy()
    a, b = m.logFC.to_numpy()[dep], p.logFC.to_numpy()[dep]
    r, pr = pearsonr(a, b); s, ps = spearmanr(a, b); agree = float(np.mean(np.sign(a) == np.sign(b)))
    rows.append({"species": sp, "seed": SRC[sp][1], "n_dep": int(dep.sum()), "n_down": int((a < 0).sum()), "n_up": int((a > 0).sum()), "pearson_dep": r,
                 "pearson_P": pr, "spearman_dep": s, "spearman_P": ps, "direction_agree": agree, "reg_slope": float(np.polyfit(a, b, 1)[0]), "reg_intercept": float(np.polyfit(a, b, 1)[1])})
    ax = fig.add_subplot(gs[0, j])
    ax.scatter(a[a < 0], b[a < 0], s=9, color=C_DOWN, edgecolor="#6F8FA6", lw=0.3, label="Down-regulated DEPs")
    ax.scatter(a[a > 0], b[a > 0], s=9, color=C_UP, edgecolor="#8E6F8A", lw=0.3, label="Up-regulated DEPs")
    lim = 1.05 * max(np.abs(a).max(), np.abs(b).max()); lim = min(lim, 1.5)
    k, c0 = np.polyfit(a, b, 1); ax.plot([-lim, lim], [c0 - k * lim, c0 + k * lim], color="black", lw=1.0, label="Regression line")
    ax.axhline(0, color="#B0B0B0", lw=0.5); ax.axvline(0, color="#B0B0B0", lw=0.5)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Measured log$_2$FC (KD/NC, MS)", fontsize=10); ax.set_ylabel("Predicted log$_2$FC (KD/NC, RECIPE)", fontsize=10)
    ax.set_title(f"{title}, DEPs ($n$ = {dep.sum()})", fontsize=11)
    ax.text(0.03, 0.97, f"Pearson $r$ = {r:.3f}, {ptxt(pr)}\nSpearman $r$ = {s:.3f}, {ptxt(ps)}", transform=ax.transAxes, va="top", fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    if j == 0:
        ax.legend(loc="lower right", frameon=False, fontsize=8, markerscale=1.5)
fig.savefig(OUT / "FigR2C3_DEP_scatter.png", dpi=300, bbox_inches="tight"); fig.savefig(OUT / "FigR2C3_DEP_scatter.pdf", bbox_inches="tight")
S = pd.DataFrame(rows); S.to_csv(OUT / "FigR2C3_DEP_scatter_stats.csv", index=False); print(S.T.to_string())
