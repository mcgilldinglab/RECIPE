# T18 copy (30 Nov, letter v9): R22 (Supplementary Fig. S24) only, RES = results/fig3_ppi_swap_oldppi_orig (original-network setting, corrected pausing);
# the per-seed table is rebuilt here with plot_fig3.seed_table and written to OUT. R12 block removed. Otherwise identical to figR12_R22_v6.py.
"""Figures R12 and R22 for rebuttal v6 (corrected pausing, results/fig3_ppi_swap_oldppi_orig), redrawn from the saved predictions:
R12 = Fig. 3a-e (human) with our PPI network; panel a now shows the independent test proteins ('held-out proteins'), panels b-e as in
plot_fig3.py. R22 = original vs strict vs our PPI network over five seeds: KD test Pearson r, shared down-regulated DEPs, RRHO maximum and
shared GO:MF terms (no MAE). Arial (Liberation Sans fallback). Usage: figR12_R22_v6.py OUT_DIR"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import pearsonr, ttest_rel  # noqa: E402

sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/fig3_ppi_swap")
import plot_fig3 as P  # noqa: E402

for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "pdf.fonttype": 42, "font.size": 8,
                     "axes.titlesize": 9})
RES = Path("/scratch/luyingsu/recipe/revision/server_b/results/fig3_ppi_swap_oldppi_orig"); OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
REF = pd.read_csv("/scratch/luyingsu/recipe/RECIPE/data/bulk/human_reference.csv")


def sci(p):
    m, e = f"{p:.2e}".split("e")
    return f"$P$ = {float(m):.2f}×10$^{{{int(e)}}}$"


P.sci = sci
tab = P.seed_table(RES, REF); tab.to_csv(OUT / "fig3_ppi_comparison_seeds_v9.csv", index=False)

cols = [("test_pearson", "KD Pearson $r$ (test)"), ("down_overlap", "Shared down-regulated DEPs"),
        ("go_shared", "Shared GO:MF terms")]  # RRHO maximum dropped (user 29 Oct: old metric, inconsistent with Supplementary Fig. S16)
NETS = (("ppi_orig", P.PURPLE, "Original\nnetwork"), ("ppi9606", P.BLUE, "Strict\nmatching"), ("ppi9606v2", P.GREEN, "Our PPI\nnetwork"))
fig, axes = plt.subplots(1, len(cols), figsize=(5.8, 2.3))
rows = []
for ax, (c, t) in zip(axes, cols):
    v2 = tab[tab.ppi == "ppi9606v2"].sort_values("seed")[c].to_numpy(float)
    for i, (tag, col, lab) in enumerate(NETS):
        v = tab[tab.ppi == tag].sort_values("seed")[c].to_numpy(float)
        ax.bar(i, v.mean(), yerr=v.std(ddof=1), color=col, capsize=3, width=0.6, error_kw={"elinewidth": 0.8})
        ax.scatter(np.full(v.size, i) + np.linspace(-0.12, 0.12, v.size), v, s=8, color="black", zorder=3)
        rows.append({"metric": c, "network": tag, "mean": v.mean(), "sd": v.std(ddof=1),
                     "P_paired_vs_our_network": ttest_rel(v, v2).pvalue if tag != "ppi9606v2" else np.nan, "P_paired_vs_original": ttest_rel(v, tab[tab.ppi == "ppi_orig"].sort_values("seed")[c].to_numpy(float)).pvalue if tag != "ppi_orig" else np.nan})
    ax.set_xticks([0, 1, 2], [n[2] for n in NETS], fontsize=7); ax.set_title(t, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"FigR22_networks.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
s = pd.DataFrame(rows); s.to_csv(OUT / "FigR22_networks_stats.csv", index=False)
print(s.round(4).to_string(index=False))
