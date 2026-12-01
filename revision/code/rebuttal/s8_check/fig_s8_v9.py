# T18 copy (30 Nov, letter v9): original network + corrected pausing; all arms from ppi_robustness_oldppi_orig (unperturbed = 'none' arm). Otherwise identical to fig_s8_v6.py.
"""Supplementary Fig. S8 v6 (T18, 9 Nov; user): v5 with the y axis starting at 0.5 and a square bracket from the
unperturbed box to every other box, with the P value (italic capital P, one line) on top of each bracket.
The R2 row starts lower when seeds fall below 0.5 (no data are clipped).
v5 notes: from session2/s8_db/fig_s8.py (v4) with
  - all external-database (green) arms removed,
  - No PPI arm removed,
  - box plots (five seeds, dots = seeds) with the y axis starting at 0,
  - DROP5=1 (default) also removes the 5% arms (-5% edges, +5% random edges); DROP5=0 keeps them.
Data, metrics and statistics (two-sided paired t-test vs unperturbed over the five seeds) unchanged from v4.
Usage: fig_s8_v5.py OUT_DIR"""
import os, sys
from pathlib import Path

os.environ.setdefault("FIG_BASE", "/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix")
OUT = sys.argv[1]; sys.argv = [sys.argv[0], OUT]
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/rebuttal")
import figs_v5 as F  # noqa: E402,F401
from figs_v5 import BASE, BLACK, BLUE, GREY, LBLUE, METRICS, ORANGE, SEEDS, SP, four, ptxt, ref_test, save  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402,E401
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import ttest_rel  # noqa: E402

DROP5 = os.environ.get("DROP5", "1") == "1"
qs = ("10", "25") if DROP5 else ("05", "10", "25")
ORDER = ["original", *[f"remove_{q}" for q in qs], *[f"add_{q}" for q in qs], "degree_rand"]
lab = {"original": "Unperturbed", "degree_rand": "Degree-preserving rewiring",
       **{f"remove_{q}": f"−{int(q)}% edges" for q in ("05", "10", "25")}, **{f"add_{q}": f"+{int(q)}% random edges" for q in ("05", "10", "25")}}
colour = {"original": BLUE, "degree_rand": GREY, **{f"remove_{q}": LBLUE for q in ("05", "10", "25")}, **{f"add_{q}": ORANGE for q in ("05", "10", "25")}}

rows = []
for sp in ("human", "mouse"):
    for s in SEEDS:
        for st in ORDER:  # T18 v9: every arm (incl. the unperturbed 'none' arm) from the same script, original network
            t = pd.read_csv(BASE / f"ppi_robustness_oldppi_orig/runs/{sp}/{'none' if st == 'original' else st}/seed{s}/test_predictions_KD.csv")
            rows.append({"species": sp, "setting": st, "seed": s, **four(t.y_KD, t.p_KD)})
d = pd.DataFrame(rows)

fig, axes = plt.subplots(4, 2, figsize=(6.4, 10.0), sharex="col")
stats = []
for j, sp in enumerate(("human", "mouse")):
    for i, (m, ylab) in enumerate(METRICS):
        ax = axes[i, j]; piv = d[d.species == sp].pivot_table(index="seed", columns="setting", values=m)[ORDER]
        x = np.arange(len(ORDER))
        bp = ax.boxplot([piv[s].values for s in ORDER], positions=x, widths=0.6, patch_artist=True, showfliers=False,
                        medianprops={"color": BLACK, "lw": 0.7}, boxprops={"lw": 0.5}, whiskerprops={"lw": 0.5}, capprops={"lw": 0.5})
        for patch, s in zip(bp["boxes"], ORDER):
            patch.set_facecolor(colour[s])
        for k, st in enumerate(ORDER):
            ax.scatter(np.full(len(piv), k), piv[st], s=3, color=BLACK, zorder=3, linewidths=0)
        lo = 0.5 if piv.values.min() >= 0.52 else np.floor((piv.values.min() - 0.02) * 10) / 10
        top = piv.values.max(); rng = top - lo; step = 0.085 * rng; h = 0.025 * rng
        for k, st in enumerate(ORDER):
            mu, sd = piv[st].mean(), piv[st].std(ddof=1)
            row = {"species": sp, "metric": m, "setting": st, "mean": mu, "sd": sd, "median": piv[st].median(), "y_bottom": lo}
            if st != "original":
                p = ttest_rel(piv[st], piv["original"]).pvalue
                row.update(comparison="vs unperturbed", delta=(piv[st] - piv["original"]).mean(), P=p, label=ptxt(p))
                yb = top + 0.04 * rng + (k - 1) * step
                ax.plot([0, 0, k, k], [yb - h, yb, yb, yb - h], color=BLACK, lw=0.5, clip_on=False)
                ax.text(k / 2, yb + 0.004 * rng, ptxt(p), ha="center", va="bottom", fontsize=4.5)
            stats.append(row)
        ytop = top + 0.04 * rng + (len(ORDER) - 2) * step + 0.07 * rng
        ax.set_ylim(lo, ytop); ax.set_yticks(np.round(np.arange(lo, top + 1e-9, 0.1), 1)); ax.set_ylabel(ylab)
        ax.spines[["top", "right"]].set_visible(False)
        if i == 0:
            ax.set_title(f"{SP[sp]}, KD", loc="left")
    axes[3, j].set_xticks(np.arange(len(ORDER)), [lab[s] for s in ORDER], rotation=45, ha="right")
fig.tight_layout(h_pad=0.8, w_pad=1.5)
save(fig, "FigS8_ppi_robustness_v9" + ("" if DROP5 else "_keep5"), stats)
