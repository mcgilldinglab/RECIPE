# T18 copy (30 Nov, letter v9): Figure 2 Module B nbsl human seed 12 / mouse seed 7 (nbsl20_h12m7 inputs). Otherwise identical to r3c1_dep_within_protein_updown.py.
# T18 copy (11 Nov, user): S19 with up- and down-regulated DEPs as separate boxes per species (null = predictions shuffled over ALL DEPs of
# the species, as in S19, then split by direction; shuffling within a direction group is not informative because the 4-sample r mostly
# reflects the KD-vs-NC direction); otherwise identical to r3c1_dep_within_protein_box_fig2_cur.py.
# T18 copy (9 Nov, user: every letter figure on the current models): Fig. 2 Module B of the current set (old PPI, published pausing columns;
# human seed 10, mouse seed 15; log2fc_concordance_oldppi_nbsl20_h12m7). Otherwise identical to r3c1_dep_within_protein_box_fig2.py.
"""R3C1: within-protein correlation of the DEPs (RECIPE only; human and mouse), Fig. 2 model (Module B, all proteins), as in Supplementary
Fig. S15 (541 human and 311 mouse DEPs: limma on the MS replicates, unadjusted P < 0.05 and |log2FC| > 0.25).
Per DEP, Pearson r over 4 paired samples: MS NC1/NC2/KD1/KD2 vs the prediction from Ribo-seq replicate rNC1/rNC2/rKD1/rKD2. Predicted
samples are median-aligned over all proteins (MS is median-normalised). Shuffled null: predictions of the DEPs with protein labels shuffled
(100 shuffles); two-sided Mann-Whitney U test of RECIPE vs one shuffle, P shown if < 0.05, NA otherwise. Note: the Fig. 2 model is trained on
the NC measurements of all proteins. Style as the user's notebook (#C7B0C4, default axes, Arial).
Usage: r3c1_dep_within_protein_box_fig2.py OUT_DIR"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
FC = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix/log2fc_concordance_oldppi_nbsl20_h12m7")
REPS = ["NC1", "NC2", "KD1", "KD2"]; rng = np.random.default_rng(0)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "sans-serif"; mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans"]


def rowr(X, Y):
    X = X - X.mean(1, keepdims=True); Y = Y - Y.mean(1, keepdims=True)
    d = np.sqrt((X ** 2).sum(1) * (Y ** 2).sum(1)); return np.where(d > 0, (X * Y).sum(1) / np.where(d > 0, d, 1), np.nan)


C_DOWN, C_UP = "#BFD2DF", "#C7B0C4"  # as Supplementary Fig. S17
vals, rows = [], []
for sp in ("human", "mouse"):
    M = pd.read_csv(FC / f"{sp}_limma_measured.input.csv", index_col=0)
    lim = pd.read_csv(FC / f"{sp}_limma_measured.csv", index_col=0)
    P = pd.read_csv(FC / f"{sp}_limma_B_fig2.input.csv", index_col=0)[REPS]; P = P - P.median() + 1
    alld = [i for i in lim.index[(lim["P.Value"] < 0.05) & (lim.logFC.abs() > 0.25)] if i in P.index]  # null: shuffle over ALL DEPs (as S19)
    Ya, Pa = M.loc[alld, REPS].to_numpy(), P.loc[alld].to_numpy(); perms = [rng.permutation(len(alld)) for _ in range(100)]
    for direction, sel in (("down", (lim.logFC < -0.25)), ("up", (lim.logFC > 0.25))):
        k = np.isin(alld, lim.index[sel]); y, p = Ya[k], Pa[k]
        r = rowr(p, y); nulls = [rowr(Pa[pm][k], y) for pm in perms]; dep = np.array(alld)[k]
        vals.append(r)
        rows.append({"species": sp, "direction": direction, "n_DEPs": len(dep), "median_r": np.median(r), "frac_r_gt0": (r > 0).mean(),
                     "null_median_r_mean": np.mean([np.median(n) for n in nulls]), "null_frac_r_gt0_mean": np.mean([(n > 0).mean() for n in nulls]),
                     "P_MWU_vs_shuffled": mannwhitneyu(r, nulls[0]).pvalue})

POS = [1, 2, 3.4, 4.4]
fig, ax = plt.subplots(figsize=(5.6, 4.6))
bp = ax.boxplot(vals, positions=POS, widths=0.6, patch_artist=True, showfliers=False, medianprops=dict(color="black"))
for patch, row in zip(bp["boxes"], rows):
    patch.set_facecolor(C_DOWN if row["direction"] == "down" else C_UP)
for x, v, row in zip(POS, vals, rows):
    ax.scatter(x + rng.uniform(-0.17, 0.17, len(v)), v, color="black", s=4, alpha=0.4, zorder=3, lw=0)
    p = row["P_MWU_vs_shuffled"]; m, e = f"{p:.1e}".split("e")
    ax.text(x, 1.08, ("NA" if not p < 0.05 else (r"$\mathit{P}$ = " + (f"{p:.2g}" if p >= 1e-3 else rf"{m} × 10$^{{{int(e)}}}$"))) + "\nvs shuffled", ha="center", va="bottom", fontsize=7)
    ax.text(x, -1.27, f"{100 * row['frac_r_gt0']:.0f}%", ha="center", va="center", fontsize=9)
ax.axhline(0, ls="--", color="black", lw=1); ax.axhline(-1.17, color="black", lw=0.6)
ax.text(0.15, -1.27, "r > 0:", ha="left", va="center", fontsize=9)
ax.set_xticks(POS, [f"Down\n(n = {r['n_DEPs']})" if r["direction"] == "down" else f"Up\n(n = {r['n_DEPs']})" for r in rows])
for x, lab in ((1.5, "Human (HEK293T) DEPs"), (3.9, "Mouse (C18-4) DEPs")):
    ax.text(x, -1.72, lab, ha="center", va="top", fontsize=10)
ax.set_ylim(-1.38, 1.35); ax.set_yticks([-1, -0.5, 0, 0.5, 1]); ax.set_xlim(0.0, 5.0)
ax.set_ylabel("Within-protein Pearson r of RECIPE\n(4 paired samples, KD and NC)", fontsize=11)
plt.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"FigS19_within_protein_updown.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
res = pd.DataFrame(rows); res.to_csv(OUT / "FigS19_within_protein_updown.csv", index=False)
print(res.round(4).to_string())
