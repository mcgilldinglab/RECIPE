# T18 copy (30 Nov, letter v9): battle (S34) panel only, T4 = b4_userpipe_nodedup_oldppi_orig_letterv9 (original network, moduleA_retrain_orig human seeds
# 0 1 8 12 48 ensemble, per-donor BAM pausing). Otherwise identical to figR5_external.py (battle block).
"""Reviewer #5 figures (28 Oct), abundance-level results only, in the colours of the user's notebook (RECIPE #C7B0C4, Ribo-seq #BFD2DF,
linear model #E0E0E0; Arial; P shown if < 0.05, NA otherwise):
  liver  - Eef2-knockdown mouse liver (GSE136091): zero-shot Pearson r per Ribo-seq sample (frozen C18-4 models, our PPI network; error
           bars = 95% bootstrap CI over proteins) and within-study retraining (Figure 3 protocol; independent test proteins; 5 seeds).
  mesc   - mESC (GSE133794 / PXD014528): zero-shot r per proteome condition and within-study retraining.
  battle - 60 lymphoblastoid donors (GSE61742 / PXD001406): across-protein r per donor, frozen HEK293T models.
  partner- Spearman correlation of measured abundance between interaction partners (our PPI network), random pairs and CORUM pairs.
Within-study panels: bars = mean +- SD over seeds, dots = seeds; two-sided paired t-test RECIPE vs Ribo-seq over seeds.
Battle: two-sided Wilcoxon signed-rank test over donors.
Usage: figR5_external.py OUT_DIR"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import ttest_rel, wilcoxon  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
S = Path("/scratch/luyingsu/recipe/revision/server_b")
T1 = S / "deliverables_round2/tables/b1_userpipe_nodedup_ppiv2_pausefix"
T4 = S / "deliverables_round2/tables/b4_userpipe_nodedup_oldppi_orig_letterv9"
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "sans-serif"; mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans"]
COL = {"RECIPE": "#C7B0C4", "Ribo-seq": "#BFD2DF", "Linear": "#E0E0E0"}
PRED = {"RECIPE": "RECIPE", "Ribo-seq": "Ribo-seq", "Linear (C18-4 calibrated)": "Linear", "Linear (train split)": "Linear"}


def ptxt(p):
    return "NA" if not p < 0.05 else (f"$P$ = {p:.3f}" if p >= 0.001 else f"$P$ = {p:.1e}")


def zero_shot_panel(ax, d, labels, title):
    x = np.arange(len(labels)); w = 0.27
    for k, name in enumerate(("RECIPE", "Ribo-seq", "Linear")):
        g = d[d.pred == name].set_index("label").loc[labels]
        ax.bar(x + (k - 1) * w, g.pearson, w, yerr=[g.pearson - g.ci_lo, g.ci_hi - g.pearson], color=COL[name], edgecolor="black",
               lw=0.6, capsize=2, error_kw=dict(lw=0.8), label=name if name != "Linear" else "Linear (Ribo-seq, calibrated)")
    ax.set_xticks(x, labels, rotation=45, ha="right"); ax.set_ylim(0, 0.9); ax.set_ylabel("Pearson r (across proteins)", fontsize=11)
    ax.set_title(title, fontsize=11)


def retrain_panel(ax, w, sets, names, title):
    rows = []
    for k, (st, nm) in enumerate(zip(sets, names)):
        u = w[w.set == st].pivot_table(index="seed", columns="pred", values="pearson")
        for j, name in enumerate(("RECIPE", "Ribo-seq", "Linear")):
            xx = k * 4 + j; v = u[name]
            ax.bar(xx, v.mean(), 0.8, yerr=v.std(ddof=1), color=COL[name], edgecolor="black", lw=0.6, capsize=2, error_kw=dict(lw=0.8))
            ax.scatter(np.full(len(v), xx) + np.linspace(-0.15, 0.15, len(v)), v, color="black", s=8, zorder=3)
        p = ttest_rel(u["RECIPE"], u["Ribo-seq"]).pvalue; top = max(u["RECIPE"].max(), u["Ribo-seq"].max()) + 0.04
        ax.plot([k * 4, k * 4, k * 4 + 1, k * 4 + 1], [top, top + 0.02, top + 0.02, top], color="black", lw=0.8)
        ax.text(k * 4 + 0.5, top + 0.025, ptxt(p), ha="center", va="bottom", fontsize=8)
        rows.append({"set": nm, "n_seeds": len(u), "n_test": int(w[w.set == st].n.iloc[0]), **{f"{c}_mean": u[c].mean() for c in u}, "P": p})
    ax.set_xticks([k * 4 + 1 for k in range(len(sets))], names, rotation=45 if len(sets) > 2 else 0, ha="right" if len(sets) > 2 else "center")
    ax.set_ylim(0, 1.0); ax.set_ylabel("Pearson r (test proteins)", fontsize=11); ax.set_title(title, fontsize=11)
    return rows


report = {}
# ---------------- Battle LCL donors
d = pd.read_csv(T4 / "battle_per_donor_across_protein_pause-bam.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(8, 4))
bp = a.boxplot([d.RECIPE_r, d.RiboSeq_r], widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color="black"))
for patch, c in zip(bp["boxes"], (COL["RECIPE"], COL["Ribo-seq"])):
    patch.set_facecolor(c)
for _, r in d.iterrows():
    a.plot([1, 2], [r.RECIPE_r, r.RiboSeq_r], color="grey", lw=0.4, alpha=0.6, zorder=2)
a.scatter(np.ones(len(d)), d.RECIPE_r, color="black", s=6, zorder=3); a.scatter(np.full(len(d), 2), d.RiboSeq_r, color="black", s=6, zorder=3)
p = wilcoxon(d.RECIPE_r, d.RiboSeq_r).pvalue; top = d[["RECIPE_r", "RiboSeq_r"]].max().max() + 0.02
a.plot([1, 1, 2, 2], [top, top + 0.01, top + 0.01, top], color="black", lw=0.8); a.text(1.5, top + 0.012, ptxt(p), ha="center", va="bottom", fontsize=9)
a.set_xticks([1, 2], ["RECIPE", "Ribo-seq"]); a.set_ylabel("Pearson r (across proteins, per donor)", fontsize=11)
b.scatter(d.RiboSeq_r, d.RECIPE_r, color=COL["RECIPE"], edgecolor="black", lw=0.4, s=25)
lo, hi = 0.45, 0.75; b.plot([lo, hi], [lo, hi], ls="--", color="black"); b.set_xlim(lo, hi); b.set_ylim(lo, hi)
b.set_xlabel("Ribo-seq r", fontsize=11); b.set_ylabel("RECIPE r", fontsize=11)
b.text(0.05, 0.92, f"RECIPE higher in {(d.RECIPE_r > d.RiboSeq_r).sum()}/{len(d)} donors", transform=b.transAxes, fontsize=9)
report["battle"] = {"median_RECIPE": d.RECIPE_r.median(), "median_Ribo": d.RiboSeq_r.median(), "range_RECIPE": [d.RECIPE_r.min(), d.RECIPE_r.max()],
                    "range_Ribo": [d.RiboSeq_r.min(), d.RiboSeq_r.max()], "n_higher": int((d.RECIPE_r > d.RiboSeq_r).sum()), "P_wilcoxon": p,
                    "n_proteins": [int(d.n_proteins.min()), int(d.n_proteins.max())]}
fig.tight_layout(); fig.savefig(OUT / "FigR5_battle.png", dpi=300); fig.savefig(OUT / "FigR5_battle.pdf"); plt.close(fig)
json.dump(report, open(OUT / "figR5_battle_numbers.json", "w"), indent=1, default=float); print(json.dumps(report, default=float))
