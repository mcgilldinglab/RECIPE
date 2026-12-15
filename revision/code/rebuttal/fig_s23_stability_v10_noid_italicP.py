"""Italic-P copy (15 Dec, user: P in capital italics): panel b y label "−log$_{10}$ $P$" with Liberation Sans mathtext; data unchanged.
T18 copy (14 Dec, user: no seed or split IDs in figures): panel a x labels 1-10 instead of the split IDs; data and statistics unchanged.
T18 (10 Dec, user: replace Fig. 6 and its supplementary figures with the new version, then update the v9 letter): Supplementary Fig. S23
rebuilt on the runs behind the new Figure 6a (HEK293T single-cell Ribo-seq; package Module D v2, r4 with the PR #7 L1 fix; Rorqual).
Design: 10 unified gene splits (3, 4, 6, 10, 13, 14, 17, 18, 19, 20; 507 test genes each, never used for training or early stopping)
x 10 stage-2 seeds (0, 6, 7, 8, 12, 15, 24, 42, 48, 123) = 100 runs. Table: results/confirm_new_splits_r4L1/summary/per_run.csv
(code/round2/summarize_confirm_new_splits.py; Rorqual transfer of 10 Dec).
  a  Pearson r between the Rich-cell pseudo-bulk and bulk NC proteomics on the 507 test genes, per split (10 seeds each).
  b  Response to amino-acid deprivation of the proteins of the published Figure 6b, c (Arg: YBX1, PDCD5, CYC1; Leu: YBX1, PDCD5, POMP):
     one-sided Mann-Whitney U, deprivation (Arg3h / Leu3h) cells < Rich cells, -log10 P of the predicted values in each of the 100 runs
     (boxes, dots) and of the single-cell Ribo-seq input (open diamond, identical in every run); dashed line P = 0.05.
The v9 panels on seed concordance and read thinning need the per-cell prediction matrices (Rorqual only, not transferred) and are not redrawn.
Boxes: median and IQR, whiskers 1.5 x IQR, dots = runs. Style as fig_s23_stability_v9.py.
Usage: fig_s23_stability_v10.py PER_RUN_CSV OUT_DIR"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402

RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)  # own output of 10 Dec only
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"],
                     "axes.spines.top": False, "axes.spines.right": False})
C1, C2 = "#C7B0C4", "#BFD2DF"
rng = np.random.default_rng(0); stats = []
r = pd.read_csv(RUN)
assert len(r) == 100 and r.split.nunique() == 10 and r.seed.nunique() == 10, r.shape
# Ribo-seq P values of the six proteins (input data; identical in every run) from the Fig. 6 stats of the split-6 evaluation
RIBO = {"6b_1": 0.27886160146990346, "6b_2": 0.30386614908685977, "6b_3": 0.8455297420790375,
        "6c_1": 0.3696920575900846, "6c_2": 0.9746593537213167, "6c_3": 0.8854262566659616}
LAB = {"6b_1": "YBX1", "6b_2": "PDCD5", "6b_3": "CYC1", "6c_1": "YBX1", "6c_2": "PDCD5", "6c_3": "POMP"}


def box(ax, data, colors, pos=None):
    pos = pos or list(range(1, len(data) + 1))
    bp = ax.boxplot(data, positions=pos, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color="black"))
    for p, c in zip(bp["boxes"], colors):
        p.set_facecolor(c)
    for i, v in zip(pos, data):
        ax.scatter(i + rng.uniform(-0.14, 0.14, len(v)), v, s=6, color="black", alpha=0.6, lw=0, zorder=3)


fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1.45, 1]})
ax = axes[0]; splits = sorted(r.split.unique()); data = [r[r.split == s].heldout_r.to_numpy() for s in splits]
box(ax, data, [C1] * len(data)); ax.set_xticks(range(1, 11), [str(i) for i in range(1, 11)]); ax.set_xlabel("Gene split")  # 14 Dec: splits numbered 1-10 (no split IDs)
ax.axhline(r.heldout_r.mean(), ls="--", lw=0.8, color="grey", zorder=1)
ax.set_ylabel("Pearson r (pseudo-bulk vs bulk MS)\n507 test genes"); ax.set_ylim(0.72, 0.82)
for s, v in zip(splits, data):
    stats.append({"panel": "a", "group": f"split {s}", "n_runs": len(v), "min": v.min(), "median": np.median(v), "max": v.max(), "mean": v.mean(), "sd": v.std(ddof=1)})
v = r.heldout_r.to_numpy()
stats.append({"panel": "a", "group": "all runs", "n_runs": len(v), "min": v.min(), "median": np.median(v), "max": v.max(), "mean": v.mean(), "sd": v.std(ddof=1)})
g = r.groupby("split").heldout_r
stats.append({"panel": "a", "group": "SD of split means / mean within-split SD", "n_runs": 10, "mean": g.mean().std(ddof=1), "sd": g.std(ddof=1).mean()})
ax = axes[1]; keys = list(RIBO); pos = [1, 2, 3, 4.6, 5.6, 6.6]
data = [-np.log10(r[k].to_numpy()) for k in keys]
box(ax, data, [C1] * 3 + [C2] * 3, pos)
ax.scatter(pos, [-np.log10(RIBO[k]) for k in keys], marker="D", s=18, facecolor="white", edgecolor="black", lw=0.8, zorder=4, label="Ribo-seq")
ax.axhline(-np.log10(0.05), ls="--", lw=0.8, color="grey", zorder=1)
ax.set_xticks(pos, [LAB[k] for k in keys]); ax.set_ylabel("−log$_{10}$ $P$ (deprivation < Rich)")
ax.text(2, -0.2, "Arg deprivation", transform=ax.get_xaxis_transform(), ha="center", va="top")
ax.text(5.6, -0.2, "Leu deprivation", transform=ax.get_xaxis_transform(), ha="center", va="top")
ax.set_ylim(-1.2, max(d.max() for d in data) * 1.08); ax.legend(frameon=False, loc="upper right")
for k, d in zip(keys, data):
    p = r[k].to_numpy()
    stats.append({"panel": "b", "group": f"{'Arg' if k.startswith('6b') else 'Leu'} {LAB[k]} predicted P", "n_runs": len(p), "min": p.min(),
                  "median": np.median(p), "max": p.max(), "n_P_below_0.05": int((p < 0.05).sum()), "ribo_P": RIBO[k]})
for ax, t in zip(axes, "ab"):
    ax.text(-0.12 if t == "a" else -0.16, 1.04, t, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")
plt.tight_layout(w_pad=2.5)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"FigS23_stability_v10.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
S = pd.DataFrame(stats); S.to_csv(OUT / "FigS23_stability_v10_stats.csv", index=False)
pd.set_option("display.width", 220); print(S.to_string(index=False))
