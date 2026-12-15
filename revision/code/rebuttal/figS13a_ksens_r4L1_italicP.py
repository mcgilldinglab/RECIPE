"""Italic-P copy (14 Dec, user: P in capital italics): "$P$" in panel a2 and Liberation Sans mathtext; data unchanged.
T18 (14 Dec, user: replace S13a with the Rorqual k-sensitivity of the final single-cell model). Supplementary Fig. S13a redrawn from the r4L1
k sweep (phase-2 within-condition cell kNN graph, 50 PCs; k = 3 is the package default and the model of Fig. 6 / S6 / S23); b, c unchanged
(v8 PNGs rebuttal_v8/result/S13_figure_v4/FigS13{b,c}_threshold_scan.png, as letter_v9_s11_s13_s18_s35.py s13()).
Inputs (copied from Rorqual, unchanged):
  k = 3   _extract_rorqual_20261210/fig7/revision/server_b/results/confirm_new_splits_r4L1/summary/per_run.csv
  k 5-50  results/ksens_r4L1/k<K>/summary/per_run.csv
  10 new gene splits (3 4 6 10 13 14 17 18 19 20) x 10 phase-2 seeds per k. Values per split = mean over the 10 seeds; bars = mean +- SD over
  the 10 splits, dots = splits. Validation R^2 = best_val_r2 (the selection metric). Wilcoxon signed-rank vs k = 3 over the 10 split means.
Usage: figS13a_ksens_r4L1.py OUT_DIR"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

R = Path("/scratch/luyingsu/recipe"); S = R / "revision/server_b"; D = S / "deliverables_round2"
O = Path(sys.argv[1]); O.mkdir(parents=True, exist_ok=False)
FD = Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts")
for f in FD.glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
SRC = {3: R / "_extract_rorqual_20261210/fig7/revision/server_b/results/confirm_new_splits_r4L1/summary/per_run.csv"}
SRC |= {k: S / f"results/ksens_r4L1/k{k}/summary/per_run.csv" for k in (5, 10, 15, 20, 30, 50)}
KS = sorted(SRC)
runs = pd.concat([pd.read_csv(p).assign(k=k) for k, p in SRC.items()], ignore_index=True)
assert runs.groupby("k").size().eq(100).all() and runs.groupby("k").split.nunique().eq(10).all()
COLS = ["best_val_r2", "heldout_r", "fc_r_Arg", "fc_r_Leu", "between_cell_var_share"]
sp = runs.groupby(["k", "split"])[COLS].mean().reset_index()

stats = []
for k in KS:
    a, b = sp[sp.k == k].set_index("split"), sp[sp.k == 3].set_index("split")
    row = {"k": k, "n_runs": int((runs.k == k).sum()), "all8_runs": int(runs[runs.k == k].all8.sum()),
           "median_val_r2_runs": runs[runs.k == k].best_val_r2.median()}
    for c in COLS:
        row[f"{c}_mean"] = a[c].mean(); row[f"{c}_sd"] = a[c].std(ddof=1)
    d = (a.heldout_r - b.heldout_r.reindex(a.index))
    row["heldout_r_minus_k3"] = d.mean(); row["heldout_r_P_vs_k3"] = wilcoxon(d).pvalue if k != 3 else np.nan
    dv = (a.best_val_r2 - b.best_val_r2.reindex(a.index)); row["val_r2_P_vs_k3"] = wilcoxon(dv).pvalue if k != 3 else np.nan
    stats.append(row)
st = pd.DataFrame(stats); st.to_csv(O / "FigS13a_ksens_stats.csv", index=False)
pd.set_option("display.width", 250); print(st.round(4).to_string(index=False))

BLUE, LBLUE, ORANGE, BLACK = "#2a78d6", "#86b6ef", "#eb6834", "#0b0b0b"; EB = {"elinewidth": 0.6, "capsize": 1.5, "capthick": 0.6}
rc = {"mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold", "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7,
      "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
      "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 6}
X = np.arange(len(KS)); XLAB = "Neighbours k of the cell kNN graph"


def bars(ax, col, ylab, ylim):
    g = sp.groupby("k")[col]
    ax.bar(X, g.mean()[KS], yerr=g.std(ddof=1)[KS], color=[BLUE if k == 3 else LBLUE for k in KS], width=0.7, error_kw=EB)
    for i, k in enumerate(KS):
        v = sp[sp.k == k][col]; ax.scatter(np.full(len(v), i), v, s=3, color=BLACK, zorder=3, linewidths=0)
    ax.set_xticks(X, KS); ax.set_xlabel(XLAB); ax.set_ylabel(ylab); ax.set_ylim(*ylim)


with plt.rc_context(rc):
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.9))
    bars(axes[0], "best_val_r2", r"Validation $R^2$", (0, 1.0))
    bars(axes[1], "heldout_r", r"Held-out genes, Pearson $r$", (0, 1.0))
    pmin = st.heldout_r_P_vs_k3.min()
    axes[1].text(0.5, 0.97, f"vs k = 3: $P$ ≥ {pmin:.2f}", transform=axes[1].transAxes, ha="center", va="top", fontsize=6)
    ax = axes[2]
    for col, lab, c in (("fc_r_Arg", "Arg", BLUE), ("fc_r_Leu", "Leu", ORANGE)):
        g = sp.groupby("k")[col]
        ax.errorbar(X, g.mean()[KS], yerr=g.std(ddof=1)[KS], color=c, marker="o", ms=2.5, lw=0.8, label=lab, **EB)
    ax.axvspan(-0.4, 0.4, color="#e5edfa", zorder=0, lw=0)
    ax.set_xticks(X, KS); ax.set_xlabel(XLAB); ax.set_ylabel("Fold-change r with\nAHA translatome"); ax.set_ylim(0, 0.45)
    ax.legend(frameon=False, loc="lower right", handlelength=1.2)
    bars(axes[3], "between_cell_var_share", "Between-cell share\nof predicted variance", (0, 0.2))
    fig.tight_layout(w_pad=1.0)
    fig.savefig(O / "FigS13a_ksens.png", dpi=600, bbox_inches="tight"); fig.savefig(O / "FigS13a_ksens.pdf", bbox_inches="tight"); plt.close(fig)

# composite exactly as letter_v9_s11_s13_s18_s35.py s13(): a (new) over b, c (v8 PNGs)
V8 = D / "rebuttal_v8/result/S13_figure_v4"; ref_w = 4393
a = Image.open(O / "FigS13a_ksens.png").convert("RGB"); a = a.resize((ref_w, round(a.height * ref_w / a.width)))
imgs = [Image.open(V8 / f"FigS13{n}_threshold_scan.png").convert("RGB") for n in "bc"]
imgs = [im.resize((ref_w, round(im.height * ref_w / im.width))) for im in imgs]
pad = 90; parts = [a] + imgs; can = Image.new("RGB", (ref_w, sum(p.height for p in parts) + pad * len(parts)), "white")
fnt = ImageFont.truetype(str(FD / "LiberationSans-Bold.ttf"), 90); dr = ImageDraw.Draw(can); y = 0
for lab, p in zip("abc", parts):
    dr.text((10, y), lab, font=fnt, fill="black"); can.paste(p, (0, y + pad)); y += p.height + pad
can.save(O / "FigS13_k_and_threshold_v10.png"); print("S13", can.size)
