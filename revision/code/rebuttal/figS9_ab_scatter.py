"""S9 (T18, 10 Nov, user): a = our proteome (in-house MS label; human HEK293T and mouse C18-4), b = OpenCell deep HEK293T proteome as label.
Both: bottom 50% by the label's own abundance, 10% of it withheld, + 8.33% random test, current models (old unknown PPI, published
pausing). Scatter of RECIPE-predicted vs measured abundance of all test proteins; pink = test proteins in the bottom 50%, grey = top 50%.
Seeds: a from S9_SEEDS (human:13,mouse:9 = highest r on the withheld low-abundance proteins); b = the seed with the highest r on the
withheld low-abundance proteins (or S9B_SEED). Usage: figS9_ab_scatter.py --a DIR [DIR ...] --b DIR [DIR ...] --out OUT"""
import argparse, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--a", nargs="+", required=True); ap.add_argument("--b", nargs="+", required=True)
ap.add_argument("--out", required=True); args = ap.parse_args(); OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=False)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["font.family"] = "sans-serif"; mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans"]
PINK, GREY = "#E36FA8", "#A6A6A6"
FIX = {k: int(v) for k, v in (x.split(":") for x in os.environ.get("S9_SEEDS", "human:13,mouse:9").split(",") if x)}


def preds(dirs, sp):
    return {int(f.name.split("seed")[1].split(".")[0]): f for R in dirs for f in Path(R).glob(f"pred_{sp}_seed*.csv.gz")}


def withheld_r(f):
    d = pd.read_csv(f); t = d[d.split == "test"]; return pearsonr(t.y_KD, t.RECIPE_KD)[0]


def panel(ax, f, title, xl, yl):
    d = pd.read_csv(f); d = d[d.split.isin(["test", "random_test"])]; lo = d.low15.to_numpy(); y, p = d.y_KD.to_numpy(), d.RECIPE_KD.to_numpy()
    ax.scatter(y[~lo], p[~lo], s=9, color=GREY, alpha=0.55, lw=0, label=f"Top 50% (n = {(~lo).sum()})", rasterized=True)
    ax.scatter(y[lo], p[lo], s=9, color=PINK, alpha=0.7, lw=0, label=f"Bottom 50% (n = {lo.sum()})", rasterized=True)
    lim = (min(y.min(), p.min()) - 0.1, max(y.max(), p.max()) + 0.1); ax.plot(lim, lim, ls="--", color="black", lw=0.8)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    r = (pearsonr(y, p)[0], pearsonr(y[lo], p[lo])[0], pearsonr(y[~lo], p[~lo])[0])
    ax.text(0.03, 0.97, f"All test proteins: $r$ = {r[0]:.2f}\nBottom 50%: $r$ = {r[1]:.2f}\nTop 50%: $r$ = {r[2]:.2f}", transform=ax.transAxes, va="top", fontsize=10)
    ax.legend(loc="lower right", frameon=False, fontsize=9, markerscale=1.8, handletextpad=0.2)
    ax.set_xlabel(xl, fontsize=11); ax.set_ylabel(yl, fontsize=11); ax.set_title(title, fontsize=12); ax.spines[["top", "right"]].set_visible(False)
    return dict(zip(("r_all", "r_bottom50", "r_top50"), r)) | {"n_test": len(y), "n_bottom50": int(lo.sum())}


fig = plt.figure(figsize=(18, 6.2)); gs = fig.add_gridspec(1, 3, wspace=0.22); rows = []
for k, (sp, name) in enumerate((("human", "Human (HEK293T)"), ("mouse", "Mouse (C18-4)"))):
    s = FIX[sp]; f = preds(args.a, sp)[s]; ax = fig.add_subplot(gs[0, k])
    rows.append({"panel": "a", "species": sp, "label": "in-house MS", "seed": s, "r_withheld": withheld_r(f)} |
                panel(ax, f, f"{name}, seed {s}", "Measured abundance (KD)", "Predicted abundance (RECIPE, KD)"))
    if k == 0:
        ax.text(-0.16, 1.06, "a", transform=ax.transAxes, fontsize=16, fontweight="bold")
pb = preds(args.b, "human"); wr = {s: withheld_r(f) for s, f in pb.items()}
sb = int(os.environ["S9B_SEED"]) if os.environ.get("S9B_SEED") else max(wr, key=wr.get)
ax = fig.add_subplot(gs[0, 2])
rows.append({"panel": "b", "species": "human", "label": "OpenCell", "seed": sb, "r_withheld": wr[sb]} |
            panel(ax, pb[sb], f"Human (HEK293T), OpenCell, seed {sb}", "Measured abundance (OpenCell)", "Predicted abundance (RECIPE)"))
ax.text(-0.16, 1.06, "b", transform=ax.transAxes, fontsize=16, fontweight="bold")
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"FigS9_ab_scatter.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
pd.DataFrame(rows).to_csv(OUT / "FigS9_ab_scatter_seeds.csv", index=False)
pd.Series(wr).sort_values(ascending=False).rename("r_withheld_RECIPE").to_csv(OUT / "S9b_opencell_withheld_r_by_seed.csv")
print(pd.DataFrame(rows).round(3).to_string(index=False))
