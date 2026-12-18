"""S10 retry (user, 18 Dec): train on every non-lost protein of our HEK293T table, predict only the proteins lost at 100, 20 or 4 ng
(partial_depth_within_dilution_trainall_orig.py, 20 seeds). KD Pearson r on the lost proteins, RECIPE vs Ribo-seq calibrated on the
training proteins. Style and test as figS10_depth_pearson_paired_v10.py (v3 S10): boxes of the seeds, one-sided paired t-test over seeds.
Because the lost set is the same in every seed and the Ribo-seq calibration is linear, Ribo-seq r is identical in every seed, so the
paired t-test is in effect a one-sample test; a protein-level paired bootstrap of delta r (RECIPE mean over seeds minus Ribo-seq,
proteins resampled, B = 2000) is written next to it (stats CSV and a second figure with the bootstrap P).
Also tabulates the two 16 Dec designs on the same lost proteins (strict = train only on proteins detected at X ng; loose = 75% of the
non-lost proteins, 8.3% random test) for comparison.
Usage: figS10_trainall_lost_paired.py RUN_ROOT OUT_DIR   (RUN_ROOT/<ng>ng/{metrics_long.csv, pred_<ng>ng_seed<s>.csv.gz})"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import ttest_rel  # noqa: E402

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
OLD = Path("/scratch/luyingsu/recipe/revision/server_b/results/s10_allmissing_orig_20261216")
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["font.family"] = "sans-serif"; mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans"]
COL = {"RECIPE": "#C7B0C4", "Ribo-seq": "#BFD2DF"}
DEPTHS, B = (100, 20, 4), 2000


def _sci(p):
    m, e = f"{p:.1e}".split("e")
    return rf"{m} × 10$^{{{int(e)}}}$"


def ptxt(p):
    return 'NA' if p >= 0.05 else ('$P$ = ' + ('%#.2g' % p if p >= 0.001 else _sci(p)))


def rows_r(Y, P):  # Pearson r of Y (..., n) with each row of P (k, ..., n) along the last axis
    Yc = Y - Y.mean(-1, keepdims=True); Pc = P - P.mean(-1, keepdims=True)
    return (Pc * Yc).sum(-1) / np.sqrt((Pc ** 2).sum(-1) * (Yc ** 2).sum(-1))


def boot(ng):
    files = sorted((ROOT / f"{ng}ng").glob(f"pred_{ng}ng_seed*.csv.gz"))
    d = [pd.read_csv(f) for f in files]; t = d[0].split.eq("test").to_numpy()
    assert all((x.split.eq("test").to_numpy() == t).all() for x in d) and t.sum() == d[0].lost.sum()
    y = d[0].y_KD.to_numpy()[t]; rib = d[0]["Ribo-seq_KD"].to_numpy()[t]
    assert all(np.allclose(np.corrcoef(y, x["Ribo-seq_KD"].to_numpy()[t])[0, 1], np.corrcoef(y, rib)[0, 1]) for x in d)
    P = np.vstack([x.RECIPE_KD.to_numpy()[t] for x in d] + [rib]); n = len(y); rng = np.random.default_rng(0); dl = []
    for _ in range(B // 100):
        idx = rng.integers(0, n, size=(100, n)); r = rows_r(y[idx], P[:, idx])
        dl.append(r[:-1].mean(0) - r[-1])
    dl = np.concatenate(dl); r0 = rows_r(y, P)
    return {"n_seeds": len(d), "n_lost": int(n), "delta_r": float(r0[:-1].mean() - r0[-1]), "boot_ci_lo": float(np.quantile(dl, 0.025)),
            "boot_ci_hi": float(np.quantile(dl, 0.975)), "P_boot_one_sided": float((np.sum(dl <= 0) + 1) / (len(dl) + 1))}


m = pd.concat([pd.read_csv(ROOT / f"{ng}ng" / "metrics_long.csv") for ng in DEPTHS])
m = m[(m.cond == "KD") & (m.set == "lost_hidden")]
assert not m.duplicated(["depth_ng", "seed", "method"]).any()
rows = []
for ng in DEPTHS:
    w = m[m.depth_ng == ng].pivot(index="seed", columns="method", values="pearson")
    rows.append({"depth_ng": ng, "RECIPE_mean": w.RECIPE.mean(), "RECIPE_sd": w.RECIPE.std(ddof=1), "Ribo-seq_mean": w["Ribo-seq"].mean(),
                 "Ribo-seq_sd": w["Ribo-seq"].std(ddof=1), "n_seeds_RECIPE_higher": int((w.RECIPE > w["Ribo-seq"]).sum()),
                 "P_paired_one_sided": ttest_rel(w.RECIPE, w["Ribo-seq"], alternative="greater").pvalue,
                 "n_train": int(m[m.depth_ng == ng].n_train.iloc[0]), **boot(ng)})
s = pd.DataFrame(rows)
for ptype in ("paired", "boot"):
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for i, ng in enumerate(DEPTHS):
        w = m[m.depth_ng == ng].pivot(index="seed", columns="method", values="pearson")
        for j, meth in enumerate(("RECIPE", "Ribo-seq")):
            x = i + (j - 0.5) * 0.36; v = w[meth].to_numpy()
            bp = ax.boxplot([v], positions=[x], widths=0.3, patch_artist=True, showfliers=False, medianprops=dict(color="black"))
            bp["boxes"][0].set_facecolor(COL[meth])
            ax.scatter(np.full(len(v), x) + np.linspace(-0.06, 0.06, len(v)), v, color="black", s=12, zorder=3)
        p = s.loc[i, "P_paired_one_sided" if ptype == "paired" else "P_boot_one_sided"]; top = w.to_numpy().max()
        ax.plot([i - 0.18, i - 0.18, i + 0.18, i + 0.18], [top + 0.01, top + 0.017, top + 0.017, top + 0.01], color="black", lw=1)
        lab = '$P$ < 0.001' if ptype == "boot" and p <= 1 / (B + 1) + 1e-12 else ptxt(p)  # bootstrap floor 1/(B+1): not an exact P
        ax.text(i, top + 0.02, lab, ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(DEPTHS)), [f"{d} ng" for d in DEPTHS], fontsize=11); ax.set_title("Withheld proteins lost at X ng", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False); ax.set_ylabel("Pearson $r$ (KD)", fontsize=12)
    fig.legend(handles=[Patch(facecolor=c, edgecolor="black", label=k) for k, c in COL.items()], loc="upper center", ncol=2, frameon=False,
               fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"FigS10_trainall_lost_{ptype}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
s.to_csv(OUT / "FigS10_trainall_lost_stats.csv", index=False)
# comparison with the 16 Dec designs on the same lost proteins (KD Pearson, mean of seeds)
cmp = []
for name, sub in (("strict_detected_only", "detected"), ("loose_nonlost_75pct", "nonlost")):
    for ng in DEPTHS:
        f = OLD / f"{sub}_{ng}ng" / "metrics_long.csv"
        if not f.exists():
            continue
        o = pd.read_csv(f); o = o[(o.cond == "KD") & (o.set == "lost_hidden")].pivot(index="seed", columns="method", values="pearson")
        cmp.append({"design": name, "depth_ng": ng, "RECIPE_mean": o.RECIPE.mean(), "Ribo-seq_mean": o["Ribo-seq"].mean(),
                    "n_seeds_RECIPE_higher": int((o.RECIPE > o["Ribo-seq"]).sum())})
c = pd.DataFrame(cmp)
c = pd.concat([c, s.assign(design="trainall_nonlost_83pct")[["design", "depth_ng", "RECIPE_mean", "Ribo-seq_mean", "n_seeds_RECIPE_higher"]]])
c.to_csv(OUT / "FigS10_design_comparison.csv", index=False)
pd.set_option("display.width", 220)
print(s.round(4).to_string(index=False)); print(c.round(3).to_string(index=False))
