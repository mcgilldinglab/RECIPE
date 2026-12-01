# T18 copy (30 Nov, user): RECIPE seeds a/c (known) = 0 5 12 1105 1 (the scTranslator seeds; 1 for the unrecorded one), b/d (unknown) = 0-4
# (same seed-defined test splits as every baseline run seed_0..seed_4). Otherwise identical to fig7_panels_v9.py.
# T18 copy (30 Nov, user: Fig. 7 RECIPE re-run on the original network + corrected pausing, seeds 0 8 12 24 48; baselines = author's tables, unchanged):
# a/c known = Module B nbsl (moduleB_oldppi_nbsl_10seeds, = Figure 2 procedure), b/d unknown = Module A retrain_orig (= Figure 3 procedure). Otherwise identical to fig7_panels_v2.py.
"""T17-F: revised Figure 7 a/b/c/d (bulk), copy of code/rebuttal/fig7_benchmark_panels.py (drawing, colours, positive values only,
one-sided Welch t-test of RECIPE vs the method with the next-highest mean: unchanged). Only RECIPE is replaced; baselines = the author's
benchmark tables (from_A_figcode_20261030/benchmark_code/sctranslator_known_scrna_benchmark/runs), not rerun. e/f are not redrawn (done).
  a / c  proteins observed in training (HEK293T / C18-4 bulk): baselines runs/full_bulk_known_<sp>_5seeds_20260418 (seeds 0-4; trained on
         DDX20-NC, evaluated on all proteins in DDX20-KD); RECIPE = Module B with the full training schedule (T15 schedule; seeds 0-4,
         results/v2_reruns/pausefix/moduleB_v2_full/<sp>/seed<s>/metrics.json KD_all: all 7,132 / 7,594 KD proteins, as the baselines).
  b / d  unmeasured proteins: baselines runs/full_bulk_unknown_others_20260419 + sctranslator_unknown_compare_20260419 (seeds 0-4, NC test
         split); RECIPE = Module A v2 reference retrains seeds 0-4 on the same splits (test proteins and order checked against gene_split.csv).
Published letters: a = HEK293T known, b = HEK293T unknown, c = C18 known, d = C18 unknown.
Usage: fig7_panels_v2.py OUT_DIR"""
import sys
import glob, json, math, warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import matplotlib.transforms as mtransforms  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

ROOT = Path("/scratch/luyingsu/recipe"); SB = ROOT / "revision/server_b"
BENCH = ROOT / "from_A_figcode_20261030/benchmark_code/sctranslator_known_scrna_benchmark/runs"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["ps.fonttype"] = 42; mpl.rcParams["font.size"] = 7
mpl.rcParams["font.family"] = "sans-serif"; mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans"]

METHODS = ["RECIPE", "sctranslator", "VanillaNN", "KRR-new", "XGBoost", "RF", "SVM"]
COLORS = {"RECIPE": "#B7ABB7", "sctranslator": "#7FB9D2", "VanillaNN": "#5082A1", "KRR-new": "#AD7CAD", "XGBoost": "#8A8DB9",
          "RF": "#E6D95E", "SVM": "#67B83C"}
MARKERS = {"RECIPE": "o", "sctranslator": "o", "VanillaNN": "*", "KRR-new": "_", "XGBoost": "<", "RF": "s", "SVM": "p"}
METRICS = [("Pearson R", "Pearson $r$"), ("Spearman R", "Spearman $r$"), ("R2", "R$^2$")]
NAME = {"RIPOsage": "RECIPE", "recipe": "RECIPE", "SVR": "SVM", "svm": "SVM", "rf": "RF", "xgboost": "XGBoost", "krr": "KRR-new",
        "vanillann": "VanillaNN"}



def metrics(y, p):
    return {"Pearson R": pearsonr(y, p)[0], "Spearman R": spearmanr(y, p)[0], "R2": r2_score(y, p)}


V = SB / "results/v2_reruns/pausefix/moduleA_retrain_orig"
MBF = SB / "results/v2_reruns/pausefix/moduleB_oldppi_nbsl_10seeds"
SEEDS = [0, 1, 2, 3, 4]  # b/d unknown: baseline seeds 0-4
SEEDS_KNOWN = [0, 5, 12, 1105, 1]  # a/c known (user 30 Nov)
KEY = {"Pearson R": "Pearson", "Spearman R": "Spearman", "R2": "R2"}


def baseline_vals(b):
    b = b.copy(); b["method"] = b.method.map(lambda m: NAME.get(m, m)); b = b[b.method != "RECIPE"]
    return {m: {k: b[b.method == m].sort_values("seed")[KEY[k]].to_numpy() for k, _ in METRICS} for m in METHODS[1:]}


def unknown_panel(sp):
    fr = [pd.read_csv(f)[["method", "seed", "Pearson", "Spearman", "R2"]] for f in glob.glob(str(BENCH / f"full_bulk_unknown_others_20260419/{sp}_batch*/seed_*/*/metrics.csv"))]
    c = pd.read_csv(BENCH / "sctranslator_unknown_compare_20260419/compare_all_metrics.csv")
    c = c[(c.species == sp) & (c.variant == "old")].assign(method="sctranslator")[["method", "seed", "Pearson", "Spearman", "R2"]]
    vals = baseline_vals(pd.concat(fr + [c])); rec = []
    for s in SEEDS:
        d = pd.read_csv(V / sp / f"seed{s}/predictions.csv"); n = len(d)
        trn, tmp_ = train_test_split(np.arange(n), test_size=0.25, random_state=s); _, te = train_test_split(tmp_, test_size=1 / 3, random_state=s)
        assert set(np.where(d.split == "test")[0]) == set(te)
        rec.append({"seed": s, **metrics(d.y_true_NC.values[te], d.recipe_NC.values[te])})
    vals["RECIPE"] = {k: np.array([r[k] for r in rec]) for k, _ in METRICS}
    return vals, pd.DataFrame(rec)


def known_panel(sp):
    fr = [pd.read_csv(f)[["method", "seed", "Pearson", "Spearman", "R2"]] for f in glob.glob(str(BENCH / f"full_bulk_known_{sp}_5seeds_20260418/seed_*/*/metrics.csv"))]
    vals = baseline_vals(pd.concat(fr)); rec = []
    for s in SEEDS_KNOWN:
        m = json.load(open(MBF / sp / f"seed{s}/metrics.json"))["KD_all"]
        rec.append({"seed": s, "n": m["n"], "Pearson R": m["pearson"], "Spearman R": m["spearman"], "R2": m["r2"]})
    vals["RECIPE"] = {k: np.array([r[k] for r in rec]) for k, _ in METRICS}
    return vals, pd.DataFrame(rec)


def welch_greater(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 2 or y.size < 2:
        return math.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return stats.ttest_ind(x, y, equal_var=False, alternative="greater").pvalue


def ptext(p):
    if not np.isfinite(p):
        return "NA"
    if p >= 0.05:
        return "ns"
    m, e = f"{p:.2e}".split("e")
    return f"$P$ = {float(m):.2f}×10$^{{{int(e)}}}$"


def draw(vals, title, ylabel, path, ylim, broken=None):
    """vals[method][metric] -> array (all seeds). Values <= 0 are not drawn (as in the author's script); a method with no positive
    value is marked by an open blue circle at the bottom of the axis ('blue circles denote values < 0')."""
    pos = np.arange(len(METHODS)) * 0.82
    fig = plt.figure(figsize=(3.6, 2.3))
    if broken:
        gs = fig.add_gridspec(2, 3, height_ratios=[4.5, 1], hspace=0.04, wspace=0.08)
    else:
        gs = fig.add_gridspec(1, 3, wspace=0.08)
    stats_rows = []
    for j, (k, lab) in enumerate(METRICS):
        axes = [fig.add_subplot(gs[0, j])] + ([fig.add_subplot(gs[1, j])] if broken else [])
        pv = {m: np.asarray(vals[m][k], float) for m in METHODS}
        pv = {m: v[np.isfinite(v) & (v > 0)] for m, v in pv.items()}
        for i, ax in enumerate(axes):
            series = [v if v.size else np.array([np.nan]) for v in pv.values()]
            bp = ax.boxplot(series, patch_artist=True, widths=0.5, positions=pos, showfliers=False)
            for n, m in enumerate(METHODS):
                c = COLORS[m]
                bp["boxes"][n].set(facecolor=c, edgecolor=c, linewidth=0.8); bp["medians"][n].set(color=c, linewidth=0.9)
                for w in bp["whiskers"][2 * n:2 * n + 2] + bp["caps"][2 * n:2 * n + 2]:
                    w.set(color=c, linewidth=0.8)
            lo, hi = (broken[1] if i == 1 else broken[0]) if broken else ylim
            ax.set_ylim(lo, hi); ax.set_xlim(pos[0] - 0.55, pos[-1] + 0.55); ax.set_xticks(pos, [""] * len(pos))
            ax.tick_params(axis="y", labelsize=6, length=2, pad=1.5); ax.tick_params(axis="x", length=0)
            if j:
                ax.tick_params(axis="y", labelleft=False)
        bottom = axes[-1]; blo = bottom.get_ylim()[0]
        for n, m in enumerate(METHODS):
            if pv[m].size == 0 or np.all(pv[m] < blo):  # nothing to draw above the axis bottom
                bottom.scatter(pos[n], blo + 0.04 * np.diff(bottom.get_ylim())[0] + (0 if not broken else 0.02), s=9, facecolors="none", edgecolors="#7FB9D2", linewidths=0.7, zorder=4, clip_on=False)
            bottom.scatter(pos[n], 0, transform=mtransforms.offset_copy(bottom.get_xaxis_transform(), fig=fig, y=-6, units="points"), marker=MARKERS[m], s=12 if MARKERS[m] != "_" else 18, color=COLORS[m],
                           linewidths=1.6 if MARKERS[m] == "_" else 0, clip_on=False)
        if broken:
            axes[0].spines["bottom"].set_visible(False); axes[1].spines["top"].set_visible(False)
            kw = dict(marker=[(-1, -0.45), (1, 0.45)], markersize=4, linestyle="none", color="k", mec="k", mew=0.7, clip_on=False)
            axes[0].plot([0, 1], [0, 0], transform=axes[0].transAxes, **kw); axes[1].plot([0, 1], [1, 1], transform=axes[1].transAxes, **kw)
        top = axes[0]; top.set_title(lab, fontsize=7, pad=3)
        ranked = sorted(((pv[m].mean(), m) for m in METHODS[1:] if pv[m].size), reverse=True)
        if ranked and pv["RECIPE"].size >= 2:
            other = ranked[0][1]; p = welch_greater(pv["RECIPE"], pv[other])
            lo, hi = top.get_ylim(); yr = hi - lo
            ymax = max(np.nanmax(v) for v in pv.values() if v.size)
            yb = min(max(ymax + 0.03 * yr, lo + 0.12 * yr), hi - 0.10 * yr); h = 0.025 * yr
            x2 = pos[METHODS.index(other)]
            top.plot([pos[0], pos[0], x2, x2], [yb, yb + h, yb + h, yb], color="black", lw=0.45)
            top.text(pos[0] + 0.05, yb + h + 0.01 * yr, ptext(p), ha="left", va="bottom", fontsize=5.5)
            stats_rows.append({"metric": k, "RECIPE_mean": pv["RECIPE"].mean(), "RECIPE_n": pv["RECIPE"].size, "second_best": other,
                               "second_best_mean": pv[other].mean(), "second_best_n": pv[other].size, "P_one_sided_welch": p})
        if j == 0:
            top.set_ylabel(ylabel, fontsize=6.5)
    fig.suptitle(title, fontsize=7, y=1.0)
    fig.savefig(path, format="pdf", bbox_inches="tight"); plt.close(fig)
    return pd.DataFrame(stats_rows)


allstats, recipe_rows = [], []
for letter, kind, sp, ylab_, ylim, title in (("a", "known", "human", "HEK293T Bulk Ribo-seq", (0.3, 1.1), "Predicted Protein Abundance for All Proteins"),
                                             ("b", "unknown", "human", "HEK293T Bulk Ribo-seq", (0.25, 1.0), "Predicted Protein Abundance for Unmeasured Proteins"),
                                             ("c", "known", "mouse", "C18 Bulk Ribo-seq", (0.3, 1.1), "Predicted Protein Abundance for All Proteins"),
                                             ("d", "unknown", "mouse", "C18 Bulk Ribo-seq", (0.25, 1.0), "Predicted Protein Abundance for Unmeasured Proteins")):
    vals, rec = (known_panel if kind == "known" else unknown_panel)(sp)
    s = draw(vals, title, ylab_, OUT / f"Fig7{letter}.pdf", ylim)
    allstats.append(s.assign(panel=letter)); recipe_rows.append(rec.assign(panel=letter, species=sp, kind=kind))
    for m in METHODS:
        print(letter, m, {k: np.round(vals[m][k], 4).tolist() for k, _ in METRICS}, flush=True)
S = pd.concat(allstats); S.to_csv(OUT / "Fig7abcd_stats.csv", index=False)
pd.concat(recipe_rows).to_csv(OUT / "Fig7abcd_RECIPE_values.csv", index=False)
pd.set_option("display.width", 200); print(S.round(4).to_string(index=False))
