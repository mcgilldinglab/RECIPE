# T18 copy (30 Nov, user: Fig. 7 RECIPE = Figure 6 single-cell chain scold_s15 (original single-cell network, corrected pausing), stage-2 seeds 0 8 12 24 48;
# output rebuttal_v9/figs/Fig7; e/f only. Otherwise identical to fig7_benchmark_panels.py.
"""Revised Figure 7 (benchmarks), one PDF per panel (three metric sub-plots: Pearson r, Spearman r, R²), drawn as in the author's
benchmark script (from_A_figcode_20261030/benchmark_code/sctranslator_known_scrna_benchmark/plot_benchmark_panels_abcdefgh_letter.py:
colours, box style, positive values only, one-sided Welch t-test of RECIPE vs the method with the next-highest mean). The published Fig. 7
equals that script's panels with letters a = a, b = c, c = b, d = d, e = e, f = f, g = h, h = g (P values identical).
Only RECIPE is replaced; the baseline values are the author's (same tables / hard-coded values as the script).

Panels drawn here:
  e, f  single-cell Ribo-seq. RECIPE = revised chain (Nibi T14 chain v3: notebook procedure, per-cell gene-gene kNN k = 3, our PPI
        network, corrected pausing; tags chainv3_s12 / s42 / s123 x 9 non-collapsed stage-2 seeds = 27 runs), evaluated as in
        codex_runs/benchmark_phase2_s24_style.py: mean over Rich cells vs log2(NC3 / median + 1); genes with NC3 > 0 split 0.75 / 0.125 /
        0.125 (random_state 42); e = training genes (n = 3,044), f = test genes (n = 507).
  b, d  bulk unmeasured proteins (HEK293T / C18-4), PROVISIONAL (written to Fig7/_provisional/): baselines = runs/full_bulk_unknown_others
        and sctranslator_unknown_compare (seeds 0-4, NC test split of split_gene_indices); RECIPE = Module A v2 with the same splits, which
        exist only for seeds 0 and 1 (seeds 2-4 not trained yet).
Usage: fig7_benchmark_panels.py"""
import glob, math, warnings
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
OUT = SB / "deliverables_round2/rebuttal_v9/figs/Fig7"; PROV = OUT / "_provisional"; OUT.mkdir(parents=True, exist_ok=True)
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

# ---------- author's hard-coded single-cell baselines (plot_benchmark_panels_abcdefgh_letter.py, panel_e / panel_f) ----------
SC_BASE = {
    "e": {"Pearson R": {"sctranslator": [0.7520, 0.7750, 0.7679, 0.7865, 0.8056], "VanillaNN": [0.6438, 0.6830, 0.6630, 0.6730, 0.6720],
                        "KRR-new": [0.5306, 0.5773, 0.5573, 0.6315, 0.5910], "XGBoost": [0.2205, 0.2751, 0.2257, 0.2343, 0.2253],
                        "RF": [0.1806, 0.2452, 0.2093, 0.2181, 0.1916], "SVM": [0.2310, 0.3031, 0.2771, 0.2967, 0.2417]},
          "Spearman R": {"sctranslator": [0.7447, 0.7780, 0.7724, 0.7761, 0.7923], "VanillaNN": [0.5597, 0.5659, 0.5404, 0.5515, 0.5588],
                         "KRR-new": [0.4221, 0.6641, 0.4626, 0.6641, 0.5127], "XGBoost": [0.2253, 0.2665, 0.2309, 0.2407, 0.2447],
                         "RF": [0.2082, 0.2600, 0.2251, 0.2484, 0.2144], "SVM": [0.2282, 0.2892, 0.2625, 0.2862, 0.2557]},
          "R2": {"sctranslator": [0.5462, 0.5803, 0.5605, 0.5956, 0.6333], "VanillaNN": [0.3482, 0.4025, 0.3744, 0.3888, 0.3870],
                 "KRR-new": [0.2125, 0.0932, 0.2881, 0.2296, 0.1424], "XGBoost": [0.0178, 0.0221, 0.0002, 0.0057, -0.0388],
                 "RF": [-0.0375, -0.0179, -0.0270, -0.0230, -0.0856], "SVM": [-0.0109, -0.0500, -0.0204, -0.0218, -0.1514]}},
    "f": {"Pearson R": {"sctranslator": [0.0760, 0.0451, 0.0654, 0.1244, 0.1381], "VanillaNN": [0.0638, 0.0107, 0.0605, 0.0621, 0.0192],
                        "KRR-new": [0.0293, 0.0115, 0.0265, 0.0365, 0.0365], "XGBoost": [0.2205, 0.2751, 0.2257, 0.2343, 0.2253],
                        "RF": [0.1806, 0.2452, 0.2093, 0.2181, 0.1916], "SVM": [0.2310, 0.3031, 0.2771, 0.2967, 0.2417]},
          "Spearman R": {"sctranslator": [0.0760, 0.0597, 0.0703, 0.1030, 0.1272], "VanillaNN": [0.0538, 0.0028, 0.0607, 0.0407, 0.0259],
                         "KRR-new": [0.0368, 0.0087, 0.0257, 0.0327, 0.0327], "XGBoost": [0.2253, 0.2665, 0.2309, 0.2407, 0.2447],
                         "RF": [0.2082, 0.2600, 0.2251, 0.2484, 0.2144], "SVM": [0.2282, 0.2892, 0.2625, 0.2862, 0.2557]},
          "R2": {"sctranslator": [-0.4178, -0.5317, -0.4677, -0.3978, -0.5358], "VanillaNN": [-0.4603, -0.3730, -0.3604, -0.4617, -0.4690],
                 "KRR-new": [-0.6797, -0.6298, -0.6746, -0.6740, -0.6740], "XGBoost": [0.0178, 0.0221, 0.0002, 0.0057, -0.0388],
                 "RF": [-0.0375, -0.0179, -0.0270, -0.0230, -0.0856], "SVM": [-0.0109, -0.0500, -0.0204, -0.0218, -0.1514]}},
}


def metrics(y, p):
    return {"Pearson R": pearsonr(y, p)[0], "Spearman R": spearmanr(y, p)[0], "R2": r2_score(y, p)}


# ---------- RECIPE single-cell (chain v3) ----------
A = ROOT / "from_A_round2/proj"; M = SB / "results/round2_b2/fig6_chain_v3"
expn = pd.read_csv(A / "data/sc11619genes422cell_normalized.csv", index_col=0, usecols=[0])
genes = expn.index.str.split(".").str[0]
meta = pd.read_csv(A / "brforepridictmeta_dataall.csv", index_col=0); meta = meta[~meta.index.duplicated()]
cds = pd.read_csv(ROOT / "RECIPE/data/pausing/cds_annotations.csv"); cds["tx"] = cds.transcript_id_x.astype(str).str.split(".").str[0]
nc3 = cds.drop_duplicates("tx").set_index("tx").NC3.reindex(genes).fillna(0).to_numpy()
bulk = pd.read_csv(ROOT / "RECIPE/data/bulk/human_reference.csv"); ylab = np.log2(nc3 / np.median(bulk.NC3.values) + 1)
valid = np.where(ylab != 0)[0]
tr2, tmp = train_test_split(valid, test_size=0.25, random_state=42); te2, _ = train_test_split(tmp, test_size=0.5, random_state=42)
rows = []
RUNS = {"scold_s15": (0, 8, 12), "scold_s15_fig7": (24, 48)}  # T18: Figure 6 chain (phase-0 seed 15), stage-2 seeds 0 8 12 24 48
for tag, seeds_ in RUNS.items():
    for p in [M / tag / f"seed{s_}.csv" for s_ in seeds_]:
        d = pd.read_csv(p, index_col=0)
        if float(d.to_numpy().std()) < 1e-6:
            continue  # collapsed run
        d.columns = d.columns.str.split(".").str[0]; d = d.reindex(columns=genes)
        pb = d.to_numpy(dtype=np.float64)[(meta.reindex(d.index).fraction == "Rich").to_numpy()].mean(0)
        for letter, idx in (("e", tr2), ("f", te2)):
            rows.append({"panel": letter, "tag": tag, "run": p.stem, "n_genes": len(idx), **metrics(ylab[idx], pb[idx])})
SC = pd.DataFrame(rows); SC.to_csv(OUT / "Fig7ef_RECIPE_runs.csv", index=False)

# ---------- bulk unknown (provisional) ----------
V = SB / "results/v2_reruns/pausefix/model_v2_freeze_20261021/module_A_reference_retrain"


def bulk_panel(sp):
    fr = [pd.read_csv(f)[["method", "seed", "Pearson", "Spearman", "R2"]] for f in glob.glob(str(BENCH / f"full_bulk_unknown_others_20260419/{sp}_batch*/seed_*/*/metrics.csv"))]
    c = pd.read_csv(BENCH / "sctranslator_unknown_compare_20260419/compare_all_metrics.csv")
    c = c[(c.species == sp) & (c.variant == "old")].assign(method="sctranslator")[["method", "seed", "Pearson", "Spearman", "R2"]]
    b = pd.concat(fr + [c]); b["method"] = b.method.map(lambda m: NAME.get(m, m)); b = b[b.method != "RECIPE"]
    vals = {m: {k: b[b.method == m].sort_values("seed")[{"Pearson R": "Pearson", "Spearman R": "Spearman", "R2": "R2"}[k]].to_numpy() for k, _ in METRICS} for m in METHODS[1:]}
    rec = []
    for s in (0, 1):
        d = pd.read_csv(V / sp / f"seed{s}/predictions.csv"); n = len(d)
        trn, tmp_ = train_test_split(np.arange(n), test_size=0.25, random_state=s); _, te = train_test_split(tmp_, test_size=1 / 3, random_state=s)
        assert set(np.where(d.split == "test")[0]) == set(te)
        rec.append(metrics(d.y_true_NC.values[te], d.recipe_NC.values[te]))
    vals["RECIPE"] = {k: np.array([r[k] for r in rec]) for k, _ in METRICS}
    return vals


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


allstats = []
for letter, title, ylim, broken in (("e", "Predicted Protein Abundance for All Proteins", (0.0, 1.0), None),
                                    ("f", "Predicted Protein Abundance for Unmeasured Proteins", None, ((0.7, 1.0), (0.0, 0.3)))):
    vals = {m: {k: np.asarray(SC_BASE[letter][k][m]) for k, _ in METRICS} for m in METHODS[1:]}
    vals["RECIPE"] = {k: SC[SC.panel == letter][k].to_numpy() for k, _ in METRICS}
    s = draw(vals, title, "HEK293T Single-cell Ribo-seq Datasets", OUT / f"Fig7{letter}.pdf", ylim, broken)
    allstats.append(s.assign(panel=letter))
for letter, sp, ylab_, ylim in ():  # T18: b/d drawn by figs_v2/fig7_panels_v9.py
    s = draw(bulk_panel(sp), "Predicted Protein Abundance for Unmeasured Proteins", ylab_, PROV / f"Fig7{letter}_RECIPEv2_seeds0-1_only.pdf", ylim)
    allstats.append(s.assign(panel=letter + " (provisional)"))
# legend
fig, ax = plt.subplots(figsize=(6, 0.3)); ax.axis("off")
ax.legend([Line2D([0], [0], marker=MARKERS[m], color=COLORS[m], linestyle="none", markersize=5, markeredgewidth=1.6 if MARKERS[m] == "_" else 0) for m in METHODS],
          METHODS, ncol=7, loc="center", frameon=True, fontsize=6.5, handletextpad=0.3, columnspacing=1.4)
fig.savefig(OUT / "Fig7_legend.pdf", bbox_inches="tight"); plt.close(fig)
S = pd.concat(allstats); S.to_csv(OUT / "Fig7ef_stats.csv", index=False)
pd.set_option("display.width", 200); print(S.round(4).to_string(index=False))
print(SC.groupby(["panel", "tag"])[["Pearson R", "Spearman R", "R2"]].agg(["mean", "min", "max"]).round(4).to_string())
