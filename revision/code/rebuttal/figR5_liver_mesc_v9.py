# T18 copy (30 Nov, letter v9): liver (S31) and mESC (S32) panels only, T1 = b1_userpipe_nodedup_oldppi_orig_letterv9 (original network, frozen C18-4
# models and within-study retraining on the original network). Otherwise identical to figR5_external.py (liver + mESC blocks).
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
T1 = S / "deliverables_round2/tables/b1_userpipe_nodedup_oldppi_orig_letterv9"
T4 = S / "deliverables_round2/tables/b4_userpipe_nodedup_ppiv2_pausefix"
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
# ---------------- liver
z = pd.read_csv(T1 / "eef2_zero_shot.csv"); z = z[(z.mapping == "exact") & z.set.str.startswith("zero-shot per sample") & z.predictor.isin(PRED)]
z = z.assign(pred=z.predictor.map(PRED), label=z.set.str.extract(r"\((.*)\)")[0].str.replace("KD-7d", "KD") + " " + z.groupby(["set", "predictor"]).cumcount().add(1).astype(str))
labels = list(dict.fromkeys(z.label))
w = pd.read_csv(T1 / "eef2_within_dataset.csv"); w = w[w.predictor.isin(PRED)].assign(pred=lambda d: d.predictor.map(PRED))
report["liver_retrain_pooled"] = w[w.seed == "pooled"][["set", "pred", "n", "pearson", "ci_lo", "ci_hi"]].to_dict("records"); w = w[w.seed != "pooled"]
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
zero_shot_panel(a, z, labels, "Without retraining (n = %d proteins)" % z.n.iloc[0])
sets = [s for s in w.set.unique() if s.startswith("ctrl")] + [s for s in w.set.unique() if s.startswith("KD")]
report["liver_retrain"] = retrain_panel(b, w, sets, ["Control", "Eef2 KD"], "Within-study retraining")
report["liver_zero_shot"] = z.groupby("pred").pearson.agg(["min", "max"]).to_dict()
a.legend(frameon=False, fontsize=8, loc="upper right", ncol=3, bbox_to_anchor=(1.0, 1.0))
fig.tight_layout(); fig.savefig(OUT / "FigR5_liver.png", dpi=300); fig.savefig(OUT / "FigR5_liver.pdf"); plt.close(fig)

# ---------------- mESC
z = pd.read_csv(T1 / "mesc_zero_shot.csv"); z = z[z.predictor.isin(PRED)].assign(pred=lambda d: d.predictor.map(PRED))
z["label"] = z.set.str.replace("zero-shot condition ", "", regex=False).str.replace("_rev", " (rev.)", regex=False).str.replace("_", " ", regex=False)
labels = list(dict.fromkeys(z.label))
w = pd.read_csv(T1 / "mesc_within_dataset.csv"); w = w[w.predictor.isin(PRED)].assign(pred=lambda d: d.predictor.map(PRED))
report["mesc_retrain_pooled"] = w[w.seed == "pooled"][["set", "pred", "n", "pearson", "ci_lo", "ci_hi"]].to_dict("records"); w = w[w.seed != "pooled"]
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw=dict(width_ratios=[2, 1.1]))
zero_shot_panel(a, z, labels, "Without retraining (11 proteome conditions)")
sets = list(w.set.unique()); report["mesc_retrain"] = retrain_panel(b, w, sets, [s.split(" (")[0].replace("_", " ") for s in sets], "Within-study retraining")
report["mesc_zero_shot"] = z.groupby("pred").pearson.agg(["min", "max"]).to_dict()
a.legend(frameon=False, fontsize=8, loc="upper right", ncol=3)
fig.tight_layout(); fig.savefig(OUT / "FigR5_mesc.png", dpi=300); fig.savefig(OUT / "FigR5_mesc.pdf"); plt.close(fig)

json.dump(report, open(OUT / "FigR5_liver_mesc_report.json", "w"), indent=1, default=float)
print(json.dumps(report, indent=1, default=float))
