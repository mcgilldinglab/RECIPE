# T18 copy (14 Dec, user: why negative values in S15?): predictions median-normalised on the linear scale (log2(x/median+1), as the MS
# data) instead of the additive log-scale shift; otherwise identical to r2c1_isoform_fig_v9.py.
# T18 copy (30 Nov, letter v9): Figure 2 human Module B nbsl seed 12 (log2fc_concordance_oldppi_nbsl20_h12m7). Otherwise identical to r2c1_isoform_fig_cur.py.
# T18 copy (9 Nov, user: every letter figure on the current models): Fig. 2 Module B of the current set (old PPI, published pausing columns;
# human seed 10, mouse seed 15; log2fc_concordance_oldppi_nbsl20_h12m7). Otherwise identical to r2c1_isoform_fig.py.
"""R2C1 point 4 (28 Oct): can RECIPE resolve isoforms of the same gene? HEK293T, Figure 2 model (Module B), KD.
(1) MS measures isoforms separately: model transcripts of genes with > 1 transcript, each a separate protein group in the facility
    report, with its number of unique peptides.
(2)/(3) Within-gene differences between isoforms (all isoform pairs of a gene): predicted (RECIPE; mean of the two KD replicate
    predictions, every predicted sample median-aligned) versus measured (MS, mean of three KD replicates), log2(x/median+1) scale.
    Spearman r (two-sided P) and the fraction of pairs in which the more abundant isoform is identified correctly.
(c) Examples: genes whose isoforms both have >= 2 unique peptides, measured and predicted abundance per isoform.
Colours as the user's notebook (RECIPE #C7B0C4, MS #BFD2DF); Arial.
Usage: r2c1_isoform_fig.py OUT_DIR"""
import itertools, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path("/scratch/luyingsu/recipe")
FC = ROOT / "revision/server_b/results/v2_reruns/pausefix/log2fc_concordance_oldppi_nbsl20_h12m7"
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["font.family"] = "sans-serif"; mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans"]
C_REC, C_MS = "#C7B0C4", "#BFD2DF"

ref = pd.read_csv(ROOT / "RECIPE/data/bulk/human_reference.csv")
eg = pd.read_csv(ROOT / "from_A_rebuttal_final/my_project/data/ENSP_GENE.csv").drop_duplicates("protein_id").set_index("protein_id")["gene_name"]
ref["tx"] = ref.transcript_id.str.split(".").str[0]; ref["ensp"] = ref.protein_x.str.split(".").str[0]; ref["gene"] = ref.ensp.map(eg)
fr = pd.read_csv(ROOT / "from_A_rebuttal_final/recipe_revision_data/isoform_feasibility_20261021/multi_isoform_genes_in_facility_report.csv")
fr["ensp"] = fr.Accession.str.split(".").str[0]; up = fr.set_index("ensp")["# Unique Peptides"]
M = pd.read_csv(FC / "human_limma_measured.input.csv", index_col=0)
P = pd.read_csv(FC / "human_limma_B_fig2.input.csv", index_col=0)
L = 2 ** P - 1; P = np.log2(L / L.median() + 1)  # 14 Dec: median-normalise on the linear scale, as the measured log2(x/median+1); the former
# additive shift (P - median + 1) moved every value by about -0.25 and made the ~6% of predictions below 0.25 negative
val = pd.DataFrame({"meas": M[["KD1", "KD2", "KD3"]].mean(1), "pred": P[["KD1", "KD2"]].mean(1)})

iso = ref[ref.gene.isin(ref.gene.value_counts()[lambda s: s > 1].index) & ref.tx.isin(val.index)].copy()
iso["unique_peptides"] = iso.ensp.map(up)
rows = []
for gene, g in iso.groupby("gene"):
    for (_, a), (_, b) in itertools.combinations(g.sort_values("tx").iterrows(), 2):
        rows.append({"gene": gene, "tx_a": a.tx, "tx_b": b.tx, "uniq_min": min(a.unique_peptides, b.unique_peptides),
                     "d_meas": val.loc[a.tx, "meas"] - val.loc[b.tx, "meas"], "d_pred": val.loc[a.tx, "pred"] - val.loc[b.tx, "pred"]})
t = pd.DataFrame(rows); t.to_csv(OUT / "isoform_pairs.csv", index=False)
rho, p = spearmanr(t.d_pred, t.d_meas); sign = (np.sign(t.d_pred) == np.sign(t.d_meas)).mean()
u1 = t[t.uniq_min >= 1]; rho1, p1 = spearmanr(u1.d_pred, u1.d_meas); sign1 = (np.sign(u1.d_pred) == np.sign(u1.d_meas)).mean()

fig = plt.figure(figsize=(15, 4.4)); gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1.4, 1.3], wspace=0.35)
a = fig.add_subplot(gs[0]); k = iso.unique_peptides.clip(upper=10)
a.hist(k, bins=np.arange(-0.5, 11.5, 1), color=C_MS, edgecolor="black", lw=0.6)
a.set_xticks(range(0, 11, 2), ["0", "2", "4", "6", "8", "≥10"]); a.set_xlabel("Unique peptides per isoform", fontsize=11)
a.set_ylabel("Isoforms", fontsize=11); a.set_title(f"{len(iso)} isoforms of {iso.gene.nunique()} genes,\neach a separate MS protein group", fontsize=10)
b = fig.add_subplot(gs[1])  # 29 Oct (user): direction accuracy instead of the correlation of differences
from scipy.stats import binomtest  # noqa: E402
groups = [("All pairs", t), ("≥ 1 unique\npeptide each", t[t.uniq_min >= 1]),
          ("Predicted\nΔ > 0.1", t[t.d_pred.abs() > 0.1]),
          ("Predicted Δ > 0.1,\n≥ 1 unique\npeptide each", t[(t.d_pred.abs() > 0.1) & (t.uniq_min >= 1)])]
for i, (lab, g) in enumerate(groups):
    kk = int((np.sign(g.d_pred) == np.sign(g.d_meas)).sum()); nn = len(g); pv = binomtest(kk, nn, 0.5, alternative="greater").pvalue
    b.bar(i, 100 * kk / nn, 0.65, color=C_REC, edgecolor="black", lw=0.6)
    b.text(i, 100 * kk / nn + 2, f"{100 * kk / nn:.0f}%\n({kk}/{nn})\n$P$ = {pv:.1e}", ha="center", va="bottom", fontsize=8)
b.axhline(50, ls="--", color="black", lw=0.8); b.text(-0.45, 51, "chance", ha="left", va="bottom", fontsize=8)
b.set_xticks(range(len(groups)), [l_ for l_, _ in groups], fontsize=9); b.set_ylim(0, 115); b.set_yticks([0, 25, 50, 75, 100])
b.set_ylabel("More abundant isoform\nidentified correctly (%)", fontsize=11)
b.set_title("Direction of the difference between the isoforms of a gene", fontsize=10)
c = fig.add_subplot(gs[2])
ex = t[(t.uniq_min >= 2) & (np.sign(t.d_pred) == np.sign(t.d_meas))].assign(a=lambda d: d.d_pred.abs()).nlargest(4, "a")  # largest predicted difference
x0 = 0; ticks = []
for _, r in ex.iterrows():
    for kk, tx in enumerate((r.tx_a, r.tx_b)):
        mm = val.loc[tx, "meas"]; pp = val.loc[tx, "pred"]
        c.bar(x0 + kk * 0.9 - 0.2, mm, 0.38, color=C_MS, edgecolor="black", lw=0.6, label="MS" if x0 == 0 and kk == 0 else None)
        c.bar(x0 + kk * 0.9 + 0.2, pp, 0.38, color=C_REC, edgecolor="black", lw=0.6, label="RECIPE" if x0 == 0 and kk == 0 else None)
        ticks.append((x0 + kk * 0.9, f"isoform {kk + 1}"))
    c.text(x0 + 0.45, -0.16, r.gene, transform=c.get_xaxis_transform(), ha="center", va="top", fontsize=10)
    x0 += 2.6
c.set_xticks([p_ for p_, _ in ticks], [l_ for _, l_ in ticks], fontsize=8, rotation=45, ha="right"); c.set_ylabel("Abundance (KD)", fontsize=11)
c.legend(frameon=False, fontsize=9); c.set_title("Examples (both isoforms ≥ 2 unique peptides)", fontsize=10)
fig.savefig(OUT / "FigR2C1_isoforms.png", dpi=300, bbox_inches="tight"); fig.savefig(OUT / "FigR2C1_isoforms.pdf", bbox_inches="tight")
print(f"isoforms {len(iso)} genes {iso.gene.nunique()} pairs {len(t)}; unique peptides >=1: {(iso.unique_peptides >= 1).sum()}, >=2: "
      f"{(iso.unique_peptides >= 2).sum()}; |d_pred|>0.1: {(t.d_pred.abs() > 0.1).mean():.2f}; median |d_pred| {t.d_pred.abs().median():.2f}, "
      f"|d_meas| {t.d_meas.abs().median():.2f}; rho {rho:.3f} P {p:.1e} sign {sign:.3f}; >=1 unique each: n {len(u1)} rho {rho1:.3f} P {p1:.1e} "
      f"sign {sign1:.3f}; examples {list(ex.gene)}")
