"""Revised Figure 6a-c (single-cell Ribo-seq, HEK293T), one PDF per panel, from the revised single-cell chain (Nibi T14: the author's notebook
procedure, per-cell gene-gene kNN k = 3, our PPI network, corrected pausing; self-learning seed 12 = tag chainv3_s12) and its stage-2 seed
123 matrix (the published panels used the stage-2 seed-123 matrix predicted_expression_421_11619_250504s123.csv).
a: pseudo-bulk prediction (mean over Rich cells) vs bulk NC3 (log2(x/median + 1)); all proteins with a bulk value / stage-2 test proteins
   (unmeasured); drawn as in 2504代码整合单细胞模型未知self learning大图mask.ipynb c61 / c59 (scatter #C7B0C4, histograms #BFD2DF), axis
   labels and titles as in the published panel; Pearson r and two-sided P.
b,c: proteins YBX1/PDCD5/CYC1 (Arg) and YBX1/PDCD5/POMP (Leu), the bulk selection reproduced on 23 Oct (fig6_9606/best_seed/LEGEND.md:
   notebook bulk processing, P < 0.005, ranked by fold change); Rich vs Arg3h / Leu3h cells (as in fig6_redraw.py, which reproduces the
   published scRibo-seq P values). Left: RECIPE single-cell prediction; middle: bulk cytoplasmic proteomics (An et al. 2020, Suppl. Table 6
   sheet 'Fig.4d', '_sc' columns, per-sample median normalisation as in ribomx与蛋白组学联合分析-Copy.ipynb c49); right: single-cell
   Ribo-seq (normalised). Boxes = IQR and median, whiskers 10th-90th percentiles (notebook c58), no outliers. Single-cell: one-sided Wilcoxon
   rank-sum (deprivation < Rich); bulk: one-sided Welch t-test (deprivation < UT). Colours of the published panels.
Usage: fig6_abc_panels.py OUT_DIR [MATRIX_CSV]"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np, pandas as pd, seaborn as sns  # noqa: E402
from scipy.stats import mannwhitneyu, pearsonr, ttest_ind  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

R = Path("/lustre10/scratch/luyingsu/recipe"); A = R / "from_A_round2/proj"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
MAT = Path(sys.argv[2]) if len(sys.argv) > 2 else R / "revision/server_b/results/round2_b2/fig6_chain_v3/chainv3_s12/seed123.csv"
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "sans-serif"; mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans"]


def sci(p):
    if p < 1e-300:
        return "< 1 × 10$^{-300}$"
    m, e = f"{p:.2e}".split("e")
    return f"= {float(m):.2f} × 10$^{{{int(e)}}}$"


def plab(p):
    return "NA" if p >= 0.05 else (f"$P$ = {p:.3f}" if p >= 1e-2 else f"$P$ {sci(p)}")


# ---------- data ----------
meta = pd.read_csv(A / "brforepridictmeta_dataall.csv", index_col=0); meta = meta[~meta.index.duplicated()]
expn = pd.read_csv(A / "data/sc11619genes422cell_normalized.csv", index_col=0).fillna(0).T
genes = expn.columns.str.split(".").str[0]; expn.columns = genes
P = pd.read_csv(MAT, index_col=0); P.columns = P.columns.str.split(".").str[0]
P = P.loc[:, ~P.columns.duplicated()].reindex(index=expn.index, columns=genes).fillna(0)
fr = meta.reindex(P.index).fraction; rich = (fr == "Rich").to_numpy()
cds = pd.read_csv(R / "RECIPE/data/pausing/cds_annotations.csv"); cds["tx"] = cds.transcript_id_x.astype(str).str.split(".").str[0]
bulkref = pd.read_csv(R / "RECIPE/data/bulk/human_reference.csv")
nc3 = cds.drop_duplicates("tx").set_index("tx").NC3.reindex(genes).fillna(0)
y_bulk = np.log2(nc3 / np.median(bulkref.NC3) + 1).to_numpy()
valid = np.where(nc3.values != 0)[0]
_S = int(__import__("os").environ.get("SPLIT_SEED", "42")); _, tmp = train_test_split(valid, test_size=0.25, random_state=_S); te, _ = train_test_split(tmp, test_size=0.5, random_state=_S)  # 6 Dec: SPLIT_SEED (default 42)
_SC = __import__("os").environ.get("SPLIT_CSV")  # 8 Dec: test genes read from the split file of the run (checked against the rule above)
if _SC:
    _sp = pd.read_csv(_SC).sort_values("node_index"); assert (_sp.transcript_id.astype(str).str.split(".").str[0].to_numpy() == np.asarray(genes)).all()
    _te = np.where(_sp.split.to_numpy() == "test")[0]; print("6a test genes from", _SC, len(_te), "| same as rule:", set(_te) == set(te)); te = _te
pb = P[rich].mean(0).to_numpy()

# ---------- a ----------
rows = []
for name, idx, title in (("all", valid, "HEK293T Single-cell Ribo-seq\n(Control Group - All)"),
                         ("unmeasured", te, "HEK293T Single-cell Ribo-seq\n(Control Group - Unmeasured)")):
    yt, yp = y_bulk[idx], pb[idx]; r, p = pearsonr(yt, yp)
    fig = plt.figure(figsize=(6, 6)); gs = GridSpec(4, 4)
    ax = fig.add_subplot(gs[1:4, 0:3]); hx = fig.add_subplot(gs[0, 0:3], sharex=ax); hy = fig.add_subplot(gs[1:4, 3], sharey=ax)
    ax.scatter(yt, yp, alpha=0.6, color="#C7B0C4")
    mx = max(yt.max(), yp.max()); ax.plot([0, mx], [0, mx], ls="--", color="black")
    sns.regplot(x=yt, y=yp, scatter=False, color="black", ax=ax)
    ax.set_xlabel("Real Bulk Protein Abundance", fontsize=12); ax.set_ylabel("Predicted Pseudo-bulk Protein Abundance", fontsize=12)
    ax.text(0.05, 0.9, f"$r$ = {r:.4f}", transform=ax.transAxes, fontsize=10)
    ax.text(0.05, 0.84, f"$P$ {sci(p)}", transform=ax.transAxes, fontsize=10)
    hx.hist(yt, bins=40, color="#BFD2DF", alpha=0.6); hy.hist(yp, bins=40, orientation="horizontal", color="#BFD2DF", alpha=0.6)
    hy.yaxis.set_visible(False); hx.set_ylabel("Frequency"); hx.xaxis.set_visible(False); hx.set_title(title, fontsize=11)
    fig.savefig(OUT / f"Fig6a_{name}.pdf", format="pdf", bbox_inches="tight"); plt.close(fig)
    rows.append({"panel": f"6a_{name}", "n": len(idx), "pearson_r": r, "P": p})

# ---------- bulk AHA translatome (An et al. 2020 Suppl. Table 6 'Fig.4d'; newly synthesised protein, not total abundance) ----------
d = pd.read_excel(R / "public/sc_downstream/41586_2020_2446_MOESM9_ESM.xlsx", sheet_name="Fig.4d", header=None)
hdr = next(i for i in range(15) if d.iloc[i].astype(str).str.contains("Gene Symbol").any()); B = d.iloc[hdr + 1:].copy(); B.columns = d.iloc[hdr].astype(str)
um = pd.read_csv(A / "codex/humanensp_enst_uniport.csv"); um.columns = ["X", "protein_id", "transcript_id", "protein"]; um = um.drop_duplicates("protein")
B["enst"] = B["UniProt ID"].astype(str).map(um.set_index("protein").transcript_id.astype(str).str.split(".").str[0])
B = B[B.enst.notna()]
UT = ["UT1_sc", "UT2_sc", "UT3_sc"]
raw = expn  # normalised single-cell Ribo-seq (the rank test is the same as on log1p)
SETS = {"b": ("Arg", "Arginine Deprivation", ["YBX1", "PDCD5", "CYC1"]), "c": ("Leu", "Leucine Deprivation", ["YBX1", "PDCD5", "POMP"])}
COL = {"pred": ("#3462A2", "#BBDAE7"), "bulk": ("#306F62", "#C6DEB9"), "ribo": ("#965B94", "#CEBBCE")}
YL = {"pred": "RECIPE single-cell prediction", "bulk": "AHA translatome (bulk)", "ribo": "Single-cell Ribo-seq"}  # 8 Dec: 3 h cells = translational output (condition module); bulk = AHA translatome (An et al. 2020 Table 6)


def boxes(ax, data, cols):
    """notebook c58 boxes: IQR + median, whiskers at the 10th/90th percentiles with caps, no outliers"""
    for k, (v, c) in enumerate(zip(data, cols)):
        x = k // 2 * 3 + k % 2 + 1
        q10, q25, q50, q75, q90 = np.percentile(v, [10, 25, 50, 75, 90])
        ax.add_patch(plt.Rectangle((x - 0.4, q25), 0.8, q75 - q25, facecolor=c, edgecolor="black", lw=0.8, zorder=2))
        ax.plot([x - 0.4, x + 0.4], [q50, q50], color="black", lw=1.2, zorder=3)
        ax.plot([x, x], [q75, q90], color="black", lw=0.8); ax.plot([x, x], [q10, q25], color="black", lw=0.8)
        ax.plot([x - 0.2, x + 0.2], [q90, q90], color="black", lw=0.8); ax.plot([x - 0.2, x + 0.2], [q10, q10], color="black", lw=0.8)


for panel, (aa, lab, prots) in SETS.items():
    T = [f"{aa}{i}_sc" for i in (1, 2, 3)]
    C = B[UT + T].astype(float); med = C.median(0); C = C.div(med / med.median(), axis=1)  # per-sample median normalisation (c49)
    grp = (fr == f"{aa}3h").to_numpy()
    vals = {"pred": [], "bulk": [], "ribo": []}; ps = {"pred": [], "bulk": [], "ribo": []}
    for g in prots:
        b = B[B["Gene Symbol"].astype(str).str.upper() == g]; b = b[b.enst.isin(genes)].iloc[0]; e = b.enst
        vals["pred"] += [P[e][rich].to_numpy(), P[e][grp].to_numpy()]
        vals["ribo"] += [raw[e][rich].to_numpy(), raw[e][grp].to_numpy()]
        vals["bulk"] += [C.loc[b.name, UT].to_numpy(), C.loc[b.name, T].to_numpy()]
        ps["pred"].append(mannwhitneyu(P[e][grp], P[e][rich], alternative="less").pvalue)
        ps["ribo"].append(mannwhitneyu(raw[e][grp], raw[e][rich], alternative="less").pvalue)
        ps["bulk"].append(ttest_ind(C.loc[b.name, T], C.loc[b.name, UT], equal_var=False, alternative="less").pvalue)
    for kind in ("pred", "bulk", "ribo"):
        fig, ax = plt.subplots(figsize=(3.6, 3.4))
        boxes(ax, vals[kind], [COL[kind][0], COL[kind][1]] * 3)
        top = max(np.percentile(v, 90) for v in vals[kind])
        for i, p in enumerate(ps[kind]):
            h = max(np.percentile(vals[kind][2 * i], 90), np.percentile(vals[kind][2 * i + 1], 90)) + 0.04 * top
            ax.plot([3 * i + 1, 3 * i + 1, 3 * i + 2, 3 * i + 2], [h, h + 0.02 * top, h + 0.02 * top, h], color="black", lw=0.8)
            ax.text(3 * i + 1.5, h + 0.03 * top, plab(p), ha="center", va="bottom", fontsize=7)
        ax.set_xticks([1.5, 4.5, 7.5], prots, fontsize=8, style="italic" if kind == "ribo" else "normal")
        ax.set_xlim(0.2, 8.8); ax.set_ylim(0, top * 1.25); ax.set_ylabel(YL[kind], fontsize=8); ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(handles=[Patch(facecolor=COL[kind][0], edgecolor="black", label="Control"), Patch(facecolor=COL[kind][1], edgecolor="black", label=lab)],
                  fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
        fig.savefig(OUT / f"Fig6{panel}_{kind}.pdf", format="pdf", bbox_inches="tight"); plt.close(fig)
        for g, p in zip(prots, ps[kind]):
            rows.append({"panel": f"6{panel}_{kind}", "protein": g, "n_control": int(rich.sum()) if kind != "bulk" else 3,
                         "n_deprivation": int(grp.sum()) if kind != "bulk" else 3, "P_one_sided": p})
S = pd.DataFrame(rows); S.to_csv(OUT / "Fig6abc_stats.csv", index=False); print(S.to_string(index=False)); print("matrix:", MAT)
