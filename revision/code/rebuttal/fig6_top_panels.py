"""Fig. 6 deprivation panels, 'top-protein' versions (5 Dec 2026), two directions compared:
  A (translatome -> prediction): the 50 strongest decreases of the AHA translatome (one-sided Welch P < 0.05, ranked by log2 FC; the
    S6c/d set, held out of the condition-module targets) vs the other candidate proteins: is their PREDICTED change more negative?
  B (prediction -> translatome): the 50 strongest PREDICTED decreases among the candidate proteins vs the other candidates: is their
    MEASURED translatome change more negative? Control: the 50 strongest decreases of raw single-cell Ribo-seq.
Candidate proteins: proteins with a translatome value in both conditions that were NOT condition-module targets (i.e. not a training
gene of the split, or held out for the downstream tests), so no tested protein was used for training.
Prediction / Ribo-seq change: pseudo-bulk log2 FC deprivation 3 h vs Rich (prediction on the protein scale 2^P - 1; Ribo-seq library-
size normalised). Measured: log2 FC of the AHA translatome (An et al. 2020), unnormalised as published. Tests: one-sided Mann-Whitney
(top < rest); overlap of the two top-50 lists: hypergeometric P.
Usage (env SPLIT_SEED): fig6_top_panels.py OUT_DIR MATRIX_CSV [SPLIT_CSV]"""
import os, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import hypergeom, mannwhitneyu, ttest_ind  # noqa: E402

R = Path("/lustre10/scratch/luyingsu/recipe"); A = R / "from_A_round2/proj"
OUT, MAT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SPLIT = Path(sys.argv[3]) if len(sys.argv) > 3 else R / f"revision/server_b/results/sc_unified_split/single_cell_split_rs{os.environ.get('SPLIT_SEED', '42')}.csv"
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 7})
C_TOP, C_REST, C_RIBO = "#8E6C8A", "#C9C9C9", "#7F7F7F"
N_TOP = 50

raw = pd.read_csv(A / "data/sc11619genes422cell.csv", index_col=0).fillna(0); raw.index = raw.index.astype(str).str.split(".").str[0]
cells, genes = raw.columns, raw.index
meta = pd.read_csv(A / "brforepridictmeta_dataall.csv", index_col=0); meta = meta[~meta.index.duplicated()]; fr = meta.reindex(cells).fraction.to_numpy(); rich = fr == "Rich"
P = pd.read_csv(MAT, index_col=0)
if P.shape[0] != len(cells): P = P.T
P.columns = P.columns.astype(str).str.split(".").str[0]; P = P.loc[:, ~P.columns.duplicated()].reindex(index=cells, columns=genes).fillna(0)
Q = np.maximum(np.exp2(P.to_numpy(np.float64)) - 1, 0); X = raw.to_numpy(np.float64).T; X = X / X.sum(1, keepdims=True) * 1e4
d = pd.read_excel(R / "public/sc_downstream/41586_2020_2446_MOESM9_ESM.xlsx", sheet_name="Fig.4d", header=None)
hdr = next(i for i in range(15) if d.iloc[i].astype(str).str.contains("Gene Symbol").any()); B = d.iloc[hdr + 1:].copy(); B.columns = d.iloc[hdr].astype(str)
um = pd.read_csv(A / "codex/humanensp_enst_uniport.csv"); um.columns = ["X", "protein_id", "transcript_id", "protein"]; um = um.drop_duplicates("protein")
B["enst"] = B["UniProt ID"].astype(str).map(um.set_index("protein").transcript_id.astype(str).str.split(".").str[0])
B = B[B.enst.isin(set(genes))].drop_duplicates("enst").set_index("enst"); UT = ["UT1_sc", "UT2_sc", "UT3_sc"]
sp_ = pd.read_csv(SPLIT); train = set(sp_.transcript_id.astype(str).str.split(".").str[0][sp_.split == "train"])
meas, p_down = {}, {}
for aa in ("Arg", "Leu"):
    T = [f"{aa}{i}_sc" for i in (1, 2, 3)]; L = np.log2(B[UT + T].astype(float))
    meas[aa] = L[T].mean(1) - L[UT].mean(1); p_down[aa] = pd.Series(ttest_ind(L[T], L[UT], axis=1, equal_var=False, alternative="less").pvalue, index=B.index)
both = pd.concat(meas, axis=1).dropna().index
held = set(B.index[B["Gene Symbol"].astype(str).str.upper().isin(["YBX1", "PDCD5", "CYC1", "POMP"])])
s6 = {}
for aa in ("Arg", "Leu"):
    dd = pd.DataFrame({"fc": meas[aa], "p": p_down[aa]}).dropna(); s6[aa] = list(dd[dd.p < 0.05].sort_values("fc").head(N_TOP).index); held |= set(s6[aa])
pool = [t for t in both if (t not in train) or (t in held)]  # never a condition-module target
gidx = pd.Index(genes)

def pb_fc(M, gi, grp, eps):
    return np.log2((M[grp][:, gi].mean(0) + eps) / (M[rich][:, gi].mean(0) + eps))

stats = []
fig, axes = plt.subplots(2, 2, figsize=(5.6, 4.6))
for r_, aa in enumerate(("Arg", "Leu")):
    grp = fr == f"{aa}3h"; gi = gidx.get_indexer(pool); m = meas[aa].reindex(pool).to_numpy()
    pf = pb_fc(Q, gi, grp, 1e-6); rf = pb_fc(X, gi, grp, 1.0)
    D = pd.DataFrame({"meas": m, "pred": pf, "ribo": rf}, index=pool)
    # ---- A: translatome top -> predicted / Ribo-seq change ---------------------------------------------------------------------------
    top = D.index.isin(s6[aa]); ax = axes[r_, 0]
    data = [D.pred[top], D.pred[~top], D.ribo[top], D.ribo[~top]]
    bp = ax.boxplot(data, positions=[0, 0.8, 2.2, 3.0], widths=0.6, showfliers=False, patch_artist=True, whis=(10, 90), medianprops={"color": "k"})
    for patch, c in zip(bp["boxes"], (C_TOP, C_REST, C_RIBO, C_REST)): patch.set_facecolor(c); patch.set_linewidth(0.6)
    pA = mannwhitneyu(D.pred[top], D.pred[~top], alternative="less").pvalue; pAr = mannwhitneyu(D.ribo[top], D.ribo[~top], alternative="less").pvalue
    ax.set_xticks([0, 0.8, 2.2, 3.0], [f"top {N_TOP}\ntranslatome", "other", f"top {N_TOP}\ntranslatome", "other"], fontsize=6)
    ax.set_ylabel(f"Single-cell log$_2$ FC ({aa} 3 h vs Rich)"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"A  {aa}: translatome top -> single-cell change\nRECIPE P = {pA:.1e}   Ribo-seq P = {pAr:.2f}", fontsize=6.5)
    ax.text(0.4, 1.0, "RECIPE", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6); ax.text(2.6, 1.0, "Ribo-seq", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6)
    # ---- B: predicted top -> measured translatome change --------------------------------------------------------------------------
    ptop = D.pred.nsmallest(N_TOP).index; rtop = D.ribo.nsmallest(N_TOP).index; ax = axes[r_, 1]
    data = [D.meas[ptop], D.meas[~D.index.isin(ptop)], D.meas[rtop], D.meas[~D.index.isin(rtop)]]
    bp = ax.boxplot(data, positions=[0, 0.8, 2.2, 3.0], widths=0.6, showfliers=False, patch_artist=True, whis=(10, 90), medianprops={"color": "k"})
    for patch, c in zip(bp["boxes"], (C_TOP, C_REST, C_RIBO, C_REST)): patch.set_facecolor(c); patch.set_linewidth(0.6)
    pB = mannwhitneyu(D.meas[ptop], D.meas[~D.index.isin(ptop)], alternative="less").pvalue; pBr = mannwhitneyu(D.meas[rtop], D.meas[~D.index.isin(rtop)], alternative="less").pvalue
    ax.set_xticks([0, 0.8, 2.2, 3.0], [f"top {N_TOP}\nRECIPE", "other", f"top {N_TOP}\nRibo-seq", "other"], fontsize=6)
    ax.set_ylabel(f"Measured translatome log$_2$ FC ({aa})"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"B  {aa}: single-cell top -> translatome change\nRECIPE P = {pB:.1e}   Ribo-seq P = {pBr:.2f}", fontsize=6.5)
    ov = len(set(ptop) & set(s6[aa]) & set(D.index)); n_s6 = int(top.sum()); pov = hypergeom.sf(ov - 1, len(D), n_s6, N_TOP)
    ovr = len(set(rtop) & set(s6[aa])); povr = hypergeom.sf(ovr - 1, len(D), n_s6, N_TOP)
    stats.append({"aa": aa, "n_candidates": len(D), "n_translatome_top_in_pool": n_s6,
                  "A_pred_median_top": D.pred[top].median(), "A_pred_median_rest": D.pred[~top].median(), "A_pred_P": pA,
                  "A_ribo_median_top": D.ribo[top].median(), "A_ribo_median_rest": D.ribo[~top].median(), "A_ribo_P": pAr,
                  "B_meas_median_predtop": D.meas[ptop].median(), "B_meas_median_rest": D.meas[~D.index.isin(ptop)].median(), "B_pred_P": pB,
                  "B_meas_median_ribotop": D.meas[rtop].median(), "B_ribo_P": pBr, "overlap_pred_top": ov, "overlap_pred_P": pov,
                  "overlap_ribo_top": ovr, "overlap_ribo_P": povr})
fig.tight_layout(); fig.savefig(OUT / "Fig6_top_protein_panels.pdf", bbox_inches="tight"); plt.close(fig)
S = pd.DataFrame(stats); S.to_csv(OUT / "Fig6_top_protein_stats.csv", index=False); print(S.T.to_string()); print("matrix:", MAT)
