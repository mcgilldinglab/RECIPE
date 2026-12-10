"""Revised Fig. 6b,c (5 Dec 2026): deprivation-induced change (log2 fold change, deprivation 3 h vs control) of the RECIPE prediction, the
measured AHA translatome (newly synthesised protein; An et al. 2020, Suppl. Table 6 'Fig.4d', '_sc' columns, no loading normalisation as
in the source) and raw single-cell Ribo-seq, for the representative proteins (Arg: YBX1, PDCD5, CYC1; Leu: YBX1, PDCD5, POMP) and
proteome-wide on held-out proteins (test genes of the split: never used for training, neither abundance nor translatome targets).
Prediction: per-cell output P = log2(protein/median + 1) -> pseudo-bulk log2 FC = log2(mean_dep(2^P - 1) / mean_Rich(2^P - 1)).
Ribo-seq: library-size-normalised counts, pseudo-bulk log2 FC with a pseudo-count of 1 per 10^4 normalised counts.
Error bars: single-cell quantities 95% bootstrap CI over cells (1,000 resamples); translatome SD over the 3 replicate FCs.
Usage (env SPLIT_SEED = split): fig6_fc_panels.py OUT_DIR MATRIX_CSV"""
import os, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

R = Path("/lustre10/scratch/luyingsu/recipe"); A = R / "from_A_round2/proj"
OUT, MAT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True); S = int(os.environ.get("SPLIT_SEED", "42"))
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 7})
COL = {"pred": "#8E6C8A", "meas": "#4F7CA8", "ribo": "#A6A6A6"}
LAB = {"pred": "RECIPE prediction\n(single cells)", "meas": "Measured translatome\n(AHA, bulk)", "ribo": "Raw single-cell\nRibo-seq"}

# ---- data -----------------------------------------------------------------------------------------------------------------------------
raw = pd.read_csv(A / "data/sc11619genes422cell.csv", index_col=0).fillna(0); raw.index = raw.index.astype(str).str.split(".").str[0]
cells = raw.columns; genes = raw.index
meta = pd.read_csv(A / "brforepridictmeta_dataall.csv", index_col=0); meta = meta[~meta.index.duplicated()]; fr = meta.reindex(cells).fraction.to_numpy()
P = pd.read_csv(MAT, index_col=0)
if P.shape[0] != len(cells): P = P.T
P.columns = P.columns.astype(str).str.split(".").str[0]; P = P.loc[:, ~P.columns.duplicated()].reindex(index=cells, columns=genes).fillna(0)
Q = np.maximum(np.exp2(P.to_numpy(np.float64)) - 1, 0)                     # predicted protein scale (per cell x gene)
X = raw.to_numpy(np.float64).T; X = X / X.sum(1, keepdims=True) * 1e4       # Ribo-seq, library-size normalised (per cell x gene)
d = pd.read_excel(R / "public/sc_downstream/41586_2020_2446_MOESM9_ESM.xlsx", sheet_name="Fig.4d", header=None)
hdr = next(i for i in range(15) if d.iloc[i].astype(str).str.contains("Gene Symbol").any()); B = d.iloc[hdr + 1:].copy(); B.columns = d.iloc[hdr].astype(str)
um = pd.read_csv(A / "codex/humanensp_enst_uniport.csv"); um.columns = ["X", "protein_id", "transcript_id", "protein"]; um = um.drop_duplicates("protein")
B["enst"] = B["UniProt ID"].astype(str).map(um.set_index("protein").transcript_id.astype(str).str.split(".").str[0])
B = B[B.enst.isin(set(genes))].drop_duplicates("enst").set_index("enst"); UT = ["UT1_sc", "UT2_sc", "UT3_sc"]
gidx = pd.Index(genes)
cds = pd.read_csv(R / "RECIPE/data/pausing/cds_annotations.csv"); cds["tx"] = cds.transcript_id_x.astype(str).str.split(".").str[0]
nc3 = cds.drop_duplicates("tx").set_index("tx").NC3.reindex(genes).fillna(0).to_numpy(); valid = np.where(nc3 != 0)[0]
_, tmp = train_test_split(valid, test_size=0.25, random_state=S); te, _ = train_test_split(tmp, test_size=0.5, random_state=S)
if os.environ.get("SPLIT_CSV"):
    _sp = pd.read_csv(os.environ["SPLIT_CSV"]); te = np.where(gidx.isin(set(_sp.transcript_id.astype(str).str.split(".").str[0][_sp.split == "test"])))[0]
test_genes = set(genes[te])
rng = np.random.default_rng(0); rich = fr == "Rich"

def sc_fc(M, gi, grp, boot=1000):
    a, b = M[grp][:, gi], M[rich][:, gi]; eps = 1e-6 if M is Q else 1.0
    fc = np.log2((a.mean(0) + eps) / (b.mean(0) + eps))
    if not boot: return fc
    bs = [np.log2((a[rng.integers(0, len(a), len(a))].mean(0) + eps) / (b[rng.integers(0, len(b), len(b))].mean(0) + eps)) for _ in range(boot)]
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0); return fc, lo, hi

stats = []
for aa, prots, letter in (("Arg", ["YBX1", "PDCD5", "CYC1"], "b"), ("Leu", ["YBX1", "PDCD5", "POMP"], "c")):
    grp = fr == f"{aa}3h"; T = [f"{aa}{i}_sc" for i in (1, 2, 3)]; L = np.log2(B[UT + T].astype(float))
    meas_rep = L[T].sub(L[UT].mean(1), axis=0); meas = meas_rep.mean(1); meas_sd = meas_rep.std(1)
    # ---- representative proteins --------------------------------------------------------------------------------------------------
    sym2tx = {str(s).upper(): t for t, s in B["Gene Symbol"].items()}
    fig, ax = plt.subplots(figsize=(2.9, 2.2)); w = 0.26
    for j, p in enumerate(prots):
        t = sym2tx[p]; gi = [gidx.get_loc(t)]
        pf, plo, phi = (v[0] for v in sc_fc(Q, gi, grp)); rf, rlo, rhi = (v[0] for v in sc_fc(X, gi, grp)); mf, ms = meas[t], meas_sd[t]
        for k, (key, v, lo, hi) in enumerate((("pred", pf, pf - plo, phi - pf), ("meas", mf, ms, ms), ("ribo", rf, rf - rlo, rhi - rf))):
            ax.bar(j + (k - 1) * w, v, w * 0.92, color=COL[key], yerr=[[lo], [hi]], capsize=1.5, error_kw={"lw": 0.6}, label=LAB[key] if j == 0 else None, lw=0)
        stats.append({"panel": f"6{letter}", "aa": aa, "protein": p, "pred_log2fc": pf, "pred_ci": f"[{plo:.2f}, {phi:.2f}]", "translatome_log2fc": mf,
                      "translatome_sd": ms, "ribo_log2fc": rf, "ribo_ci": f"[{rlo:.2f}, {rhi:.2f}]"})
    ax.axhline(0, color="k", lw=0.6); ax.set_xticks(range(len(prots)), prots); ax.set_ylabel(f"log$_2$ fold change\n({aa} deprivation 3 h vs control)")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=5.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1)
    fig.savefig(OUT / f"Fig6{letter}_fold_change.pdf", bbox_inches="tight"); plt.close(fig)
    # ---- proteome-wide, held-out proteins -------------------------------------------------------------------------------------------
    ho = [t for t in meas.index if t in test_genes and np.isfinite(meas[t])]; gi = gidx.get_indexer(ho); m = meas[ho].to_numpy()
    pf = sc_fc(Q, gi, grp, boot=0); rf = sc_fc(X, gi, grp, boot=0)
    fig, ax = plt.subplots(figsize=(2.4, 2.3)); lo_, hi_ = np.nanpercentile(np.r_[m, pf, rf], [0.5, 99.5]); lim = (min(lo_, -3.2), max(hi_, 1.0))
    ax.scatter(m, rf, s=5, color=COL["ribo"], lw=0, alpha=0.7, label="Raw single-cell Ribo-seq"); ax.scatter(m, pf, s=5, color=COL["pred"], lw=0, alpha=0.8, label="RECIPE prediction")
    ax.plot(lim, lim, "k--", lw=0.6); ax.axhline(0, color="#777", lw=0.4); ax.axvline(0, color="#777", lw=0.4); ax.set_xlim(lim); ax.set_ylim(lim)
    rp, pp = pearsonr(m, pf); rr, pr = pearsonr(m, rf); bp, br = np.mean(pf - m), np.mean(rf - m)
    ax.text(0.03, 0.97, f"RECIPE: r = {rp:.2f}, mean bias = {bp:+.2f}\nRibo-seq: r = {rr:.2f}, mean bias = {br:+.2f}\nn = {len(ho)} held-out proteins",
            transform=ax.transAxes, va="top", fontsize=5.5)
    ax.set_xlabel("Measured translatome log$_2$ FC (AHA, bulk)"); ax.set_ylabel("Single-cell log$_2$ FC (pseudo-bulk)")
    ax.set_title(f"{aa} deprivation, held-out proteins", fontsize=7); ax.legend(frameon=False, fontsize=5.5, loc="lower right", markerscale=1.5)
    ax.spines[["top", "right"]].set_visible(False); fig.savefig(OUT / f"Fig6{letter}_heldout_scatter.pdf", bbox_inches="tight"); plt.close(fig)
    stats.append({"panel": f"6{letter}_heldout", "aa": aa, "n": len(ho), "pred_r": rp, "pred_p": pp, "pred_mean_bias": bp, "pred_rmse": np.sqrt(np.mean((pf - m) ** 2)),
                  "ribo_r": rr, "ribo_p": pr, "ribo_mean_bias": br, "ribo_rmse": np.sqrt(np.mean((rf - m) ** 2))})
pd.DataFrame(stats).to_csv(OUT / "Fig6bc_fold_change_stats.csv", index=False); print(pd.DataFrame(stats).round(3).to_string())
print("matrix:", MAT)
