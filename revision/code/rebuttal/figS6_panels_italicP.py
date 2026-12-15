"""Italic-P copy (14 Dec, user: P in capital italics): sci() writes $P$ with Liberation Sans mathtext; data and statistics unchanged.
Revised Figure S6 (single-cell Ribo-seq, HEK293T), one PDF per panel, same statistics as code/round2/fig6_redraw.py.
a/b: cell-cycle scores (scanpy score_genes_cell_cycle with the gene lists of the Fig. 6 notebook 2506代码整合figure6.ipynb) of every cell,
     from the RECIPE prediction (a) and from single-cell Ribo-seq (b); one-sided Welch t-tests S score (S > G2M cells) and G2M score
     (G2M > S cells). NOTE: the phase is assigned from the same two scores, so separation is expected by construction.
c/d: the 50 proteins with the strongest decrease in bulk cytoplasmic proteomics (An et al. 2020, '_sc' columns; P < 0.05, ranked by
     log2 fold change) after Arg (c) / Leu (d) deprivation: per-protein z-scores in Rich and Arg3h / Leu3h cells (RECIPE, scRibo-seq) and
     in the bulk samples, plus the protein-set mean per cell / sample; one-sided Welch t-test (deprivation < Rich / UT).
Usage: figS6_panels.py OUT_DIR MATRIX_CSV"""
import json, sys
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd, scanpy as sc  # noqa: E402
from scipy.stats import ttest_ind  # noqa: E402

R = Path(os.environ.get("RECIPE_ROOT", "/scratch/luyingsu/recipe")); A = R / "from_A_round2/proj"  # Nibi (Rorqual: /lustre10/scratch/...)
OUT, MAT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold", "font.size": 7})


def sci(p):
    if not np.isfinite(p):
        return "$P$ not computable"
    if p < 1e-300:
        return "$P$ < 1 × 10$^{-300}$"
    m, e = f"{p:.2e}".split("e")
    return f"$P$ = {float(m):.2f} × 10$^{{{int(e)}}}$"


meta = pd.read_csv(A / "brforepridictmeta_dataall.csv", index_col=0); meta = meta[~meta.index.duplicated()]
expn = pd.read_csv(A / "data/sc11619genes422cell_normalized.csv", index_col=0).fillna(0).T
genes = expn.columns.str.split(".").str[0]; expn.columns = genes
P = pd.read_csv(MAT, index_col=0)
if P.shape[0] != expn.shape[0] and P.shape[1] == expn.shape[0]:
    P = P.T
P = P.loc[:, ~P.columns.duplicated()]; P.columns = P.columns.str.split(".").str[0]; P = P.reindex(index=expn.index, columns=genes).fillna(0)
raw = np.log1p(expn)
fr = meta.reindex(P.index).fraction; rich = (fr == "Rich").to_numpy()

d = pd.read_excel(R / "public/sc_downstream/41586_2020_2446_MOESM9_ESM.xlsx", sheet_name="Fig.4d", header=None)
hdr = next(i for i in range(15) if d.iloc[i].astype(str).str.contains("Gene Symbol").any()); B = d.iloc[hdr + 1:].copy(); B.columns = d.iloc[hdr].astype(str)
um = pd.read_csv(A / "codex/humanensp_enst_uniport.csv"); um.columns = ["X", "protein_id", "transcript_id", "protein"]; um = um.drop_duplicates("protein")
B["enst"] = B["UniProt ID"].astype(str).map(um.set_index("protein").transcript_id.astype(str).str.split(".").str[0])
B = B[B.enst.isin(genes)].drop_duplicates("enst").set_index("enst"); UT = ["UT1_sc", "UT2_sc", "UT3_sc"]

nb = json.load(open(A / "2506代码整合figure6.ipynb"))
src = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "g2m_genes = [" in "".join(c["source"]))
ns = {}; exec(src, ns); S_GENES, G2M_GENES = ns["s_genes"], ns["g2m_genes"]
stats = {}

# ---------- S6a / S6b: cell-cycle scores ----------
for letter, nm, M in (("a", "RECIPE (predicted)", P), ("b", "Single-cell Ribo-seq", raw)):
    ad = sc.AnnData(M.to_numpy(dtype=np.float64)); ad.var_names = [g.upper() for g in M.columns]
    sc.tl.score_genes_cell_cycle(ad, s_genes=[g for g in S_GENES if g in ad.var_names], g2m_genes=[g for g in G2M_GENES if g in ad.var_names], random_state=0)
    cc = ad.obs; s, g = cc[cc.phase == "S"], cc[cc.phase == "G2M"]
    ok = len(s) > 1 and len(g) > 1
    p1 = ttest_ind(s.S_score, g.S_score, equal_var=False, alternative="greater").pvalue if ok else np.nan
    p2 = ttest_ind(g.G2M_score, s.G2M_score, equal_var=False, alternative="greater").pvalue if ok else np.nan
    stats[f"S6{letter}"] = {"n_S": len(s), "n_G2M": len(g), "n_G1": int((cc.phase == "G1").sum()), "S_score_P": p1, "G2M_score_P": p2}
    if os.environ.get("S6_AB_STYLE", "box") == "scatter":  # 12 Dec: scatter version (S6_AB_STYLE=scatter)
        fig, ax = plt.subplots(figsize=(2.4, 2.3))
        for ph, col in (("G1", "#BBBBBB"), ("S", "#E3A66F"), ("G2M", "#6F9FD1")):
            c = cc[cc.phase == ph]; ax.scatter(c.S_score, c.G2M_score, s=5, color=col, label=f"{ph} (n = {len(c)})", lw=0)
        ax.set_xlabel("S score"); ax.set_ylabel("G2M score"); ax.set_title(f"{nm}\nS score: {sci(p1)}\nG2M score: {sci(p2)}", fontsize=6.5)
        ax.legend(frameon=False, fontsize=6, markerscale=1.5); ax.spines[["top", "right"]].set_visible(False)
    else:  # 14 Dec (user): back to the original notebook boxplots (2506代码整合figure6.ipynb cells 19/29): each score, S vs G2M cells
        PAL = {"S": "#72B7DD", "G2M": "#C67BBF"}
        fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.3))
        for ax, col, ttl, p in ((axes[0], "S_score", "S score", p1), (axes[1], "G2M_score", "G2M score", p2)):
            data = [s[col].to_numpy(), g[col].to_numpy()]
            bp = ax.boxplot(data, tick_labels=[f"S\n(n = {len(s)})", f"G2M\n(n = {len(g)})"], widths=0.6, patch_artist=True,
                            flierprops={"marker": "o", "markersize": 1.5, "markeredgewidth": 0, "markerfacecolor": "#666666"},
                            medianprops={"color": "black", "lw": 0.8}, whiskerprops={"lw": 0.6}, capprops={"lw": 0.6}, boxprops={"lw": 0.6})
            for patch, ph in zip(bp["boxes"], ("S", "G2M")): patch.set_facecolor(PAL[ph])
            hi = max(np.max(d) for d in data if len(d)) if ok else 1.0; lo = min(np.min(d) for d in data if len(d)) if ok else 0.0; span = (hi - lo) or 1.0
            ax.plot([1, 1, 2, 2], [hi + .05 * span, hi + .08 * span, hi + .08 * span, hi + .05 * span], color="black", lw=0.6)
            ax.text(1.5, hi + .10 * span, sci(p), ha="center", va="bottom", fontsize=6)
            ax.set_ylim(lo - .05 * span, hi + .30 * span); ax.set_title(ttl, fontsize=7); ax.set_ylabel(ttl if ax is axes[0] else "G2M score")
            ax.spines[["top", "right"]].set_visible(False)
        axes[1].set_ylabel("G2M score"); axes[0].set_ylabel("S score")
        fig.suptitle(f"{nm}: cells by assigned phase", fontsize=7); fig.tight_layout()
    fig.savefig(OUT / f"FigS6{letter}.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- S6c / S6d: bulk-decreased protein sets ----------
for letter, aa in (("c", "Arg"), ("d", "Leu")):
    T = [f"{aa}{i}_sc" for i in (1, 2, 3)]; L = np.log2(B[UT + T].astype(float))
    bp = ttest_ind(L[T], L[UT], axis=1, equal_var=False, alternative="less").pvalue; fc = L[T].mean(1) - L[UT].mean(1)
    bd = pd.DataFrame({"symbol": B["Gene Symbol"], "bulk_p": bp, "bulk_log2fc": fc}).dropna()
    sel = bd[bd.bulk_p < 0.05].sort_values("bulk_log2fc").head(50).index
    grp = (fr == f"{aa}3h").to_numpy(); cells = np.r_[np.where(rich)[0], np.where(grp)[0]]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, float(os.environ.get("S6_CD_H", "4.2"))), gridspec_kw={"height_ratios": [3, 1.3]})  # 12 Dec: S6_CD_H (Letter page)
    res = {"n_proteins": len(sel)}
    for j, (nm, M) in enumerate((("RECIPE (predicted)", P), ("Single-cell Ribo-seq", raw))):
        Z = M.iloc[cells][sel]; Z = (Z - Z.mean()) / Z.std().replace(0, np.nan)
        axes[0, j].imshow(Z.T.fillna(0).values, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2, interpolation="nearest")
        axes[0, j].axvline(rich.sum() - 0.5, color="k", lw=0.6); axes[0, j].set_yticks([]); axes[0, j].set_xticks([rich.sum() / 2, rich.sum() + grp.sum() / 2], ["Rich", f"{aa} 3h"])
        z = (M[sel] - M[sel].mean()) / M[sel].std().replace(0, np.nan); ms = z.mean(1)
        p = ttest_ind(ms[grp], ms[rich], equal_var=False, alternative="less").pvalue; res[f"{nm}_P"] = p
        axes[0, j].set_title(f"{nm}\n{sci(p)}", fontsize=6.5)
        axes[1, j].boxplot([ms[rich].dropna(), ms[grp].dropna()], tick_labels=["Rich", f"{aa} 3h"], showfliers=False, widths=0.5, whis=(10, 90))
        axes[1, j].set_ylabel("protein-set mean z", fontsize=6); axes[1, j].spines[["top", "right"]].set_visible(False)
    Lz = L.loc[sel]; Lz = Lz.sub(Lz.mean(1), axis=0).div(Lz.std(1), axis=0)
    axes[0, 2].imshow(Lz.values, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2, interpolation="nearest"); axes[0, 2].set_yticks([])
    axes[0, 2].set_xticks(range(6), ["UT1", "UT2", "UT3", f"{aa}1", f"{aa}2", f"{aa}3"], rotation=90)
    bm = L.loc[sel].sub(L.loc[sel].mean(1), axis=0).mean(0); pb = ttest_ind(bm[T], bm[UT], equal_var=False, alternative="less").pvalue; res["bulk_P"] = pb
    axes[0, 2].set_title(f"Newly synthesised protein\n(AHA translatome, An et al. 2020)\n{sci(pb)}", fontsize=6.5)
    axes[1, 2].boxplot([bm[UT], bm[T]], tick_labels=["UT", f"{aa}"], showfliers=False, widths=0.5); axes[1, 2].spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Newly synthesised proteins: the {len(sel)} with the strongest decrease after {aa} deprivation (AHA translatome; held out of training)", fontsize=7.5); fig.tight_layout()
    fig.savefig(OUT / f"FigS6{letter}.pdf", bbox_inches="tight"); plt.close(fig); stats[f"S6{letter}"] = res

pd.DataFrame([{"panel": k, **{kk: vv for kk, vv in v.items()}} for k, v in stats.items()]).to_csv(OUT / "FigS6_stats.csv", index=False)
print(json.dumps(stats, indent=1, default=float))
