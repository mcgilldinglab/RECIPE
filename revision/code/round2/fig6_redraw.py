"""Re-implementation of Fig. 6a-c and Fig. S6a-d from the manuscript legend/Results (the original plotting code was not available).
Validated parts: single-cell groups = Arg3h / Leu3h vs Rich (reproduces the published raw scRibo-seq P values exactly).
Bulk cytoplasmic proteomics = An et al. 2020 Suppl. Table 6 sheet 'Fig.4d' (TMT, UT1-3 vs Arg1-3 / Leu1-3, '_sc' columns, log2).
Usage: fig6_redraw.py OUTDIR LABEL MATRIX_CSV [MATRIX_CSV ...]   (several matrices -> P values per matrix + figures for the first)
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, scanpy as sc
from scipy.stats import mannwhitneyu, ttest_ind, pearsonr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("/scratch/luyingsu/recipe"); A = R / "from_A_round2/proj"
out, label, mats = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]; out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8})
meta = pd.read_csv(A / "brforepridictmeta_dataall.csv", index_col=0); meta = meta[~meta.index.duplicated()]
expn = pd.read_csv(A / "data/sc11619genes422cell_normalized.csv", index_col=0).fillna(0).T
genes = expn.columns.str.split(".").str[0]; expn.columns = genes
cds = pd.read_csv(R / "RECIPE/data/pausing/cds_annotations.csv"); cds["tx"] = cds.transcript_id_x.astype(str).str.split(".").str[0]
bulkref = pd.read_csv(R / "RECIPE/data/bulk/human_reference.csv")
nc3 = cds.drop_duplicates("tx").set_index("tx").NC3.reindex(genes).fillna(0)
y_bulk = np.log2(nc3 / np.median(bulkref.NC3) + 1)
from sklearn.model_selection import train_test_split
valid = np.where(nc3.values != 0)[0]; SPLIT_SEED = int(__import__('os').environ.get('SPLIT_SEED', '42')); tr_, tmp = train_test_split(valid, test_size=0.25, random_state=SPLIT_SEED); te_g, _ = train_test_split(tmp, test_size=0.5, random_state=SPLIT_SEED)  # 3 Dec: SPLIT_SEED (default 42)
if __import__('os').environ.get('SPLIT_CSV'):  # 5 Dec: explicit split file (e.g. the 'known' split): held-out = its test genes
    _sp = pd.read_csv(__import__('os').environ['SPLIT_CSV']); _tx = _sp.transcript_id.astype(str).str.split('.').str[0]
    te_g = np.where(pd.Index(nc3.index.astype(str).str.split('.').str[0]).isin(set(_tx[_sp.split == 'test'])))[0]

# bulk cytoplasmic proteomics (An et al. 2020)
d = pd.read_excel(R / "public/sc_downstream/41586_2020_2446_MOESM9_ESM.xlsx", sheet_name="Fig.4d", header=None)
hdr = next(i for i in range(15) if d.iloc[i].astype(str).str.contains("Gene Symbol").any()); B = d.iloc[hdr + 1:].copy(); B.columns = d.iloc[hdr].astype(str)
um = pd.read_csv(A / "codex/humanensp_enst_uniport.csv"); um.columns = ["X", "protein_id", "transcript_id", "protein"]; um = um.drop_duplicates("protein")
B["enst"] = B["UniProt ID"].astype(str).map(um.set_index("protein").transcript_id.astype(str).str.split(".").str[0])
B = B[B.enst.isin(genes)].drop_duplicates("enst").set_index("enst")
UT = ["UT1_sc", "UT2_sc", "UT3_sc"]


def bulk_down(aa):
    T = [f"{aa}{i}_sc" for i in (1, 2, 3)]
    L = np.log2(B[UT + T].astype(float))
    p = ttest_ind(L[T], L[UT], axis=1, equal_var=False, alternative="less").pvalue
    fc = L[T].mean(1) - L[UT].mean(1)
    return pd.DataFrame({"symbol": B["Gene Symbol"], "bulk_p": p, "bulk_log2fc": fc}).dropna().sort_values("bulk_p"), L, T


# cell-cycle gene lists from the original Fig. 6 notebook
nb = json.load(open(A / "2506代码整合figure6.ipynb"))
src = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "g2m_genes = [" in "".join(c["source"]))
ns = {}; exec(src, ns); S_GENES, G2M_GENES = ns["s_genes"], ns["g2m_genes"]


def cc_scores(X):
    ad = sc.AnnData(X.copy()); ad.var_names = [g.upper() for g in X.columns]
    s = [g for g in S_GENES if g in ad.var_names]; g2 = [g for g in G2M_GENES if g in ad.var_names]
    sc.tl.score_genes_cell_cycle(ad, s_genes=s, g2m_genes=g2, random_state=0)
    return ad.obs[["S_score", "G2M_score", "phase"]]


def analyse(P, tag, draw):
    P = P.loc[:, ~P.columns.duplicated()]; P.columns = P.columns.str.split(".").str[0]
    P = P.reindex(index=expn.index, columns=genes).fillna(0)
    fr = meta.reindex(P.index).fraction; rich = (fr == "Rich").to_numpy()
    res = {"matrix": tag}
    pb = P[rich].mean(0)
    lab = np.where(nc3.values != 0)[0]
    res["6a_all_r"], res["6a_all_n"] = pearsonr(y_bulk.values[lab], pb.values[lab])[0], len(lab)
    res["6a_heldout_r"], res["6a_heldout_n"] = pearsonr(y_bulk.values[te_g], pb.values[te_g])[0], len(te_g)
    raw = np.log1p(expn)
    figs = {}
    for aa in ("Arg", "Leu"):
        bd, L, T = bulk_down(aa)
        pubg = {"Arg": ["YBX1", "PDCD5", "CYC1"], "Leu": ["YBX1", "PDCD5", "POMP"]}[aa]  # proteins shown in the published Fig. 6b/c
        top = pd.concat([bd[bd.symbol.astype(str).str.upper() == g].head(1) for g in pubg])
        bdfc = bd.sort_values("bulk_log2fc")
        for g in pubg:
            res[f"{aa}_{g}_rank_by_p"] = int(np.where(bd.symbol.astype(str).str.upper().values == g)[0][0]) + 1
            res[f"{aa}_{g}_rank_by_fc"] = int(np.where(bdfc.symbol.astype(str).str.upper().values == g)[0][0]) + 1
        grp = (fr == f"{aa}3h").to_numpy()
        for i, (g, r) in enumerate(top.iterrows()):
            res[f"6{'b' if aa == 'Arg' else 'c'}_{i+1}_symbol"] = r.symbol
            res[f"6{'b' if aa == 'Arg' else 'c'}_{i+1}_pred_p"] = mannwhitneyu(P[g][grp], P[g][rich], alternative="less").pvalue
            res[f"6{'b' if aa == 'Arg' else 'c'}_{i+1}_bulk_p"] = r.bulk_p
            res[f"6{'b' if aa == 'Arg' else 'c'}_{i+1}_ribo_p"] = mannwhitneyu(raw[g][grp], raw[g][rich], alternative="less").pvalue
        # S6c/d: bulk-selected down proteins (P < 0.05, log2FC < -0.3) -> protein-set mean, one-sided Welch
        sel = bd[bd.bulk_p < 0.05].sort_values("bulk_log2fc").head(50).index  # 50 strongest bulk decreases (fold-change ranking, as for Fig. 6b/c)
        res[f"S6_{aa}_n_down_proteins"] = len(sel)
        for nm, M in (("pred", P), ("ribo", raw)):
            z = (M[sel] - M[sel].mean()) / M[sel].std().replace(0, np.nan)
            ms = z.mean(1)
            res[f"S6_{aa}_set_{nm}_p"] = ttest_ind(ms[grp], ms[rich], equal_var=False, alternative="less").pvalue
        Lz = L.loc[sel]; Lz = Lz.sub(Lz.mean(1), axis=0); bm = Lz.mean(0)
        res[f"S6_{aa}_set_bulk_p"] = ttest_ind(bm[T], bm[UT], equal_var=False, alternative="less").pvalue
        figs[aa] = (top, grp, sel, L, T)
    # S6a/b: cell-cycle score separation (S-phase vs G2M-phase cells), predicted vs raw
    for nm, M in (("pred", P), ("ribo", raw)):
        cc = cc_scores(M)
        s, g = cc[cc.phase == "S"], cc[cc.phase == "G2M"]
        res[f"S6_cc_{nm}_nS"], res[f"S6_cc_{nm}_nG2M"] = len(s), len(g)
        res[f"S6_cc_{nm}_Sscore_S_vs_G2M_p"] = ttest_ind(s.S_score, g.S_score, equal_var=False, alternative="greater").pvalue if len(s) > 1 and len(g) > 1 else np.nan
        res[f"S6_cc_{nm}_G2Mscore_G2M_vs_S_p"] = ttest_ind(g.G2M_score, s.G2M_score, equal_var=False, alternative="greater").pvalue if len(s) > 1 and len(g) > 1 else np.nan
        if draw: figs[f"cc_{nm}"] = cc
    if draw:
        fig, ax = plt.subplots(1, 2, figsize=(6.5, 3))
        for a, idx, t in ((ax[0], lab, "all proteins"), (ax[1], te_g, "held-out proteins")):
            a.scatter(y_bulk.values[idx], pb.values[idx], s=3, alpha=.4, color="#9B6FA8")
            a.set_xlabel("bulk protein (NC3)"); a.set_ylabel("predicted pseudo-bulk (Rich cells)")
            a.set_title(f"{t}: r = {pearsonr(y_bulk.values[idx], pb.values[idx])[0]:.3f} (n = {len(idx)})")
        plt.tight_layout(); fig.savefig(out / f"Fig6a_{label}.png", dpi=300); fig.savefig(out / f"Fig6a_{label}.pdf"); plt.close(fig)
        for aa, panel in (("Arg", "6b"), ("Leu", "6c")):
            top, grp, sel, L, T = figs[aa]
            fig, ax = plt.subplots(1, 3 * len(top), figsize=(2.0 * 3 * len(top), 2.6))
            for i, (g, r) in enumerate(top.iterrows()):
                for j, (nm, a1, a2) in enumerate((("RECIPE (single cell)", P[g][rich], P[g][grp]), ("bulk proteomics", L.loc[g, UT], L.loc[g, T]),
                                                   ("scRibo-seq (raw)", raw[g][rich], raw[g][grp]))):
                    a = ax[3 * i + j]; a.boxplot([a1, a2], tick_labels=["Rich/UT", f"{aa} 3h"], showfliers=False, widths=.5)
                    a.set_title(f"{r.symbol}\n{nm}", fontsize=7)
            plt.tight_layout(); fig.savefig(out / f"Fig{panel}_{label}.png", dpi=300); fig.savefig(out / f"Fig{panel}_{label}.pdf"); plt.close(fig)
            order = np.argsort(-grp.astype(int))
            fig, ax = plt.subplots(1, 3, figsize=(10, 3.5))
            for a, (nm, M) in zip(ax, (("RECIPE", P), ("scRibo-seq", raw))):
                cells = np.r_[np.where(rich)[0], np.where(grp)[0]]
                Z = M.iloc[cells][sel]; Z = (Z - Z.mean()) / Z.std().replace(0, np.nan)
                a.imshow(Z.T.fillna(0).values, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2); a.set_title(f"{nm}: Rich | {aa}3h cells"); a.set_yticks([])
            Lz = L.loc[sel]; Lz = Lz.sub(Lz.mean(1), axis=0).div(Lz.std(1), axis=0)
            ax[2].imshow(Lz.values, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2); ax[2].set_xticks(range(6), UT + T, rotation=90, fontsize=6); ax[2].set_title("bulk proteomics")
            plt.tight_layout(); fig.savefig(out / f"FigS6{'c' if aa == 'Arg' else 'd'}_{label}.png", dpi=300); plt.close(fig)
        fig, ax = plt.subplots(1, 2, figsize=(6, 3))
        for a, nm in zip(ax, ("pred", "ribo")):
            cc = figs[f"cc_{nm}"]
            for ph, col in (("S", "#C96"), ("G2M", "#69C"), ("G1", "#AAA")):
                c = cc[cc.phase == ph]; a.scatter(c.S_score, c.G2M_score, s=4, color=col, label=f"{ph} (n={len(c)})")
            a.set_xlabel("S score"); a.set_ylabel("G2M score"); a.set_title("RECIPE" if nm == "pred" else "scRibo-seq"); a.legend(fontsize=6, frameon=False)
        plt.tight_layout(); fig.savefig(out / f"FigS6ab_{label}.png", dpi=300); plt.close(fig)
    return res


rows = []
for i, f in enumerate(mats):
    P = pd.read_csv(f, index_col=0)
    if P.shape[0] != 421 and P.shape[1] == 421: P = P.T
    tag = (Path(f).parents[1].name if Path(f).stem == "phase2_predicted_cell_matrix" else Path(f).stem) if len(mats) > 1 else label
    rows.append(analyse(P, tag, draw=(i == 0))); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(out / f"fig6_stats_{label}.csv", index=False)
