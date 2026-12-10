"""8 Dec (user: new Fig. 6 b/c from mouse tissue): RIBOmap mouse brain (Zeng et al. 2023), RECIPE single-cell module with the revised
code (head_mode gene, unsmoothed deviation, same-tissue phase 0; run results/tissue_ribomap/s0_p42brain_r4), truth = proteomes of acutely
isolated astrocytes, microglia, neurons and oligodendrocytes (Sharma et al. 2015, LFQ, >= 2 of 3 replicates). Test genes of the run
(never a training label) with truth in all four types (n = 182). Cell-type values = mean over the cells of the type (RECIPE on the protein
scale, mean over the phase-2 seeds; RIBOmap / STARmap RNA library-size normalised), log2 - exactly as code/tissue/brain_ribomap_eval.py.
  b: one panel per cell type: predicted protein abundance vs measured protein abundance (style of Fig. 6a); r for RECIPE, RIBOmap
     translation and STARmap RNA of the same cells / genes in the title.
  c: differences between cell types (each gene centred on its mean over the four types): RECIPE vs measured (left); pooled Pearson r with
     95% bootstrap CI (1,000 resamples of genes) for STARmap RNA, RIBOmap and RECIPE, and the split-half agreement of the proteome itself.
Usage: fig6_brain_panels.py OUT_DIR [RUN_DIR]"""
import glob, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd, scipy.sparse as sp  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402

R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"; SB = R / "revision/server_b"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
D = Path(sys.argv[2]) if len(sys.argv) > 2 else SB / "results/tissue_ribomap/s0_p42brain_r4"
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 7})

G = pd.read_csv(D / "genes.csv"); C = pd.read_csv(D / "cells.csv"); raw = np.load(D / "raw_counts.npy")
NEUR = {"Telencephalon projecting neurons", "Telencephalon interneurons", "Di/Mesencephalon neurons"}
def typ(l2):
    if l2 in ("Astrocyte", "Microglia", "Oligodendrocyte"): return l2
    if l2 in NEUR or str(l2).startswith("Cholinergic"): return "Neuron"
    return None
TYPES = ["Astrocyte", "Microglia", "Neuron", "Oligodendrocyte"]; ct = C.level_2.map(typ).to_numpy()
def norm(cnt):
    tot = cnt.sum(0); return cnt / np.where(tot > 0, tot, 1) * np.median(tot[tot > 0])
def type_means(Mn, labels):
    out = pd.DataFrame({t: Mn[:, labels == t].mean(1) for t in TYPES}, index=G.transcript_id); return np.log2(out + 0.1 * np.median(out.values[out.values > 0]))
METH = {"RIBOmap translation": type_means(norm(raw), ct)}
runs = []
for f in sorted(glob.glob(str(D / "prediction_seed*.npy"))):
    P = np.maximum(np.exp2(np.load(f).astype(np.float64)) - 1, 0).T
    runs.append(pd.DataFrame({t: np.log2(P[:, ct == t].mean(1) + 1) for t in TYPES}, index=G.transcript_id))
METH["RECIPE"] = sum(runs) / len(runs)
meta = pd.read_csv(TV / "ribomap/tissue_metadata.csv", skiprows=[1]).set_index("NAME"); st = meta[(meta.protocol == "STARmap") & meta.level_2.map(typ).notna()]
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
sym2tx = {}
for s_, t_ in zip(bm[bm.tx.isin(set(G.transcript_id))].symbol, bm[bm.tx.isin(set(G.transcript_id))].tx): sym2tx.setdefault(s_, t_)
z_ = np.load(TV / "ribomap/ribomap_starmap_raw.npz", allow_pickle=False); M_ = sp.csr_matrix((z_["data"], z_["indices"], z_["indptr"]), shape=tuple(z_["shape"]))
ci = pd.Index(z_["cells"]).get_indexer(st.index); S = pd.DataFrame(M_[:, ci].toarray(), index=z_["genes"], columns=st.index)
S = S[S.index.isin(sym2tx.keys())]; S.index = [sym2tx[x] for x in S.index]; S = S.groupby(level=0).sum().reindex(G.transcript_id).fillna(0)
METH["STARmap RNA"] = type_means(norm(S[st.index].to_numpy(np.float64)), st.level_2.map(typ).to_numpy())
pg = pd.read_csv(TV / "sharma2015/singleshot/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+") & (pg.get("Only identified by site") != "+")]
ref = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); prot2tx = dict(zip(ref.protein_id_x.str.split(".").str[0], ref.transcript_id.str.split(".").str[0]))
up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot
def pg_tx(row):
    for a in str(row["Majority protein IDs"]).split(";"):
        p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return sym2tx.get(str(row["Gene names"]).split(";")[0])
pg["tx"] = pg.apply(pg_tx, axis=1); pg = pg.dropna(subset=["tx"])
ISO = {"Astrocyte": "Brain Astrocytes", "Microglia": "Brain Microglia", "Neuron": "Brain Neurons", "Oligodendrocyte": "Brain Oligodendrocytes"}
T = pd.DataFrame(index=pg.tx.unique()); REP = {}
for t, nm in ISO.items():
    L = pg[[f"LFQ intensity {nm} {i}" for i in (1, 2, 3)]].replace(0, np.nan); v = L.mean(1).where(L.notna().sum(1) >= 2)
    T[t] = pd.Series(v.to_numpy(), index=pg.tx).groupby(level=0).max()
    REP[t] = np.log2(pd.DataFrame(L.to_numpy(), index=pg.tx).groupby(level=0).max().reindex(G.transcript_id))
T = np.log2(T.reindex(G.transcript_id))
m = G.split.eq("test").to_numpy() & T.notna().all(1).to_numpy(); n = int(m.sum()); print("test genes with truth in all 4 types", n)
cen = lambda X: X.sub(X.mean(1), axis=0)  # noqa: E731

# ---------- 8 Dec v2 (user): b = training genes ("known"), c = test genes ("unknown"); RECIPE vs measured protein of each isolated cell
# type. The training labels are the WHOLE-BRAIN proteome, so the cell-type proteomes are unseen for both gene sets. No method comparison
# in the figure (Fig. 7 = benchmark); RIBOmap / STARmap / label-proteome r and the between-type statistics are kept in the CSV only.
ALL = T.notna().all(1).to_numpy(); lab_ = G.label.to_numpy(dtype=float)
PL = {"Astrocyte": "astrocytes", "Microglia": "microglia", "Neuron": "neurons", "Oligodendrocyte": "oligodendrocytes"}
SETS = {"b": ("train", "Training genes"), "c": ("test", "Test genes (unmeasured)")}
def pad(a):
    lo, hi = float(np.min(a)), float(np.max(a)); d = 0.04 * (hi - lo); return lo - d, hi + d
lim = {}
for t in TYPES:
    ok = ALL & G.split.isin(["train", "test"]).to_numpy(); lim[t] = (pad(T[ok][t]), pad(METH["RECIPE"][ok][t]))
rows = []
for panel, (sp_, lab) in SETS.items():
    mm = ALL & G.split.eq(sp_).to_numpy(); nn = int(mm.sum())
    for t in TYPES:
        x, y = T[mm][t].to_numpy(), METH["RECIPE"][mm][t].to_numpy(); r, p = pearsonr(x, y)
        fig = plt.figure(figsize=(1.9, 2.0)); ax = fig.add_axes([0.24, 0.25, 0.72, 0.56])
        ax.scatter(x, y, s=4 if nn > 300 else 6, color="#C7B0C4", lw=0.2, edgecolor="#8E6F8B", alpha=0.6 if nn > 300 else 0.85)
        k_, b_ = np.polyfit(x, y, 1); xs = np.linspace(*lim[t][0], 10); ax.plot(xs, k_ * xs + b_, color="#5A3D57", lw=0.8)
        ax.set_xlim(lim[t][0]); ax.set_ylim(lim[t][1])
        ax.set_xlabel(f"Measured protein abundance\n(isolated {PL[t]}, log$_2$ LFQ)", fontsize=6); ax.set_ylabel("RECIPE predicted protein (log$_2$)", fontsize=6)
        ps_ = f"{p:.1e}".split("e"); ptxt = f"{float(ps_[0]):.1f} × 10$^{{{int(ps_[1])}}}$"
        ax.set_title(f"{t}\n{lab} (n = {nn})\n$r$ = {r:.2f}, $P$ = {ptxt}", fontsize=6)
        ax.tick_params(labelsize=5.5); ax.spines[["top", "right"]].set_visible(False)
        stem = f"Fig6{panel}_{'known' if sp_ == 'train' else 'unknown'}_{t}"; fig.savefig(OUT / f"{stem}.pdf"); fig.savefig(OUT / f"{stem}.png", dpi=250); plt.close(fig)
        fin = np.isfinite(lab_[mm])
        rows.append({"panel": f"6{panel}", "genes": sp_, "cell_type": t, "n_genes": nn, "r_RECIPE": r, "P_RECIPE": p,
                     **{f"r_{k}": pearsonr(x, METH[k][mm][t].to_numpy())[0] for k in METH if k != "RECIPE"},
                     "r_wholebrain_label_as_predictor": pearsonr(x[fin], lab_[mm][fin])[0]})
# between-cell-type differences (test genes), CSV only
m = ALL & G.split.eq("test").to_numpy(); n = int(m.sum()); Tc = cen(T[m]); rng = np.random.default_rng(0); idx = np.arange(n)
for k in ("STARmap RNA", "RIBOmap translation", "RECIPE"):
    X = cen(METH[k][m]).values; Y = Tc.values; bs = [pearsonr(X[b].ravel(), Y[b].ravel())[0] for b in (rng.choice(idx, n) for _ in range(1000))]
    rows.append({"panel": "between-type (CSV only)", "genes": "test", "method": k, "n_genes": n, "pooled_r": pearsonr(X.ravel(), Y.ravel())[0],
                 "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)})
A_ = pd.DataFrame({t: REP[t].iloc[:, 0] for t in TYPES})[m]; B_ = pd.DataFrame({t: REP[t].iloc[:, 1:].mean(1) for t in TYPES})[m]; ok = A_.notna().all(1) & B_.notna().all(1)
rows.append({"panel": "between-type (CSV only)", "genes": "test", "method": "proteome split-half (rep 1 vs reps 2-3)", "n_genes": int(ok.sum()),
             "pooled_r": pearsonr(cen(A_[ok]).values.ravel(), cen(B_[ok]).values.ravel())[0]})
pd.DataFrame(rows).to_csv(OUT / "Fig6bc_brain_stats.csv", index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))
