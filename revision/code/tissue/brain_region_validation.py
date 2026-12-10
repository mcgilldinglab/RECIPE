"""9 Dec (user: spatial validation against brain-region proteomes). RIBOmap rep1 section (Zeng et al. 2023). No published region labels in
the deposited files, so each cell gets a region from the region-specific neuron subtypes (author level_3 annotation) among its K nearest
cells: cortex (TEGLU L2_3/L4_5/L5/L6/L6a), hippocampus (TEGLU CA1/CA2/CA3, DGGRC), striatum (MSN), thalamus (DEGLU1/2); white matter =
neighbourhood with >= 60% oligodendrocytes (OLG1/2) and <= 10% neurons. A region needs >= 40% of the marker neurons in the neighbourhood.
Truth: Sharma et al. 2015 region proteomes (same MaxQuant search; MotorCortex, Ventral Hippocampus, Striatum, Thalamus, Corpus Callosum;
LFQ mean of >= 2 valid). Model run RUN_DIR (label = whole-brain proteome, the same for every region). TEST genes with truth in all regions.
Per region: RECIPE = log2(mean over the region's cells of the predicted protein (linear) + 1); RIBOmap = log2 of the library-size
normalised mean + 1. Metrics: within-region level r (RECIPE vs RIBOmap input) and between-region differences (each gene centred over
regions; pooled r), bootstrap over genes (1,000) of RECIPE - RIBOmap. Outputs OUT_DIR: region_map.png/pdf, region_stats.csv.
Usage: brain_region_validation.py RUN_DIR OUT_DIR [K]"""
import glob, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402
R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"
D, OUT = Path(sys.argv[1]), Path(sys.argv[2]); K = int(sys.argv[3]) if len(sys.argv) > 3 else 50; OUT.mkdir(parents=True, exist_ok=True)
import os; REPL = os.environ.get("REPLICATE", "rep1"); SP = pd.read_csv(TV / f"ribomap_spatial/tissue_spatial_RIBOmap_{REPL}.csv", skiprows=[1]).set_index("NAME")
AUTH = {"Isocortex": "Cortex", "Hippocampal region": "Hippocampus", "Cerebal nuclei": "Striatum", "Thalamus": "Thalamus", "Fiber tracts": "White matter"}  # 9 Dec: author region (Allen division) -> Sharma region
REG = {"Cortex": {"TEGLU L2_3", "TEGLU L4_5", "TEGLU L5", "TEGLU L6", "TEGLU L6a"}, "Hippocampus": {"TEGLU CA1", "TEGLU CA2", "TEGLU CA3", "DGGRC"},
       "Striatum": {"MSN"}, "Thalamus": {"DEGLU1", "DEGLU2"}}
TRUTH = {"Cortex": "MotorCortex", "Hippocampus": "Ventral Hippocampus", "Striatum": "Striatum", "Thalamus": "Thalamus", "White matter": "Corpus Callosum"}
xy = SP[["X", "Y"]].to_numpy(float); l3 = SP.level_3.astype(str).to_numpy(); l1 = SP.level_1.astype(str).to_numpy()
_, nn = NearestNeighbors(n_neighbors=K).fit(xy).kneighbors(xy)
region = np.full(len(SP), "Unassigned", dtype=object); neur = (l1 == "Neuronal cell")
frac = {r: np.isin(l3, list(s))[nn].mean(1) for r, s in REG.items()}; nf = neur[nn].mean(1); of = np.isin(l3, ["OLG1", "OLG2"])[nn].mean(1)
nmark = np.column_stack([np.isin(l3, list(s))[nn].sum(1) for s in REG.values()]); nneu = neur[nn].sum(1)
best = nmark.argmax(1); share = nmark.max(1) / np.maximum(nneu, 1)
ok = (share >= 0.4) & (nneu >= 0.2 * K); region[ok] = np.array(list(REG))[best[ok]]
region[(of >= 0.6) & (nf <= 0.1)] = "White matter"
SP["region_nbhd"] = region
if os.environ.get("REGION_SOURCE") == "author":  # 9 Dec: author region labels (rep2 only), agreement with the neighbourhood rule printed
    a = pd.read_csv(TV / "ribomap_regions/rep2_cell_regions.csv").drop_duplicates("NAME").set_index("NAME").region.reindex(SP.index)
    print(pd.crosstab(a.fillna("NA"), SP.region_nbhd).to_string(), flush=True)
    region = a.map(AUTH).fillna("Unassigned").to_numpy(dtype=object)
    lab_ = (a.map(AUTH).notna()) & (SP.region_nbhd != "Unassigned"); print("neighbourhood rule agrees with author region on", f"{(a.map(AUTH)[lab_] == SP.region_nbhd[lab_]).mean():.3f}", "of cells assigned by both", flush=True)
SP["region"] = region; print(pd.Series(region).value_counts().to_string(), flush=True)
COLS = {"Cortex": "#4F7CAC", "Hippocampus": "#C8553D", "Striatum": "#E3A66F", "Thalamus": "#8E6F8B", "White matter": "#5B9E6F", "Unassigned": "#E0E0E0"}
fig, ax = plt.subplots(figsize=(3.2, 2.6))
for r_, c_ in COLS.items():
    m_ = region == r_; ax.scatter(xy[m_, 0], xy[m_, 1], s=0.15, color=c_, lw=0, rasterized=True, label=f"{r_} ({m_.sum():,})")
ax.set_aspect("equal"); ax.axis("off"); ax.legend(frameon=False, markerscale=12, fontsize=6, loc="center left", bbox_to_anchor=(1, 0.5))
ax.set_title("Author regions (Allen divisions)" if os.environ.get("REGION_SOURCE") == "author" else f"Regions from neighbourhood cell composition (K = {K})", fontsize=7)
fig.savefig(OUT / "region_map.png", dpi=250, bbox_inches="tight"); fig.savefig(OUT / "region_map.pdf", dpi=300, bbox_inches="tight"); plt.close(fig)
# predictions / input of the run's cells
G = pd.read_csv(D / "genes.csv"); C = pd.read_csv(D / "cells.csv"); creg = SP.region.reindex(C.cell).to_numpy()
P = sum(np.load(f, mmap_mode="r").astype(np.float32) for f in sorted(glob.glob(str(D / "prediction_seed*.npy")))) / len(glob.glob(str(D / "prediction_seed*.npy")))
lin = np.maximum(np.exp2(P) - 1, 0); raw = np.load(D / "raw_counts.npy"); tot = raw.sum(0); Xn = (raw / np.where(tot > 0, tot, 1) * np.median(tot[tot > 0])).T
RS = list(TRUTH)
pred = pd.DataFrame({r: np.log2(lin[creg == r].mean(0) + 1) for r in RS}, index=G.transcript_id)
inp = pd.DataFrame({r: np.log2(Xn[creg == r].mean(0) + 1) for r in RS}, index=G.transcript_id)
# 9 Dec controls: input with other pseudo-counts (fraction of the median region-mean count; best one for the input reported), no-head model
_mm = {r: Xn[creg == r].mean(0) for r in RS}; _med = float(np.median(np.concatenate([v[v > 0] for v in _mm.values()])))
INP_PC = {f"RIBOmap input (pseudo-count {c} x median)": pd.DataFrame({r: np.log2(_mm[r] + c * _med) for r in RS}, index=G.transcript_id) for c in (0.01, 0.1, 1.0)}
_nh = np.maximum(np.exp2(np.load(D / "prediction_nohead.npy", mmap_mode="r").astype(np.float32)) - 1, 0)
nohead = pd.DataFrame({r: np.log2(_nh[creg == r].mean(0) + 1) for r in RS}, index=G.transcript_id)
# truth
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
ref = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); prot2tx = dict(zip(ref.protein_id_x.str.split(".").str[0], ref.transcript_id.str.split(".").str[0]))
up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot
sym2tx = {}
for s_, t_ in zip(bm[bm.tx.isin(set(G.transcript_id))].symbol, bm[bm.tx.isin(set(G.transcript_id))].tx): sym2tx.setdefault(s_, t_)
pg = pd.read_csv(TV / "sharma2015/singleshot/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+") & (pg.get("Only identified by site") != "+")]
def pg_tx(row):
    for a in str(row["Majority protein IDs"]).split(";"):
        p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return sym2tx.get(str(row["Gene names"]).split(";")[0])
pg["tx"] = pg.apply(pg_tx, axis=1); pg = pg.dropna(subset=["tx"])
T = pd.DataFrame(index=G.transcript_id)
for r, nm in TRUTH.items():
    cols = [c for c in pg.columns if c.startswith(f"LFQ intensity {nm} ") and c.rsplit(" ", 1)[-1].isdigit()]
    L = pg[cols].replace(0, np.nan); v = L.mean(1).where(L.notna().sum(1) >= 2)
    T[r] = np.log2(pd.Series(v.to_numpy(), index=pg.tx).groupby(level=0).max()).reindex(G.transcript_id)
rows = []
for gs in ("test", "all"):
    m = (G.split.eq("test") if gs == "test" else G.split.ne("__")).to_numpy() & T.notna().all(1).to_numpy(); n = int(m.sum())
    for r in RS:
        rows.append({"genes": gs, "metric": "within-region level r", "region": r, "n_genes": n, "n_cells_in_run": int((creg == r).sum()),
                     "RECIPE": pearsonr(pred[m][r], T[m][r])[0], "RIBOmap input": pearsonr(inp[m][r], T[m][r])[0],
                     "whole-brain label as predictor (ceiling)": pearsonr(G.label.to_numpy()[m], T[m][r])[0]})
    cen = lambda X: X.sub(X.mean(1), axis=0)  # noqa: E731
    Tc, Pc, Ic = cen(T[m]).values, cen(pred[m]).values, cen(inp[m]).values
    rng = np.random.default_rng(0); bs = []
    for _ in range(1000):
        b = rng.choice(n, n); bs.append(pearsonr(Pc[b].ravel(), Tc[b].ravel())[0] - pearsonr(Ic[b].ravel(), Tc[b].ravel())[0])
    rows.append({"genes": gs, "metric": "between-region differences (pooled r)", "region": "all", "n_genes": n,
                 "RECIPE": pearsonr(Pc.ravel(), Tc.ravel())[0], "RIBOmap input": pearsonr(Ic.ravel(), Tc.ravel())[0],
                 "diff_ci_low": np.percentile(bs, 2.5), "diff_ci_high": np.percentile(bs, 97.5)})
    extra = {"RECIPE no head": cen(nohead[m]).values, **{k: cen(v[m]).values for k, v in INP_PC.items()}}
    for k, Xc in extra.items():
        bs2 = []
        for _ in range(1000):
            b = rng.choice(n, n); bs2.append(pearsonr(Pc[b].ravel(), Tc[b].ravel())[0] - pearsonr(Xc[b].ravel(), Tc[b].ravel())[0])
        rows.append({"genes": gs, "metric": f"between-region pooled r: {k}", "region": "all", "n_genes": n, "RECIPE": pearsonr(Pc.ravel(), Tc.ravel())[0],
                     "RIBOmap input": pearsonr(Xc.ravel(), Tc.ravel())[0], "diff_ci_low": np.percentile(bs2, 2.5), "diff_ci_high": np.percentile(bs2, 97.5)})
    # ceiling: proteome replicate 1 vs mean of the other replicates, between-region differences
    R1, R2 = pd.DataFrame(index=G.transcript_id), pd.DataFrame(index=G.transcript_id)
    for r, nm in TRUTH.items():
        cols = [c for c in pg.columns if c.startswith(f"LFQ intensity {nm} ") and c.rsplit(" ", 1)[-1].isdigit()]
        L = np.log2(pg[cols].replace(0, np.nan)); L.index = pg.tx; L = L.groupby(level=0).max().reindex(G.transcript_id)
        R1[r] = L.iloc[:, 0]; R2[r] = L.iloc[:, 1:].mean(1)
    okc = m & R1.notna().all(1).to_numpy() & R2.notna().all(1).to_numpy()
    rows.append({"genes": gs, "metric": "between-region pooled r: proteome split-half (ceiling)", "region": "all", "n_genes": int(okc.sum()),
                 "RECIPE": pearsonr(cen(R1[okc]).values.ravel(), cen(R2[okc]).values.ravel())[0]})
    A = [c for c in pg.columns if c.startswith("LFQ intensity MotorCortex ")]
S = pd.DataFrame(rows); S.to_csv(OUT / "region_stats.csv", index=False); pd.set_option("display.width", 200); print(S.round(3).to_string(index=False))
