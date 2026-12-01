# T18 copy (30 Nov, letter v9): output results_oldppi_<ORIG_MODE>, seed_hook off; run through run_with_orig_hook.py (original network + original-network
# checkpoints). Otherwise identical to eval_neocortex.py.
"""Developing mouse neocortex: Ribo-seq (Harnett et al., NSMB 2022; GSE169457, E12.5 / E14 / E15.5 / E17 / P0 x 2) vs the same lab's
total-lysate proteome (Kraushar et al., Mol Cell 2021; PXD014841 MaxQuant, *_input_rep1-3 at E13 / E14.5 / E16 / E17.5 / P0; different
animals). Stages matched in order (E12.5-E13, E14-E14.5, E15.5-E16, E17-E17.5, P0-P0), as in Harnett et al.
RECIPE = mouse C18-4 B-4 pausefix checkpoints, 5-seed mean; with R5C1_SEED=4 the single seed-4 Figure 3 model (seed_hook), as in the
R5C1 figures. Baselines = benchmark_baselines/baselines.py (C18-4). Gene level = GENCODE M28 symbol, mean over isoform nodes.
Proteome: gene symbol (first of 'Gene names', max over groups, reverse / contaminant / site-only removed); stage value = mean of the
log2 values of the 3 replicates where detected, required in >= 2 of 3.  iBAQ for abundance, LFQ (median-centred) for changes.
Analyses (Pearson r; Spearman also stored):
  across_protein        each Ribo-seq run vs the iBAQ of its stage
  contrast_vs_E12.5     stage s - E12.5 (4), Ribo-seq / predictions as the mean of the 2 runs per stage
  contrast_adjacent     consecutive stages (4)
  within_protein_time   per protein, Pearson over the 5 stage means (proteins detected at all 5 stages); median reported
Per unit: paired protein-level bootstrap of the Pearson r difference RECIPE - Ribo-seq (B = 2,000; boot arrays saved).
Outputs: results[_seed<S>]/{long.csv, boot.npz, within_protein_per_gene.csv, sample_qc.csv}
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy import sparse as sp
from scipy.stats import pearsonr, spearmanr
from torch_geometric.data import Data
from torch_geometric.utils import from_scipy_sparse_matrix

ROOT = Path("/scratch/luyingsu/recipe"); E = ROOT / "external/neocortex_harnett_20261107"; P = ROOT / "public/mtis_neocortex"
SEED = None; OUT = E / ("results_oldppi_" + os.environ["ORIG_MODE"]); OUT.mkdir(exist_ok=False)  # T18 v9: new folder; run via run_with_orig_hook.py
sys.path.insert(0, str(ROOT / "revision/server_b/code/v2_pausefix/common")); sys.path.insert(0, str(ROOT / "external/benchmark_baselines"))
if SEED:
    sys.path.insert(0, str(ROOT / "revision/server_b/code/rebuttal/r5c1_overview")); import seed_hook  # noqa: E402,F401
import recipe_bulk_core as core  # noqa: E402
from baselines import SEEDS, load_predictors  # noqa: E402

CKPT = str(ROOT / "revision/server_b/results/ppi_small_pausefix/c18_unknown/mouse_ppi10090v2/model_seed{s}.pth")
NPZ = ROOT / "from_A_rebuttal_final/my_project/data/ppi_small_20261023/mouse_string12_v2.npz"
dev = torch.device("cpu"); torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
STAGES = [("E12.5", "E13"), ("E14", "E14p5"), ("E15.5", "E16"), ("E17", "E17p5"), ("P0", "P0")]

# ---------------- proteome ----------------
pg = pd.read_csv(E / "proteomics/PXD014841/txt/proteinGroups.txt", sep="\t", low_memory=False)
for c in ("Reverse", "Potential contaminant", "Only identified by site"):
    pg = pg[pg[c] != "+"]
sym = pg["Gene names"].fillna("").str.split(";").str[0]
pg = pg[sym != ""]; sym = sym[sym != ""]


def stage_table(prefix):
    out = {}
    for rs, ms in STAGES:
        cols = [f"{prefix} {ms}_input_rep{i}" for i in (1, 2, 3)]
        v = np.log2(pg[cols].where(pg[cols] > 0)); v.index = sym.values; v = v.groupby(level=0).max()
        out[rs] = v.mean(1).where(v.notna().sum(1) >= 2)
    return pd.DataFrame(out)


IBAQ = stage_table("iBAQ"); LFQ = stage_table("LFQ intensity"); LFQ = LFQ - LFQ.median()
print("proteins with iBAQ per stage:", IBAQ.notna().sum().to_dict(), flush=True)

# ---------------- RECIPE / Ribo-seq / baselines per run ----------------
ref = pd.read_csv(ROOT / "RECIPE/data/bulk/mouse_reference.csv"); N = len(ref)
ref["tx"] = ref.transcript_id.str.split(".").str[0]; ref["pid"] = ref.protein_id_x.astype(str).str.split(".").str[0]
cds = pd.read_csv(ROOT / "public/reference/mouse_gencodeM28/gencodeM28_cds.csv", usecols=["transcript_id", "gene_name"])
ref["symbol"] = ref.tx.map(dict(zip(cds.transcript_id.str.split(".").str[0], cds.gene_name)))
seq = torch.tensor(np.load(ROOT / "RECIPE/data/bulk/mouse_sequence_unknown.npy"), dtype=torch.float32)
adj = sp.load_npz(NPZ).tocoo(); assert adj.shape == (N, N); ei, _ = from_scipy_sparse_matrix(adj)
models = []
for s in SEEDS:
    m = core.NeuralGraph(); m.load_state_dict(torch.load(CKPT.format(s=s), map_location="cpu")); models.append(m.eval())
BL = load_predictors("mouse")
runs = pd.read_csv(P / "meta/ena_runs.tsv", sep="\t"); nodes, qc = {}, []
for srr, title in zip(runs.run_accession, runs.sample_title):
    rd = P / f"processed_userpipe/{srr}/nodedup"
    fc = pd.read_csv(rd / "fc_s1.txt", sep="\t", comment="#"); fc["tx"] = fc.Geneid.str.split(".").str[0]
    x = ref.tx.map(fc.groupby("tx")[fc.columns[6]].max()).fillna(0).to_numpy(dtype=float)
    pc = pd.read_csv(rd / "pause_counts.csv"); pc["pid"] = pc.protein_id.str.split(".").str[0]
    pz = ref.pid.map(pc.groupby("pid").High_Pause_Counts.max()).fillna(0).to_numpy(dtype=float)
    xl = core.log2_median(x.reshape(-1, 1)).ravel()
    g = Data(x=torch.tensor(xl, dtype=torch.float32).view(-1, 1), edge_index=ei); g.seq = seq; g.pause = torch.tensor(pz, dtype=torch.float32).view(-1, 1)
    name = title.replace("Riboseq_", "")
    nodes[name] = {"RECIPE": np.mean([core.predict(m, g, dev) for m in models], 0), "RiboSeq": xl, **{k: f(xl) for k, f in BL.items()}}
    qc.append({"run": srr, "sample": name, "node_cds_counts": int(x.sum()), "nodes_with_counts": int((x > 0).sum()),
               "median_node_count": float(np.median(x)), "mean_pause": float(pz.mean())})
    print("done", name, flush=True)
pd.DataFrame(qc).to_csv(OUT / "sample_qc.csv", index=False)
meth = list(next(iter(nodes.values())))
G = {k: pd.DataFrame({s: v[k] for s, v in nodes.items()}, index=ref.symbol.values).loc[lambda d: d.index.notna()].groupby(level=0).mean() for k in meth}
S = {k: pd.DataFrame({rs: v[[c for c in v.columns if c.rsplit("_", 1)[0] == rs]].mean(1) for rs, _ in STAGES}) for k, v in G.items()}
pd.concat(G, axis=1).to_csv(OUT / "gene_predictions_symbol.csv.gz")

rows, boots = [], {}


def ev(y, preds, key, **tag):
    g = y.dropna().index
    for p in preds.values():
        g = g.intersection(p.dropna().index)
    yy = y[g].to_numpy(float)
    for k, p in preds.items():
        rows.append({**tag, "method": k, "n_genes": len(g), "pearson": pearsonr(yy, p[g])[0], "spearman": spearmanr(yy, p[g])[0]})
    a, b = preds["RECIPE"][g].to_numpy(float), preds["RiboSeq"][g].to_numpy(float); rg = np.random.default_rng(0); d = np.empty(2000)
    for t in range(2000):
        j = rg.integers(0, len(g), len(g)); d[t] = np.corrcoef(a[j], yy[j])[0, 1] - np.corrcoef(b[j], yy[j])[0, 1]
    boots[key] = d


for s in G["RECIPE"].columns:
    st = s.rsplit("_", 1)[0]
    ev(IBAQ[st], {k: v[s] for k, v in G.items()}, f"across|{s}", analysis="across_protein", unit=s, stage=st)
stg = [rs for rs, _ in STAGES]
for s in stg[1:]:
    ev(LFQ[s] - LFQ[stg[0]], {k: v[s] - v[stg[0]] for k, v in S.items()}, f"vsE12|{s}", analysis="contrast_vs_E12.5", unit=f"{s}-E12.5")
for a_, b_ in zip(stg[:-1], stg[1:]):
    ev(LFQ[b_] - LFQ[a_], {k: v[b_] - v[a_] for k, v in S.items()}, f"adj|{b_}", analysis="contrast_adjacent", unit=f"{b_}-{a_}")
full = LFQ.dropna().index.intersection(S["RECIPE"].index)
wp = []
for gname in full:
    y = LFQ.loc[gname]
    if y.std() == 0:
        continue
    r = {"gene": gname, "protein_sd": y.std()}
    for k, v in S.items():
        x = v.loc[gname]; r[k] = pearsonr(y, x)[0] if x.std() > 0 else np.nan
    wp.append(r)
wp = pd.DataFrame(wp); wp.to_csv(OUT / "within_protein_per_gene.csv", index=False)
for name, sub in (("all", wp), ("protein_sd>=0.5", wp[wp.protein_sd >= 0.5])):
    for k in S:
        v = sub[k].dropna(); rows.append({"analysis": "within_protein_time", "unit": name, "method": k, "n_genes": len(v), "pearson": v.median(),
                                          "spearman": np.nan, "frac_positive": float((v > 0).mean())})
long = pd.DataFrame(rows); long.to_csv(OUT / "long.csv", index=False); np.savez(OUT / "boot.npz", **boots)
pd.set_option("display.width", 220)
print(long[long.method.isin(["RECIPE", "RiboSeq", "VanillaNN"])].pivot_table(index=["analysis", "unit"], columns="method", values="pearson").round(3).to_string())
