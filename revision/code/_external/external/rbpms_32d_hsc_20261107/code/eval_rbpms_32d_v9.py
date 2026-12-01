# T18 copy (30 Nov, letter v9): output results_oldppi_<ORIG_MODE>, seed_hook off; run through run_with_orig_hook.py (original network + original-network
# checkpoints). Otherwise identical to eval_rbpms_32d.py.
"""32D cells, Rbpms study (Chang et al., Cell Stem Cell 2026): Ribo-seq (CRA023290, wt / sh2 techRep1-2; sense R1, read-2 adapter trimmed)
and 80S monosome-seq (CRA042160, WT / KD rep1-2; antisense R1, reverse-complemented) vs the same study's whole-cell Input proteome
(OMIX020991-10.xlsx = the authors' Proteome Discoverer (Sequest HT) protein table, label-free Abundance F1-F12; F5-F8 = the four Input
samples: most proteins quantified and housekeeping proteins 20-50x above IgG / IP). Proteome target = mean of the log2 Abundance of F5-F8
(gene symbol from GN=, High-confidence master proteins, >= 2 of 4 detected); the vector / shRbpms assignment of F5-F8 is not deposited, so
only across-protein agreement is evaluated (no KD - control contrast).
RECIPE = mouse C18-4 B-4 pausefix checkpoints, 5-seed mean (as the R5C1 overview); with R5C1_SEED=4 the seed-4 model (seed_hook).
Per run: Pearson / Spearman across proteins for RECIPE, Ribo-seq and the 5 baselines; paired protein-level bootstrap of the Pearson r
difference RECIPE - Ribo-seq (B = 2,000). Outputs: results[_seed<S>]/{long.csv, boot.npz, sample_qc.csv}
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy import sparse as sp
from scipy.stats import pearsonr, spearmanr
from torch_geometric.data import Data
from torch_geometric.utils import from_scipy_sparse_matrix

ROOT = Path("/scratch/luyingsu/recipe"); E = ROOT / "external/rbpms_32d_hsc_20261107"
SEED = None; OUT = E / ("results_oldppi_" + os.environ["ORIG_MODE"]); OUT.mkdir(exist_ok=False)  # T18 v9: new folder; run via run_with_orig_hook.py
sys.path.insert(0, str(ROOT / "revision/server_b/code/v2_pausefix/common")); sys.path.insert(0, str(ROOT / "external/benchmark_baselines"))
if SEED:
    sys.path.insert(0, str(ROOT / "revision/server_b/code/rebuttal/r5c1_overview")); import seed_hook  # noqa: E402,F401
import recipe_bulk_core as core  # noqa: E402
from baselines import SEEDS, load_predictors  # noqa: E402

CKPT = str(ROOT / "revision/server_b/results/ppi_small_pausefix/c18_unknown/mouse_ppi10090v2/model_seed{s}.pth")
NPZ = ROOT / "from_A_rebuttal_final/my_project/data/ppi_small_20261023/mouse_string12_v2.npz"
dev = torch.device("cpu"); torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))

# ---------------- proteome (authors' PD table) ----------------
x = pd.read_excel(E / "proteomics/OMIX020991/OMIX020991-10.xlsx")
p = x[(x.Master == "Master Protein") & (x["Protein FDR Confidence: Combined"] == "High")].copy()
cols = [f"Abundance: F{i}: Sample" for i in (5, 6, 7, 8)]
v = np.log2(p[cols].apply(pd.to_numeric, errors="coerce").where(lambda d: d > 0))
v.index = p.Description.astype(str).str.extract(r"GN=(\S+)")[0].values
v = v[v.index.notna()].groupby(level=0).max()
PROT = v.mean(1).where(v.notna().sum(1) >= 2).dropna()
print("Input proteome genes:", len(PROT), flush=True)

# ---------------- models ----------------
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

rows, boots, qc = [], {}, []
for ds, lib in (("rb_32d_ribo", "Ribo-seq"), ("rb_32d_mono", "80S monosome-seq")):
    P = ROOT / "public" / ds; runs = pd.read_csv(P / "meta/ena_runs.tsv", sep="\t")
    for srr, title in zip(runs.run_accession, runs.sample_title):
        rd = P / f"processed_userpipe/{srr}/nodedup"
        fc = pd.read_csv(rd / "fc_s1.txt", sep="\t", comment="#"); fc["tx"] = fc.Geneid.str.split(".").str[0]
        xx = ref.tx.map(fc.groupby("tx")[fc.columns[6]].max()).fillna(0).to_numpy(dtype=float)
        pc = pd.read_csv(rd / "pause_counts.csv"); pc["pid"] = pc.protein_id.str.split(".").str[0]
        pz = ref.pid.map(pc.groupby("pid").High_Pause_Counts.max()).fillna(0).to_numpy(dtype=float)
        if np.median(xx) == 0:
            print("SKIP median node count 0", srr, title, flush=True); continue
        xl = core.log2_median(xx.reshape(-1, 1)).ravel()
        g = Data(x=torch.tensor(xl, dtype=torch.float32).view(-1, 1), edge_index=ei); g.seq = seq; g.pause = torch.tensor(pz, dtype=torch.float32).view(-1, 1)
        nodes = {"RECIPE": np.mean([core.predict(m, g, dev) for m in models], 0), "RiboSeq": xl, **{k: f(xl) for k, f in BL.items()}}
        G = {k: pd.Series(v_, index=ref.symbol.values).loc[lambda s: s.index.notna()].groupby(level=0).mean() for k, v_ in nodes.items()}
        gs = PROT.index.intersection(G["RECIPE"].index); y = PROT[gs].to_numpy(float)
        for k, s_ in G.items():
            rows.append({"library": lib, "unit": title, "run": srr, "method": k, "n_genes": len(gs), "pearson": pearsonr(y, s_[gs])[0],
                         "spearman": spearmanr(y, s_[gs])[0]})
        a, b = G["RECIPE"][gs].to_numpy(float), G["RiboSeq"][gs].to_numpy(float); rg = np.random.default_rng(0); d = np.empty(2000)
        for t in range(2000):
            j = rg.integers(0, len(gs), len(gs)); d[t] = np.corrcoef(a[j], y[j])[0, 1] - np.corrcoef(b[j], y[j])[0, 1]
        boots[f"{lib}|{title}"] = d
        qc.append({"library": lib, "run": srr, "sample": title, "node_cds_counts": int(xx.sum()), "nodes_with_counts": int((xx > 0).sum()),
                   "median_node_count": float(np.median(xx)), "mean_pause": float(pz.mean())})
        print("done", lib, title, flush=True)
long = pd.DataFrame(rows); long.to_csv(OUT / "long.csv", index=False); np.savez(OUT / "boot.npz", **boots); pd.DataFrame(qc).to_csv(OUT / "sample_qc.csv", index=False)
pd.set_option("display.width", 200)
print(long.pivot_table(index=["library", "unit"], columns="method", values="pearson").round(3).to_string())
