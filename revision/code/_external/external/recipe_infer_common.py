"""Shared pieces for the external human direct-inference sets (organoids, hESC differentiation, HCC tissue), B-4 pausefix setup:
STRING v2 PPI (human_string12_v2.npz), fig3_ppi_swap_pausefix/ppi9606v2 checkpoints, 5-seed ensemble; Ribo-seq from the user pipeline
without dedup (public/<ds>/processed_userpipe/<SRR>/nodedup), node mapping as in infer_tissue.py / infer_organoid.py.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy import sparse as sp
from scipy.stats import pearsonr, spearmanr
from torch_geometric.data import Data
from torch_geometric.utils import from_scipy_sparse_matrix
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_pausefix/common")
import recipe_bulk_core as core  # noqa: E402

ROOT = Path("/scratch/luyingsu/recipe")
PPI_NPZ = ROOT / "from_A_rebuttal_final/my_project/data/ppi_small_20261023/human_string12_v2.npz"
CKPT_FMT = str(ROOT / "revision/server_b/results/fig3_ppi_swap_pausefix/ppi9606v2/model_seed{s}.pth")
SEEDS = (0, 1, 8, 12, 48)
EXCLUDE = set(x for x in os.environ.get("RECIPE_EXCLUDE", "").split(",") if x)  # sample titles to skip (QC, rebuttal figures); default none
PAUSE_SCALE = float(os.environ.get("RECIPE_PAUSE_SCALE", "1"))  # sensitivity analysis only (tissue_more_20261103); default 1 = unchanged
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))


PAUSE_NORM = os.environ.get("RECIPE_PAUSE_NORM", "none")  # none | mean | quantile: map a sample's pause counts onto the training
# (HEK293T NC1/NC2, tau 3.3, the RECIPE_PAUSE=recomputed input of the checkpoints) distribution; sensitivity analysis, default none
_TRAIN_PAUSE = None


def norm_pause(pz):
    global _TRAIN_PAUSE
    if PAUSE_NORM == "none":
        return pz
    if _TRAIN_PAUSE is None:
        c = pd.read_csv(ROOT / "from_A_rebuttal_final/recipe_revision_data/pause_tau_sweep_20261021/human_pause_counts_by_tau.csv")
        _TRAIN_PAUSE = np.sort(c[["NC1_tau3.3", "NC2_tau3.3"]].mean(1).to_numpy())
    if PAUSE_NORM == "mean":
        return pz * _TRAIN_PAUSE.mean() / pz.mean()
    if PAUSE_NORM == "quantile":
        q = (pd.Series(pz).rank(method="average").to_numpy() - 0.5) / len(pz)
        return np.quantile(_TRAIN_PAUSE, q)
    raise ValueError(PAUSE_NORM)


def load_ref():
    """Node table with gene symbol (GENCODE v38 transcript -> gene_name) and ENSG (pctrangenetest annotation)."""
    ref = pd.read_csv(ROOT / "RECIPE/data/bulk/human_reference.csv")
    cds = pd.read_csv(ROOT / "public/reference/human_gencode38/gencode38_cds.csv", usecols=["transcript_id", "gene_name"])
    ann = pd.read_csv(ROOT / "external/annotation/pctrangenetest_all.tsv", sep="\t", usecols=["0", "1"])
    tid = ref.transcript_id.str.split(".").str[0]
    ref["symbol"] = tid.map(dict(zip(cds.transcript_id.str.split(".").str[0], cds.gene_name)))
    ref["ensg"] = tid.map(dict(zip(ann["0"].str.split(".").str[0], ann["1"].str.split(".").str[0])))
    return ref


def run_recipe(P, ref):
    """RECIPE ensemble prediction and log2-median Ribo-seq input for every run in P/meta/ena_runs.tsv; node-level dicts + QC table."""
    N = len(ref)
    seq = torch.tensor(np.load(ROOT / "RECIPE/data/bulk/human_sequence_unknown.npy"), dtype=torch.float32)
    adj = sp.load_npz(PPI_NPZ).tocoo(); assert adj.shape == (N, N)
    ei, _ = from_scipy_sparse_matrix(adj)
    models = []
    for s in SEEDS:
        m = core.NeuralGraph(); m.load_state_dict(torch.load(CKPT_FMT.format(s=s), map_location="cpu")); models.append(m.to(dev).eval())
    runs = pd.read_csv(P / "meta/ena_runs.tsv" if (P / "meta/ena_runs.tsv").exists() else P / "ena_runs.tsv", sep="\t")
    pred, ribo, qc = {}, {}, []
    for srr, title in zip(runs.run_accession, runs.sample_title):
        if title in EXCLUDE:
            print("EXCLUDED (RECIPE_EXCLUDE)", srr, title, flush=True); continue
        rd = P / f"processed_userpipe/{srr}/nodedup"
        if not ((rd / "fc_s1.txt").exists() and (rd / "pause_counts.csv").exists()):
            print("MISSING", srr, title, flush=True); continue
        fc = pd.read_csv(rd / "fc_s1.txt", sep="\t", comment="#"); fc["pid"] = fc.Geneid.str.split(".").str[0]
        x = ref.transcript_id.str.split(".").str[0].map(fc.groupby("pid")[fc.columns[6]].max()).fillna(0).to_numpy(dtype=float)
        pc = pd.read_csv(rd / "pause_counts.csv"); pc["pid"] = pc.protein_id.str.split(".").str[0]
        pz = ref.protein_x.str.split(".").str[0].map(pc.set_index("pid").High_Pause_Counts).fillna(0).to_numpy()
        pz = norm_pause(pz) * PAUSE_SCALE
        xl = core.log2_median(x.reshape(-1, 1)).ravel()
        g = Data(x=torch.tensor(xl, dtype=torch.float32).view(-1, 1), edge_index=ei); g.seq = seq; g.pause = torch.tensor(pz, dtype=torch.float32).view(-1, 1)
        pred[title] = np.mean([core.predict(m, g, dev) for m in models], 0); ribo[title] = xl
        q = dict(pd.read_csv(P / f"processed_userpipe/{srr}/qc.tsv", sep="\t", header=None).values)
        q.update({f"B_{k}": v for k, v in pd.read_csv(rd / "qc.tsv", sep="\t", header=None).values})
        rl = pd.read_csv(P / f"processed_userpipe/{srr}/read_length.tsv", sep="\t", header=None, names=["len", "n"])
        qc.append({"run": srr, "sample": title, **q, "mapped_26_34nt_frac": rl.n[rl.len.between(26, 34)].sum() / rl.n.sum(),
                   "mapped_gt40nt_frac": rl.n[rl.len > 40].sum() / rl.n.sum(), "node_cds_counts": int(x.sum()),
                   "nodes_with_counts": int((x > 0).sum()), "median_node_count": float(np.median(x)), "mean_pause": float(pz.mean())})
    return pred, ribo, pd.DataFrame(qc)


def run_methods(P, ref, predictors):
    """RECIPE + Ribo-seq input + reference-trained baselines (predictors: {name: f(node log2-median Ribo) -> prediction}).
    Returns {method: {sample: node vector}} and the QC table."""
    pred, ribo, qc = run_recipe(P, ref)
    out = {"RECIPE": pred, "RiboSeq": ribo}
    for name, f in predictors.items():
        out[name] = {s: f(x) for s, x in ribo.items()}
    return out, qc


def gene_level(node_dict, keys):
    """Mean over isoform nodes per gene key (symbol or ENSG); nodes without a key are dropped."""
    return pd.DataFrame(node_dict, index=keys).loc[lambda d: d.index.notna()].groupby(level=0).mean()


def corr(y, a, b):
    """Spearman / Pearson of y with RECIPE (a) and Ribo-seq (b) on the shared non-missing genes."""
    g = y.dropna().index.intersection(a.dropna().index).intersection(b.dropna().index)
    return {"n_genes": len(g), "RECIPE_rho": spearmanr(y[g], a[g])[0], "RiboSeq_rho": spearmanr(y[g], b[g])[0],
            "RECIPE_r": pearsonr(y[g], a[g])[0], "RiboSeq_r": pearsonr(y[g], b[g])[0]}


def diff_eval(lfc, rd, bd, name):
    """Between-condition change: protein log2FC vs predicted (RECIPE) and Ribo-seq differences, plus sign agreement."""
    d = pd.DataFrame({"p": lfc, "a": rd, "b": bd}).dropna()
    return {"comparison": name, **corr(d.p, d.a, d.b),
            "RECIPE_sign_agree": float((np.sign(d.a) == np.sign(d.p)).mean()), "RiboSeq_sign_agree": float((np.sign(d.b) == np.sign(d.p)).mean())}
