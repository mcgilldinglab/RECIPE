"""Mouse tissues without a same-study proteome: GSE94982 Ribo-seq (Wang 2021 NAR; brain, heart, kidney, liver, lung, retina at E15.5
and P42, 2 replicates; Nibi tissue pipeline, no dedup, external/tissue_GSE94982/processed/<SRR>/nodedup) vs the MEAN PROTEOME OF
SEVERAL UNPAIRED MICE from other studies:
  PXD047296  10-organ ageing atlas (DIA-NN pg_matrix, C57BL/6, PBS-perfused): heart, kidney, lung, brain, liver; 40 mice per organ =
             4 ages x 10. No sample key is deposited; samples are numbered per organ and the authors' age markers (Ighm, C4b, Hpx,
             Jchain, Igkc, C3) rise block by block (1-10 < 11-20 < 21-30 < 31-40 in all 5 organs), so the first 10 of each organ = 4 months.
             Main target = the 10 four-month mice; all 40 mice as a check.
  PXD046983  retina (DIA-NN pg_matrix, C57BL/6J males, ~P35): the 11 control eyes ("_CTL_" in the raw file name; the other eye of each
             mouse wore a myopia lens), technical injections T1/T2 averaged per eye. (The sdrf data-file column is misaligned, so labels
             come from the file names.)
Brain and liver are also in PXD047296: they calibrate unpaired-mouse averages against the same-study PXD025201 results.

Proteome per tissue: per mouse log2 intensity of the gene symbol (first symbol, max over groups); mean over mice of the detected values,
requiring detection in >= half of the mice.  RECIPE = mouse C18-4 B-4 pausefix checkpoints (STRING v2, seeds 0 1 8 12 48, mean);
baselines = benchmark_baselines/baselines.py (C18-4 trained). Gene level = GENCODE M28 symbol, mean over isoform nodes.
Pause input: as published ("raw") and quantile-mapped onto the C18-4 training distribution (NC1/NC2, tau 3.3; "qnorm"; decision pending).
Analyses (per pause variant):
  across_protein          each Ribo run vs its own tissue (P42 = age-matched; E15.5 = stage-mismatched, reported separately)
  across_protein_allmice  same with the mean of all 40 PXD047296 mice
  specificity             each P42 run vs every tissue's proteome (matched tissue should score highest)
  contrast                P42 tissue A - B (PXD047296 tissues only, one lab / platform): mean of the 2 replicates per tissue vs
                          median-centred protein log2 difference; all genes and |lfc| >= 2
  proteome_ceiling        across: leave-one-mouse-out (one mouse vs mean of the rest); contrast: split-half of the mice (20 splits)
Outputs: results/{long,summary,sample_qc}.csv, results/gene_predictions_symbol_{raw,qnorm}.csv.gz
"""
import os, sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy import sparse as sp
from scipy.stats import pearsonr, spearmanr
from torch_geometric.data import Data
from torch_geometric.utils import from_scipy_sparse_matrix

ROOT = Path("/scratch/luyingsu/recipe"); E = ROOT / "external/mouse_tissue_unpaired_20261105"; PX = E / "proteomics"
OUT = E / "results"; OUT.mkdir(exist_ok=True); G9 = ROOT / "external/tissue_GSE94982"
sys.path.insert(0, str(ROOT / "revision/server_b/code/v2_pausefix/common")); sys.path.insert(0, str(ROOT / "external/benchmark_baselines"))
import recipe_bulk_core as core  # noqa: E402
from baselines import SEEDS, load_predictors  # noqa: E402

CKPT = str(ROOT / "revision/server_b/results/ppi_small_pausefix/c18_unknown/mouse_ppi10090v2/model_seed{s}.pth")
NPZ = ROOT / "from_A_rebuttal_final/my_project/data/ppi_small_20261023/mouse_string12_v2.npz"
dev = torch.device("cpu"); torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
TISSUES = ["Brain", "Heart", "Kidney", "Liver", "Lung", "Retina"]


# ---------------- proteomes ----------------
def diann(path, cols):
    d = pd.read_csv(path, sep="\t")
    v = np.log2(d[cols].where(d[cols] > 0)); v.index = d.Genes.fillna("").str.split(";").str[0].values
    return v[v.index != ""].groupby(level=0).max()


def gmean(df):
    return df.mean(1).where(df.notna().sum(1) >= df.shape[1] / 2)


ATLAS = {"Heart": "HeartStep3report", "Kidney": "kidney_report", "Lung": "AgingLung_report", "Brain": "BrainAging_report",
         "Liver": "AgingLiverDIANN_report"}
mice = {}       # tissue -> genes x mice (4-month for the atlas, control eyes for retina)
allmice = {}
for t, f in ATLAS.items():
    p = PX / f"PXD047296/{f}.pg_matrix.tsv"; cols = [c for c in pd.read_csv(p, sep="\t", nrows=0).columns if c.endswith(".mzML")]
    num = sorted(cols, key=lambda c: int(c.split("\\")[-1].replace(".mzML", "")))
    assert len(num) == 40, (t, len(num))
    v = diann(p, num); v.columns = [c.split("\\")[-1].replace(".mzML", "") for c in num]
    mice[t], allmice[t] = v.iloc[:, :10], v
p = PX / "PXD046983/report.pg_matrix.tsv"; cols = [c for c in pd.read_csv(p, sep="\t", nrows=0).columns if "_CTL_" in c]
v = diann(p, cols); eye = [c.split("\\")[-1].split("_")[1] for c in cols]
mice["Retina"] = v.T.groupby(eye).mean().T  # mean of T1/T2 per control eye -> 11 mice
prot = {t: gmean(m) for t, m in mice.items()}
prot_all = {t: gmean(m) for t, m in allmice.items()}
for t in TISSUES:
    print(f"proteome {t}: mice {mice[t].shape[1]}, genes {int(prot[t].notna().sum())}", flush=True)

# ---------------- RECIPE + baselines per Ribo run ----------------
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
tp = pd.read_csv(ROOT / "from_A_rebuttal_final/recipe_revision_data/pause_tau_sweep_20261021/mouse_pause_counts_by_tau.csv")
TRAIN_PAUSE = np.sort(tp[["NC1_tau3.3", "NC2_tau3.3"]].mean(1).to_numpy())


def qnorm(pz):
    q = (pd.Series(pz).rank(method="average").to_numpy() - 0.5) / len(pz)
    return np.quantile(TRAIN_PAUSE, q)


meta = pd.read_csv(G9 / "meta/ena_SRP100063_runs.tsv", sep="\t")
meta = meta[meta.sample_title.str.contains("_Ribo_")].sort_values("sample_title")
nodes = {"raw": {}, "qnorm": {}}; qc = []
for srr, title in zip(meta.run_accession, meta.sample_title):
    rd = G9 / f"processed/{srr}/nodedup"
    fc = pd.read_csv(rd / "fc_s1.txt", sep="\t", comment="#"); fc["tx"] = fc.Geneid.str.split(".").str[0]
    x = ref.tx.map(fc.groupby("tx")[fc.columns[6]].max()).fillna(0).to_numpy(dtype=float)
    pc = pd.read_csv(rd / "pause_counts.csv"); pc["pid"] = pc.protein_id.str.split(".").str[0]
    pz = ref.pid.map(pc.groupby("pid").High_Pause_Counts.max()).fillna(0).to_numpy(dtype=float)
    if np.median(x) == 0:
        print("SKIP median node count 0", srr, title, flush=True); continue
    xl = core.log2_median(x.reshape(-1, 1)).ravel(); name = title.replace("_Ribo", "")
    if name in set(os.environ.get("RECIPE_EXCLUDE", "").split(",")):
        print("EXCLUDED (RECIPE_EXCLUDE)", name, flush=True); continue
    for var, pzv in (("raw", pz), ("qnorm", qnorm(pz))):
        g = Data(x=torch.tensor(xl, dtype=torch.float32).view(-1, 1), edge_index=ei); g.seq = seq
        g.pause = torch.tensor(pzv, dtype=torch.float32).view(-1, 1)
        nodes[var][name] = {"RECIPE": np.mean([core.predict(m, g, dev) for m in models], 0), "RiboSeq": xl}
        if var == "raw":
            nodes[var][name].update({k: f(xl) for k, f in BL.items()})
    qc.append({"run": srr, "sample": name, "node_cds_counts": int(x.sum()), "nodes_with_counts": int((x > 0).sum()),
               "median_node_count": float(np.median(x)), "mean_pause": float(pz.mean())})
    print("done", name, flush=True)
qc = pd.DataFrame(qc); qc.to_csv(OUT / "sample_qc.csv", index=False)


def gene_tab(d):
    meth = next(iter(d.values())).keys()
    return {k: pd.DataFrame({s: v[k] for s, v in d.items()}, index=ref.symbol.values).loc[lambda f: f.index.notna()].groupby(level=0).mean()
            for k in meth}


G = {var: gene_tab(d) for var, d in nodes.items()}
G["qnorm"] = {"RECIPE_qnorm": G["qnorm"]["RECIPE"]}   # Ribo-seq / baselines do not use pause
M = {**G["raw"], **G["qnorm"]}
pd.concat(M, axis=1).to_csv(OUT / "gene_predictions_symbol.csv.gz")


def metrics(y, preds, **tag):
    g = y.dropna().index
    for p in preds.values():
        g = g.intersection(p.dropna().index)
    return [{**tag, "method": k, "n_genes": len(g), "spearman": spearmanr(y[g], p[g])[0], "pearson": pearsonr(y[g], p[g])[0]}
            for k, p in preds.items()]


rows = []
samples = list(M["RECIPE"].columns)
for s in samples:
    stage, tissue, rep = s.split("_")
    tag = dict(unit=s, tissue=tissue, stage=stage)
    rows += metrics(prot[tissue], {k: v[s] for k, v in M.items()}, analysis=f"across_protein_{stage}", **tag)
    if tissue in prot_all:
        rows += metrics(prot_all[tissue], {k: v[s] for k, v in M.items()}, analysis=f"across_protein_allmice_{stage}", **tag)
    if stage == "P42":
        for t in TISSUES:
            rows += metrics(prot[t], {k: v[s] for k, v in M.items()}, analysis="specificity", proteome=t, matched=t == tissue, **tag)
# between-tissue contrasts, P42, PXD047296 tissues (same lab and platform)
cm = {k: pd.DataFrame({t: v[[s for s in samples if s.startswith(f"P42_{t}_")]].mean(1) for t in TISSUES}) for k, v in M.items()}
rng = np.random.default_rng(0)
for a, b in combinations([t for t in TISSUES if t in ATLAS], 2):
    k = prot[a].dropna().index.intersection(prot[b].dropna().index)
    lfc = (prot[a][k] - prot[a][k].median()) - (prot[b][k] - prot[b][k].median())
    pr = {m: v[a] - v[b] for m, v in cm.items()}
    rows += metrics(lfc, pr, analysis="contrast_P42", unit=f"{a}_minus_{b}")
    rows += metrics(lfc[lfc.abs() >= 2], pr, analysis="contrast_P42_|lfc|>=2", unit=f"{a}_minus_{b}")
    rho, r = [], []
    for _ in range(20):  # split-half ceiling: lfc from 5 mice vs the other 5
        ia, ib = rng.permutation(10), rng.permutation(10)
        h = [(gmean(mice[a].iloc[:, ia[i]]) - gmean(mice[b].iloc[:, ib[i]])) for i in (slice(0, 5), slice(5, 10))]
        kk = h[0].dropna().index.intersection(h[1].dropna().index); rho.append(spearmanr(h[0][kk], h[1][kk])[0]); r.append(pearsonr(h[0][kk], h[1][kk])[0])
    rows.append({"analysis": "contrast_P42", "unit": f"{a}_minus_{b}", "method": "proteome_ceiling", "n_genes": len(k),
                 "spearman": np.mean(rho), "pearson": np.mean(r)})
for t in TISSUES:  # leave-one-mouse-out ceiling
    rho, r, n = [], [], []
    for c in mice[t].columns:
        y, m = mice[t][c], gmean(mice[t].drop(columns=c)); k = y.notna() & m.notna()
        rho.append(spearmanr(y[k], m[k])[0]); r.append(pearsonr(y[k], m[k])[0]); n.append(int(k.sum()))
    for st in ("P42", "E15.5"):
        rows.append({"analysis": f"across_protein_{st}", "unit": f"{t}_ceiling", "tissue": t, "stage": st, "method": "proteome_ceiling",
                     "n_genes": int(np.median(n)), "spearman": np.mean(rho), "pearson": np.mean(r)})

long = pd.DataFrame(rows); long.to_csv(OUT / "long.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
mm = ["RiboSeq", "RECIPE", "RECIPE_qnorm", "VanillaNN", "KRR-new", "XGBoost", "RF", "SVM", "proteome_ceiling"]
for an in ("across_protein_P42", "across_protein_E15.5", "across_protein_allmice_P42"):
    t = long[long.analysis == an].pivot_table(index="tissue", columns="method", values="spearman")
    t.loc["MEAN"] = t.mean(); print(f"\n## {an} (Spearman, mean of 2 runs; ceiling = leave-one-mouse-out)"); print(t[[c for c in mm if c in t]].round(3).to_string())
sp_ = long[long.analysis == "specificity"]
for meth in ("RiboSeq", "RECIPE", "RECIPE_qnorm"):
    t = sp_[sp_.method == meth].pivot_table(index="tissue", columns="proteome", values="spearman")
    print(f"\n## specificity {meth}: P42 runs (rows) vs each tissue proteome (cols)"); print(t.round(3).to_string())
c = long[long.analysis.str.startswith("contrast")].pivot_table(index=["analysis", "unit"], columns="method", values="spearman")
print("\n## P42 between-tissue contrasts"); print(c[[x for x in mm if x in c]].round(3).to_string())
summ = long.groupby(["analysis", "method"]).agg(n_units=("unit", "nunique"), spearman=("spearman", "mean"), pearson=("pearson", "mean")).reset_index()
summ.to_csv(OUT / "summary.csv", index=False)
print(qc.to_string(index=False))
