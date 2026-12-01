"""Mouse cell-line / primary-cell panel: direct (zero-shot) RECIPE inference, B-4 pausefix mouse checkpoints
(ppi_small_pausefix/c18_unknown/mouse_ppi10090v2, STRING v2 mouse_string12_v2.npz, 5-seed ensemble), vs the Ribo-seq input and the
C18-4-trained baselines (benchmark_baselines/baselines.py: VanillaNN, KRR-new, XGBoost, RF, SVM; 5-seed mean).
Ribo-seq: control / untreated runs of each study, user pipeline without dedup (public/mcl_<line>, public/nih3t3), node level
log2(x/median+1) per run (mapping as bench_inhouse.py labwt); line level = mean over runs of the gene-level (mean over isoform nodes,
GENCODE M28 gene symbol) values.
Proteomes (gene symbol, log2 of the mean over the listed replicate columns, protein groups with >= half of them > 0; highest group per
symbol); same study as the Ribo-seq only for Ba/F3:
  MEF, Neuro2a, Hepa1-6   PXD000666 (MaxQuant iBAQ, <line>_1..3)             MEF also PXD070900 (Spectronaut DIA, control sgRNA chr1_3)
  RAW264.7, BMDM          PXD051067 (DIA gg_matrix, RAW_R1-4 / WT_BMDM_R1-4)
  Ba/F3                   PXD051831 (iBAQ WT_rep1-5, same study)
  B16F10, 4T1             PXD011885 (iBAQ, cultured cells "35_*", soluble fraction; tumour samples "19_*" not used)
  32D                     PXD026317 (TMT S/N "Abundance", mean of all 16 channels: WT / d715 32D, day 0-6, G-CSF time course)
  naive CD4 T             PXD058819 (TMT reporter intensity corrected 0-2 = Control 1-3)
  cortical neurons        PXD001250 (Sharma 2015, iBAQ cortical neurons div05 / div10 / div15, 9 samples)
  3T3-L1 adipocytes       PXD019716 (SILAC; adipocyte channel = H in experiments 1-3, L in 4-6, from Fabp4 / Adipoq / Plin1 ratios)
  NIH3T3                  Schwanhausser 2011 copies per cell (public/nih3t3/proteome/NIH3T3_copies_by_ENSMUSP.csv)
Analysis: across proteins within each line (Spearman / Pearson vs log2 protein). Proteomes come from different labs and methods, so
no across-line analysis is done.
Usage: python infer_mouse_panel.py      Outputs: external/mouse_celllines_ribo_20261102/results/ and
       benchmark_baselines/results/mouse_panel_{long,summary,sample_qc}.csv
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy import sparse as sp
from scipy.stats import pearsonr, spearmanr
from torch_geometric.data import Data
from torch_geometric.utils import from_scipy_sparse_matrix

ROOT = Path("/scratch/luyingsu/recipe"); E = ROOT / "external/mouse_celllines_ribo_20261102"; PX = E / "proteomics"
BB = ROOT / "external/benchmark_baselines"; OUT = E / "results"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "revision/server_b/code/v2_pausefix/common")); sys.path.insert(0, str(BB))
import recipe_bulk_core as core  # noqa: E402
from baselines import SEEDS, load_predictors  # noqa: E402

CKPT = str(ROOT / "revision/server_b/results/ppi_small_pausefix/c18_unknown/mouse_ppi10090v2/model_seed{s}.pth")
NPZ = ROOT / "from_A_rebuttal_final/my_project/data/ppi_small_20261023/mouse_string12_v2.npz"
dev = torch.device("cpu"); torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))


# ---------- proteomes: gene symbol -> log2 abundance ----------
def collapse(gene, vals):
    n = vals.shape[1]; v = vals.where(vals > 0)
    m = v.mean(1).where(v.notna().sum(1) >= (n + 1) // 2)
    d = pd.DataFrame({"g": gene, "m": m}).dropna()
    return np.log2(d.groupby("g").m.max())


def maxquant(path, cols, gene=None):
    d = pd.read_csv(path, sep="\t", low_memory=False)
    for c in ("Reverse", "Potential contaminant", "Contaminant", "Only identified by site"):
        if c in d.columns:
            d = d[d[c] != "+"]
    g = gene(d) if gene else d["Gene names"].astype(str).str.split(";").str[0].where(d["Gene names"].notna())
    return collapse(g, d[cols].apply(pd.to_numeric, errors="coerce"))


def pxd000666(name):
    return maxquant(PX / "PXD000666/ex/proteinGroups.txt", [f"iBAQ {name}_{i}" for i in (1, 2, 3)])


def pxd051067(prefix):
    d = pd.read_csv(PX / "PXD051067/Cell_line_DIA.gg_matrix.tsv", sep="\t")
    cols = [c for c in d.columns if c.endswith(tuple(f"DIA_{prefix}_R{i}.raw" for i in (1, 2, 3, 4)))]; assert len(cols) == 4, cols
    return collapse(d.Genes.astype(str).str.split(";").str[0], d[cols])


def pxd011885(line):
    return maxquant(PX / "PXD011885/ex/proteinGroups_Soluble.txt", [f"iBAQ 35_{line}-soluble_Q-E_r{i}" for i in (1, 2)])


def pxd070900():
    d = pd.read_csv(PX / "PXD070900/output_AZ1050-1.tsv", sep="\t", low_memory=False)
    cols = [f"[{i}] oecf5-AZ1050-{r}.raw.PG.Quantity" for i, r in ((1, "02"), (3, "05"), (5, "08"), (7, "11"))]  # chr1_3 (control)
    return collapse(d["PG.Genes"].astype(str).str.split(";").str[0], d[cols].apply(pd.to_numeric, errors="coerce"))


def pxd026317():
    d = pd.read_csv(PX / "PXD026317/LOS_Set5_Set6_FullProt_TMT8plex_Proteins_SNRatio.txt", sep="\t", low_memory=False)
    d = d[d.Contaminant.astype(str).str.lower() != "true"]
    cols = [c for c in d.columns if c.startswith("Abundance: ")]; assert len(cols) == 16, cols
    return collapse(d["Gene Symbol"].astype(str).str.split(";").str[0].where(d["Gene Symbol"].notna()), d[cols].apply(pd.to_numeric, errors="coerce"))


def pxd019716():
    d = pd.read_csv(PX / "PXD019716/proteinGroups.txt", sep="\t", low_memory=False)
    for c in ("Reverse", "Potential contaminant", "Only identified by site"):
        d = d[d[c] != "+"]
    cols = [f"Intensity H {i}" for i in (1, 2, 3)] + [f"Intensity L {i}" for i in (4, 5, 6)]
    return collapse(d["Fasta headers"].astype(str).str.extract(r"GN=(\S+)")[0], d[cols])


def nih3t3():
    d = pd.read_csv(ROOT / "public/nih3t3/proteome/NIH3T3_copies_by_ENSMUSP.csv")
    return collapse(d.gene_names.astype(str).str.split(";").str[0].where(d.gene_names.notna()), d[["protein_copies_avg"]])


# line: (public ds dir, {proteome name: loader}); the first proteome is the primary one
PANEL = {
    "MEF": ("mcl_mef", {"PXD000666_iBAQ": lambda: pxd000666("MEF"), "PXD070900_DIA": pxd070900}),
    "Neuro2a": ("mcl_neuro2a", {"PXD000666_iBAQ": lambda: pxd000666("Neuro2A")}),
    "Hepa1-6": ("mcl_hepa16", {"PXD000666_iBAQ": lambda: pxd000666("HEPA1-6")}),
    "RAW264.7": ("mcl_raw2647", {"PXD051067_DIA": lambda: pxd051067("RAW")}),
    "BMDM": ("mcl_bmdm", {"PXD051067_DIA": lambda: pxd051067("WT_BMDM")}),
    "Ba/F3": ("mcl_baf3", {"PXD051831_iBAQ_same_study": lambda: maxquant(PX / "PXD051831/ex/proteinGroups.txt", [f"iBAQ WT_rep{i}" for i in range(1, 6)])}),
    "B16F10": ("mcl_b16f10", {"PXD011885_iBAQ_cells": lambda: pxd011885("B16F10")}),
    "4T1": ("mcl_4t1", {"PXD011885_iBAQ_cells": lambda: pxd011885("4T1")}),
    "32D": ("mcl_32d", {"PXD026317_TMT": pxd026317}),
    "naive CD4 T": ("mcl_cd4t", {"PXD058819_TMT": lambda: maxquant(PX / "PXD058819/proteinGroups.txt", [f"Reporter intensity corrected {i}" for i in (0, 1, 2)])}),
    "cortical neurons": ("mcl_neuron", {"PXD001250_iBAQ": lambda: maxquant(PX / "PXD001250/ex/proteinGroups.txt",
                                                                             [f"iBAQ cortical neurons div{d} {i}" for d in ("05", "10", "15") for i in (1, 2, 3)])}),
    "3T3-L1 adipocytes": ("mcl_3t3l1", {"PXD019716_SILAC": pxd019716}),
    "NIH3T3": ("nih3t3", {"Schwanhausser2011_copies": nih3t3}),
}

# ---------- RECIPE + baselines per run ----------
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


def run_line(P):
    runs = pd.read_csv(P / "meta/ena_runs.tsv", sep="\t")
    out, qc = {}, []
    for srr, title in zip(runs.run_accession, runs.sample_title):
        rd = P / f"processed_userpipe/{srr}/nodedup"
        if not ((rd / "fc_s1.txt").exists() and (rd / "pause_counts.csv").exists()):
            print("MISSING", srr, title, flush=True); continue
        fc = pd.read_csv(rd / "fc_s1.txt", sep="\t", comment="#"); fc["tx"] = fc.Geneid.str.split(".").str[0]
        x = ref.tx.map(fc.groupby("tx")[fc.columns[6]].max()).fillna(0).to_numpy(dtype=float)
        pc = pd.read_csv(rd / "pause_counts.csv"); pc["pid"] = pc.protein_id.str.split(".").str[0]
        pz = ref.pid.map(pc.set_index("pid").High_Pause_Counts).fillna(0).to_numpy(dtype=float)
        if np.median(x) == 0:  # fewer than half of the nodes have counts: log2(x/median+1) undefined (neuron WT_1, 3657 nodes)
            print("SKIP median node count 0", srr, title, int((x > 0).sum()), flush=True); continue
        xl =core.log2_median(x.reshape(-1, 1)).ravel()
        g = Data(x=torch.tensor(xl, dtype=torch.float32).view(-1, 1), edge_index=ei); g.seq = seq; g.pause = torch.tensor(pz, dtype=torch.float32).view(-1, 1)
        out[title] = {"RECIPE": np.mean([core.predict(m, g, dev) for m in models], 0), "RiboSeq": xl, **{k: f(xl) for k, f in BL.items()}}
        q = dict(pd.read_csv(P / f"processed_userpipe/{srr}/qc.tsv", sep="\t", header=None).values)
        fs = pd.read_csv(rd / "fc_s1.txt.summary", sep="\t", index_col=0).iloc[:, 0]
        qc.append({"run": srr, "sample": title, **q, "cds_assigned": int(fs.get("Assigned", 0)), "node_cds_counts": int(x.sum()),
                   "nodes_with_counts": int((x > 0).sum()), "mean_pause": float(pz.mean())})
    return out, pd.DataFrame(qc)


def metrics(y, preds, **tag):
    g = y.dropna().index
    for p in preds.values():
        g = g.intersection(p.dropna().index)
    return [{**tag, "method": k, "n_genes": len(g), "spearman": spearmanr(y[g], p[g])[0], "pearson": pearsonr(y[g], p[g])[0]} for k, p in preds.items()]


rows, qcs, lines = [], [], {}
for line, (ds, prots) in PANEL.items():
    out, qc = run_line(ROOT / "public" / ds)
    if not out:
        print("NO DATA", line, flush=True); continue
    qcs.append(qc.assign(line=line, ds=ds))
    meth = next(iter(out.values())).keys()
    G = {k: pd.DataFrame({s: v[k] for s, v in out.items()}, index=ref.symbol.values).loc[lambda d: d.index.notna()].groupby(level=0).mean().mean(1)
         for k in meth}
    lines[line] = G
    for pname, f in prots.items():
        y = f(); print(line, pname, "proteins", len(y), flush=True)
        rows += metrics(y, G, line=line, proteome=pname, primary=pname == next(iter(prots)), n_runs=len(out))
        for s, v in out.items():  # per Ribo-seq run
            Gs = {k: pd.Series(v[k], index=ref.symbol.values).loc[lambda d: d.index.notna()].groupby(level=0).mean() for k in meth}
            rows += [dict(r, unit=s) for r in metrics(y, Gs, line=line, proteome=pname, primary=pname == next(iter(prots)), n_runs=1)]

long = pd.DataFrame(rows); long["unit"] = long["unit"].fillna("line_mean")
qc = pd.concat(qcs)
long.to_csv(OUT / "mouse_panel_long.csv", index=False); qc.to_csv(OUT / "mouse_panel_sample_qc.csv", index=False)
pd.DataFrame({l: G["RECIPE"] for l, G in lines.items()}).to_csv(OUT / "recipe_predictions_line_gene.csv")
pd.DataFrame({l: G["RiboSeq"] for l, G in lines.items()}).to_csv(OUT / "riboseq_log2median_line_gene.csv")
lm = long[long.unit == "line_mean"]
wide = lm.pivot_table(index=["line", "proteome", "primary", "n_genes"], columns="method", values="spearman").reset_index()
wide.to_csv(OUT / "across_protein_spearman_wide.csv", index=False)
prim = lm[lm.primary]
summ = prim.groupby("method", sort=False).agg(n_lines=("line", "nunique"), n_genes=("n_genes", "median"), spearman=("spearman", "mean"),
                                              pearson=("pearson", "mean")).reset_index()
rec = prim[prim.method == "RECIPE"].set_index("line").spearman
summ["RECIPE_better_lines"] = [f"{int((rec > prim[prim.method == k].set_index('line').spearman.reindex(rec.index)).sum())}/{len(rec)}" if k != "RECIPE" else ""
                               for k in summ.method]
summ.to_csv(OUT / "mouse_panel_summary.csv", index=False)
long.assign(set="mouse_panel", analysis="across_protein_" + long.proteome).to_csv(BB / "results/mouse_panel_long.csv", index=False)
summ.assign(set="mouse_panel", analysis="across_protein_primary").to_csv(BB / "results/mouse_panel_summary.csv", index=False)
qc.to_csv(BB / "results/mouse_panel_sample_qc.csv", index=False)
pd.set_option("display.width", 250)
print(qc.round(3).to_string(index=False)); print(wide.round(3).to_string(index=False)); print(summ.round(3).to_string(index=False))
