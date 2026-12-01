"""Mouse tissue direct inference: mouse "unknown" RECIPE checkpoints (C18-4, STRING v2 PPI, corrected pausing;
results/ppi_small_pausefix/c18_unknown/mouse_ppi10090v2/model_seed{0,1,8,12,48}.pth) applied zero-shot to the GSE94982 tissue
Ribo-seq (Wang 2021 NAR; 6 tissues x E15.5/P42 x 2 reps), evaluated against the same study's proteome (PXD025201; brain and liver).

Ribo-seq input per run: tissue pipeline on Nibi (processed/<SRR>/nodedup/{fc_s1.txt, pause_counts.csv}; no dedup), mapped to the
7,594 mouse nodes as in b1_external_mouse.py (CDS counts by transcript, High_Pause_Counts by protein). x = log2(count/median+1).
Prediction = mean of the 5 seeds. Proteome: per-sample mean raw MaxQuant Intensity (2 injections; PXD025201_intensity_by_ENSMUSP.csv),
condition value = mean of the 2 biological replicates that detected it; log2(x/median+1) over the genes of the condition.
Gene level (ENSMUSG): mean prediction / input over the nodes of a gene. Raw Intensity is not length-normalised, so Spearman is the
primary metric; Pearson, R^2 and cosine on the log2(x/median+1) scale are also given (no calibration; zero-shot).
Optional mRNA baseline (MRNA=1): CDS counts of the matched mRNA-seq run, strand with most assigned reads (fc_s{0,1,2}.txt).
  1. across proteins, per Ribo-seq run vs the matched condition (and the other tissue of the same stage as a specificity control)
  2. within-gene changes: brain vs liver (per stage) and P42 vs E15.5 (per tissue), condition means, vs the proteome log2 ratio
Usage: infer_tissue_gse94982.py OUT_DIR"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy import sparse as sp
from scipy.stats import pearsonr, spearmanr, wilcoxon
from torch_geometric.data import Data
from torch_geometric.utils import from_scipy_sparse_matrix
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_pausefix/common")
import recipe_bulk_core as core  # noqa: E402

ROOT = Path("/scratch/luyingsu/recipe"); B = ROOT / "external/tissue_GSE94982"
PPI_NPZ = ROOT / "from_A_rebuttal_final/my_project/data/ppi_small_20261023/mouse_string12_v2.npz"
CKPT_FMT = str(ROOT / "revision/server_b/results/ppi_small_pausefix/c18_unknown/mouse_ppi10090v2/model_seed{s}.pth")
OUT = Path(sys.argv[1]); assert not OUT.exists(), f"{OUT} exists"; OUT.mkdir(parents=True)
MRNA = os.environ.get("MRNA", "0") == "1"
dev = torch.device("cpu"); torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))

ref = pd.read_csv(ROOT / "RECIPE/data/bulk/mouse_reference.csv"); N = len(ref)
ref["tx"] = ref.transcript_id.str.split(".").str[0]; ref["pid"] = ref.protein_id_x.str.split(".").str[0]
seq = torch.tensor(np.load(ROOT / "RECIPE/data/bulk/mouse_sequence_unknown.npy"), dtype=torch.float32)
adj = sp.load_npz(PPI_NPZ).tocoo(); assert adj.shape == (N, N), adj.shape
ei, _ = from_scipy_sparse_matrix(adj)
models = []
for s in (0, 1, 8, 12, 48):
    m = core.NeuralGraph(); m.load_state_dict(torch.load(CKPT_FMT.format(s=s), map_location="cpu")); models.append(m.to(dev).eval())

# ---------- proteome: condition-level, gene level ----------
pr = pd.read_csv(B / "proteomics/PXD025201_intensity_by_ENSMUSP.csv")
pr["pid"] = pr.protein_id.str.split(".").str[0]
ref["gene"] = ref.pid.map(pr.drop_duplicates("pid").set_index("pid").ensmusg)
CONDS = ["E15.5_Brain", "E15.5_Liver", "P42_Brain", "P42_Liver"]
pg = pr.dropna(subset=["ensmusg"]).drop_duplicates("ensmusg").set_index("ensmusg")
abd = {}
for c in CONDS:
    v = pg[[f"{c}_rep1", f"{c}_rep2"]].replace(0, np.nan).mean(1)
    v = v[(v > 0) & v.index.isin(ref.gene.dropna())]
    abd[c] = pd.Series(core.log2_median(v.to_numpy().reshape(-1, 1)).ravel(), index=v.index)
    print(c, "genes with protein on nodes", len(abd[c]), flush=True)

# ---------- Ribo-seq -> RECIPE ----------
runs = pd.read_csv(B / "meta/ena_SRP100063_runs.tsv", sep="\t")
title_col = [c for c in runs.columns if runs[c].astype(str).str.contains("_Ribo_rep").any()][0]
runs = runs.rename(columns={title_col: "title"})[["run_accession", "title"]]


def counts(rd, fname):
    fc = pd.read_csv(rd / fname, sep="\t", comment="#"); fc["tx"] = fc.Geneid.str.split(".").str[0]
    return ref.tx.map(fc.groupby("tx")[fc.columns[6]].max()).fillna(0).to_numpy(dtype=float)


pred, ribo, mrna, qc = {}, {}, {}, []
for srr, title in zip(runs.run_accession, runs.title):
    rd = B / "processed" / srr / "nodedup"
    if "_Ribo_" in title:
        if not ((rd / "fc_s1.txt").exists() and (rd / "pause_counts.csv").exists()):
            print("MISSING", srr, title, flush=True); continue
        x = counts(rd, "fc_s1.txt")
        pc = pd.read_csv(rd / "pause_counts.csv"); pc["pid"] = pc.protein_id.str.split(".").str[0]
        pz = ref.pid.map(pc.groupby("pid").High_Pause_Counts.max()).fillna(0).to_numpy()
        xl = core.log2_median(x.reshape(-1, 1)).ravel()
        g = Data(x=torch.tensor(xl, dtype=torch.float32).view(-1, 1), edge_index=ei); g.seq = seq; g.pause = torch.tensor(pz, dtype=torch.float32).view(-1, 1)
        key = title.replace("_Ribo", "")
        pred[key] = np.mean([core.predict(m, g, dev) for m in models], 0); ribo[key] = xl
        qc.append({"run": srr, "sample": title, "node_cds_counts": int(x.sum()), "nodes_with_counts": int((x > 0).sum()),
                   "median_node_count": float(np.median(x)), "mean_pause": float(pz.mean())})
    elif MRNA:
        fs = [f for f in ("fc_s0.txt", "fc_s1.txt", "fc_s2.txt") if (rd / f).exists()]
        if not fs:
            print("MISSING mRNA", srr, title, flush=True); continue
        best = max(fs, key=lambda f: counts(rd, f).sum()); x = counts(rd, best)
        mrna[title.replace("_mRNA", "")] = core.log2_median(x.reshape(-1, 1)).ravel()
        qc.append({"run": srr, "sample": title, "mrna_strand_file": best, "node_cds_counts": int(x.sum()), "nodes_with_counts": int((x > 0).sum())})
pd.DataFrame(qc).to_csv(OUT / "sample_qc.csv", index=False)
samples = list(pred)
pd.DataFrame(pred, index=ref.protein_id_x).assign(gene=ref.gene.values).to_csv(OUT / "recipe_predictions_nodes.csv.gz")


def gene_level(d):
    return pd.DataFrame(d, index=ref.gene).loc[lambda f: f.index.notna()].groupby(level=0).mean()


Pg, Rg = gene_level(pred), gene_level(ribo); Mg = gene_level(mrna) if mrna else None
Pg.to_csv(OUT / "recipe_predictions_gene.csv"); Rg.to_csv(OUT / "riboseq_log2median_gene.csv")
if Mg is not None:
    Mg.to_csv(OUT / "mrna_log2median_gene.csv")


def four(y, p):
    return {"rho": spearmanr(y, p)[0], "r": pearsonr(y, p)[0], "r2": 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
            "cos": float(y @ p / (np.linalg.norm(y) * np.linalg.norm(p)))}


# ---------- 1. across proteins, per Ribo-seq run ----------
rows = []
for s in samples:
    stage, tissue, rep = s.split("_")
    for c in CONDS:
        if not c.startswith(stage):
            continue
        y = abd[c]; g = y.index.intersection(Pg.index)
        row = {"sample": s, "proteome": c, "matched": c == f"{stage}_{tissue}", "n_genes": len(g)}
        for nm, M in (("RECIPE", Pg), ("RiboSeq", Rg)) + ((("mRNA", Mg),) if Mg is not None and s in Mg else ()):
            row.update({f"{nm}_{k}": v for k, v in four(y[g].to_numpy(), M.loc[g, s].to_numpy()).items()})
        rows.append(row)
per = pd.DataFrame(rows); per.to_csv(OUT / "across_protein_per_sample.csv", index=False)
m = per[per.matched]
summ = []
for t, d in list(m.groupby("proteome")) + [("all matched", m)]:
    r = {"condition": t, "n_runs": len(d), "n_genes_median": int(d.n_genes.median())}
    for k in ("rho", "r", "r2", "cos"):
        r.update({f"RECIPE_{k}": d[f"RECIPE_{k}"].mean(), f"RiboSeq_{k}": d[f"RiboSeq_{k}"].mean(),
                  f"RECIPE_better_{k}": f"{(d[f'RECIPE_{k}'] > d[f'RiboSeq_{k}']).sum()}/{len(d)}"})
        if f"mRNA_{k}" in d:
            r[f"mRNA_{k}"] = d[f"mRNA_{k}"].mean()
    r["wilcoxon_p_rho"] = wilcoxon(d.RECIPE_rho, d.RiboSeq_rho).pvalue if len(d) >= 5 else np.nan
    summ.append(r)
pd.DataFrame(summ).to_csv(OUT / "across_protein_summary.csv", index=False)

# ---------- 2. within-gene changes between conditions (condition means) ----------
def cmean(M, c):
    cols = [s for s in M.columns if s.startswith(c + "_")]
    return M[cols].mean(1) if cols else None


cross = []
for a, b in (("E15.5_Brain", "E15.5_Liver"), ("P42_Brain", "P42_Liver"), ("P42_Brain", "E15.5_Brain"), ("P42_Liver", "E15.5_Liver")):
    g = abd[a].index.intersection(abd[b].index).intersection(Pg.index)
    yfc = (abd[a][g] - abd[a][g].median()) - (abd[b][g] - abd[b][g].median())
    r = {"contrast": f"{a} vs {b}", "n_genes": len(g)}
    for nm, M in (("RECIPE", Pg), ("RiboSeq", Rg)) + ((("mRNA", Mg),) if Mg is not None else ()):
        if cmean(M, a) is None or cmean(M, b) is None:
            continue
        d = (cmean(M, a) - cmean(M, b))[g]
        r.update({f"{nm}_r": pearsonr(yfc, d)[0], f"{nm}_rho": spearmanr(yfc, d)[0], f"{nm}_sign_agree": float((np.sign(d) == np.sign(yfc)).mean())})
    cross.append(r)
pd.DataFrame(cross).to_csv(OUT / "within_gene_contrasts.csv", index=False)

pd.set_option("display.width", 250)
print(pd.DataFrame(qc).to_string(index=False)); print(per.round(3).to_string(index=False))
print(pd.DataFrame(summ).round(3).to_string(index=False)); print(pd.DataFrame(cross).round(3).to_string(index=False))
