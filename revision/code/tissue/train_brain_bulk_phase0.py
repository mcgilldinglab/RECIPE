"""7 Dec (user: phase 0 should be trained on the same tissue). Same-tissue mouse BRAIN bulk RECIPE model, trained from scratch with the
Fig. 3 protocol (core.train_model: Adam lr 7e-2, <= 3000 epochs, patience 400, best validation R^2), replacing the C18-4 cell-line
checkpoint (mouse_unknown_seed1.pth) as phase 0 of the RIBOmap brain run.
Data (Wang et al. 2021 NAR, GSE94982 + PXD025201, both from the same P42 = 6-week adult mouse brains):
  input  x     = log2(count / median + 1) of P42_Brain Ribo-seq CDS counts (rep1 SRR5262884 + rep2 SRR5262885 summed; re-processed on
                 Rorqual with code/external_ribo/userpipe_part{A,B}.sbatch, GENCODE M28, paper adapter, no dedup ->
                 public/gse94982_brain/processed_userpipe/<SRR>/nodedup/fc_s1.txt)
  pause        = High_Pause_Counts of the same two runs (MEAN of the 2 runs, as the corrected HEK293T / C18-4 NC pause = mean(NC1, NC2))
  label  y     = log2(Intensity / median + 1), P42_Brain proteome (mean of the 2 biological replicates, MaxQuant raw Intensity,
                 PXD025201_intensity_by_ENSMUSP.csv); one labelled node per gene (the gene's node with the highest P42 brain Ribo count)
  sequence / PPI = exactly the resources of the RIBOmap brain run (mouse_sequence_unknown.npy, RECIPE/data/networks/mouse_ppi_unknown.csv).
Leakage guard: genes that are TEST genes of the RIBOmap brain run (results/tissue_ribomap/s0_v2/genes.csv, split seed 0) are never labels
here (matched by Ensembl gene). Remaining labelled nodes: notebook split 75 / 16.7 / 8.3 (train / val / internal test) per seed.
Reported: internal-test and brain-run-test-gene r (P42 proteome) for each seed; the seed with the best validation R^2 is copied to
OUT_DIR/phase0_best.pth. Also saves OUT_DIR/pause_p42_brain.npy (7594, universe order) for use as the brain-run pause vector.
Usage (env SEEDS): train_brain_bulk_phase0.py OUT_DIR"""
import json, os, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import pearsonr, spearmanr
from torch_geometric.data import Data
sys.path.insert(0, "/lustre10/scratch/luyingsu/recipe/revision/server_b/code/v2_pausefix/common")
import recipe_bulk_core as core  # noqa: E402

R = Path("/lustre10/scratch/luyingsu/recipe"); B = R / "external/tissue_GSE94982"; TV = R / "public/tissue_validation"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); SEEDS = [int(s) for s in os.environ.get("SEEDS", "1 8 15").split()]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device", dev, flush=True)
RUNS = ["SRR5262884", "SRR5262885"]  # P42_Brain_Ribo_rep1, rep2

ref = pd.read_csv(R / "RECIPE/data/bulk/mouse_reference.csv"); N = len(ref)
ref["tx"] = ref.transcript_id.str.split(".").str[0]; ref["pid"] = ref.protein_id_x.str.split(".").str[0]
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
ref["gene"] = ref.tx.map(bm.drop_duplicates("tx").set_index("tx").gene)
pr = pd.read_csv(B / "proteomics/PXD025201_intensity_by_ENSMUSP.csv"); pr["pid"] = pr.protein_id.str.split(".").str[0]
ref["gene"] = ref.gene.fillna(ref.pid.map(pr.drop_duplicates("pid").set_index("pid").ensmusg))

x, pz = np.zeros(N), np.zeros(N)
for srr in RUNS:
    rd = R / "public/gse94982_brain/processed_userpipe" / srr / "nodedup"  # re-processed on Rorqual (Nibi count tables not transferred)
    fc = pd.read_csv(rd / "fc_s1.txt", sep="\t", comment="#"); fc["tx"] = fc.Geneid.str.split(".").str[0]
    x += ref.tx.map(fc.groupby("tx")[fc.columns[6]].max()).fillna(0).to_numpy(float)
    pc = pd.read_csv(rd / "pause_counts.csv"); pc["pid"] = pc.protein_id.str.split(".").str[0]
    pz += ref.pid.map(pc.groupby("pid").High_Pause_Counts.max()).fillna(0).to_numpy(float) / len(RUNS)  # mean of runs, as NC pause = mean(NC1, NC2)
print(f"P42 brain Ribo: nodes with counts {(x > 0).sum()}/{N}, total {x.sum():.3g}; pause mean {pz.mean():.1f} (C18-4 {ref.High_Pause_Countsc18nc.fillna(0).mean():.1f})", flush=True)
np.save(OUT / "pause_p42_brain.npy", pz.astype(np.float32)); np.save(OUT / "ribo_p42_brain.npy", x.astype(np.float32))

# labels: one node per gene
rep = ref.assign(cnt=x).dropna(subset=["gene"]).sort_values("cnt", ascending=False).drop_duplicates("gene")
rep_node = pd.Series(rep.index.to_numpy(), index=rep.gene.to_numpy())
pg = pr.dropna(subset=["ensmusg"]).drop_duplicates("ensmusg").set_index("ensmusg")
v = pg[["P42_Brain_rep1", "P42_Brain_rep2"]].replace(0, np.nan).mean(1); v = v[(v > 0) & v.index.isin(rep_node.index)]
y = np.zeros(N, np.float32); lab_nodes = rep_node[v.index].to_numpy(); y[lab_nodes] = core.log2_median(v.to_numpy()).astype(np.float32)
# leakage guard
g0 = pd.read_csv(R / "revision/server_b/results/tissue_ribomap/s0_v2/genes.csv")
test_genes = set(g0[g0.split == "test"].transcript_id.str.split(".").str[0].map(ref.drop_duplicates("tx").set_index("tx").gene).dropna())
is_bt = np.isin(ref.gene.to_numpy()[lab_nodes], list(test_genes)); bt_nodes, elig = lab_nodes[is_bt], lab_nodes[~is_bt]
print(f"labelled genes {len(lab_nodes)}; excluded brain-run test genes {len(bt_nodes)} (of {len(test_genes)}); eligible {len(elig)}", flush=True)

edge_index = core.load_edge_index(R / "RECIPE/data/networks/mouse_ppi_unknown.csv")
data = Data(x=torch.tensor(core.log2_median(x), dtype=torch.float32).view(-1, 1), edge_index=edge_index, y=torch.tensor(y).view(-1, 1))
data.pause = torch.tensor(pz, dtype=torch.float32).view(-1, 1)
data.seq = torch.tensor(np.load(R / "RECIPE/data/bulk/mouse_sequence_unknown.npy"), dtype=torch.float32)
xl = core.log2_median(x)
def stats(nodes, pred):
    return {"n": int(len(nodes)), "pearson": float(pearsonr(pred[nodes], y[nodes])[0]), "spearman": float(spearmanr(pred[nodes], y[nodes])[0]),
            "ribo_pearson": float(pearsonr(xl[nodes], y[nodes])[0]), "ribo_spearman": float(spearmanr(xl[nodes], y[nodes])[0])}
res = []
for s in SEEDS:
    tr, va, te = (elig[i] for i in core.notebook_split(len(elig), s))
    model, info = core.train_model(data, tr, va, s, dev, patience=400, lr=7e-2, max_epochs=3000)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    pred = core.predict(model, data, dev).ravel(); torch.save(model.state_dict(), OUT / f"model_seed{s}.pth")
    r = {"seed": s, **info, "internal_test": stats(te, pred), "brain_run_test_genes": stats(bt_nodes, pred)}; res.append(r); print(json.dumps(r), flush=True)
best = max(res, key=lambda r: r["best_val_r2"]); shutil.copy(OUT / f"model_seed{best['seed']}.pth", OUT / "phase0_best.pth")
json.dump({"runs": RUNS, "n_labelled": int(len(lab_nodes)), "n_excluded_brain_test": int(len(bt_nodes)), "seeds": res, "best_seed": best["seed"]},
          open(OUT / "summary.json", "w"), indent=1)
print("best seed", best["seed"], flush=True)
