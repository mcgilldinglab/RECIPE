"""7 Dec (user: every external validation needs a same-tissue bulk phase 0, processed and trained like our HEK293T / C18-4 models).
Bulk RECIPE trained from scratch (Fig. 3 protocol = core.train_model: Adam lr 7e-2, <= 3000 epochs, patience 200 human / 400 mouse,
best validation R^2, notebook split 75 / 16.7 / 8.3 with random_state = seed), ONE phase-0 model per CV fold of the single-cell run:
the fold's test genes (results/<run>/fold<k>/genes.csv) are never phase-0 labels (matched by Ensembl gene), so no test gene's protein
level reaches the single-cell model through phase 0. 3 seeds per fold; the best validation R^2 -> OUT/fold<k>/phase0_best.pth.
Ribo-seq input (processed with code/external_ribo/userpipe_part{A,B}.sbatch, no dedup; new.py not available): per-run CDS counts ->
counts per million -> mean over runs -> log2(x / median + 1) over the 7,132 / 7,594 nodes (as rNC2). Pause = mean High_Pause_Counts
over runs (as the corrected NC pause = mean(NC1, NC2)). Sequence / PPI = the files used by the single-cell run.
Datasets:
  hela   : Park et al. 2016 asynchronous HeLa Ribo-seq (GSE79664; SRR3306588/9) -> HeLa proteome of Webel et al. 2024 (PXD042233,
           7,444 HeLa QC runs, gene groups; label = median over runs of per-run median-normalised intensity, genes present in >= 50 % of runs);
           universe human_reference, PPI networks/human_ppi_unknown.csv (as hela_ribomap_recipe.py); CV run results/tissue_ribomap_hela/cv5_gencode (GENCODE-symbol gene set)
  embryo : Xiong et al. 2022 Ribo-lite (GSE165782; FGO/GV, MII, PN5, late 2-cell, 4-cell, 8-cell x 2) -> Zhang et al. 2023 MaxQuant Intensity (not iBAQ: iBAQ vs CDS length rho -0.44, Intensity -0.11, 293T NC3 +0.10)
           (PXD035696, MS200353 + MS201158 = 2 replicates of GV, MII, PN5, L2C, 4C, 8C; label = mean Intensity over the 6 stages x 2 replicates,
           non-zero values); universe mouse_reference, PPI networks/mouse_ppi_unknown.csv; CV run results/tissue_riboitp_embryo/cv5
Outputs OUT/{pause.npy, ribo_log2median.npy, labels.csv, summary.json, fold<k>/model_seed<s>.pth, fold<k>/phase0_best.pth}
Usage (env SEEDS): train_sametissue_phase0_cv.py hela|embryo OUT_DIR"""
import json, os, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import pearsonr, spearmanr
from torch_geometric.data import Data
sys.path.insert(0, "/lustre10/scratch/luyingsu/recipe/revision/server_b/code/v2_pausefix/common")
import recipe_bulk_core as core  # noqa: E402

R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"; MD = R / "RECIPE/data"
DS, OUT = sys.argv[1], Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True); SEEDS = [int(s) for s in os.environ.get("SEEDS", "1 8 15").split()]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device", dev, flush=True)
CFG = {"hela": dict(sp="human", pid="protein_x", ribo="hela_park2016", cv="tissue_ribomap_hela/cv5_gencode", patience=200),
       "embryo": dict(sp="mouse", pid="protein_id_x", ribo="riboite_embryo_xiong2022", cv="tissue_riboitp_embryo/cv5", patience=400)}[DS]
ref = pd.read_csv(MD / f"bulk/{CFG['sp']}_reference.csv"); N = len(ref)
ref["tx"] = ref.transcript_id.str.split(".").str[0]; ref["pid"] = ref[CFG["pid"]].str.split(".").str[0]
bm = pd.read_csv(TV / f"orthologs/{CFG['sp']}_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
ref["gene"] = ref.tx.map(bm.drop_duplicates("tx").set_index("tx").gene).fillna(ref.pid.map(bm.dropna(subset=["prot"]).drop_duplicates("prot").set_index("prot").gene))
sym2gene = bm.dropna(subset=["symbol"]).drop_duplicates("symbol").set_index("symbol").gene
if CFG["sp"] == "human":  # the human BioMart table lacks ~2,500 universe transcripts (e.g. FKBP4) -> gene key = GENCODE v38 gene symbol of the node
    gc = pd.read_csv(R / "public/reference/human_gencode38/gencode38_cds.csv", usecols=["transcript_id", "gene_name"]); gc["tx"] = gc.transcript_id.str.split(".").str[0]
    ref["gene"] = ref.tx.map(gc.drop_duplicates("tx").set_index("tx").gene_name); u = ref.gene.dropna().unique(); sym2gene = pd.Series(u, index=u)

# ---------- Ribo-seq input and pausing ----------
runs = pd.read_csv(R / f"public/{CFG['ribo']}/meta/ena_runs.tsv", sep="\t").run_accession.tolist(); cpm, pz = [], []
for r in runs:
    rd = R / f"public/{CFG['ribo']}/processed_userpipe/{r}/nodedup"
    fc = pd.read_csv(rd / "fc_s1.txt", sep="\t", comment="#"); fc["tx"] = fc.Geneid.str.split(".").str[0]; tot = fc[fc.columns[6]].sum()
    cpm.append(ref.tx.map(fc.groupby("tx")[fc.columns[6]].max()).fillna(0).to_numpy(float) / tot * 1e6)
    pc = pd.read_csv(rd / "pause_counts.csv"); pc["pid"] = pc.protein_id.str.split(".").str[0]
    pz.append(ref.pid.map(pc.groupby("pid").High_Pause_Counts.max()).fillna(0).to_numpy(float))
x = np.mean(cpm, 0); pz = np.mean(pz, 0); xl = core.log2_median(x)
print(f"{DS}: {len(runs)} runs; nodes with counts {(x > 0).sum()}/{N}; pause mean {pz.mean():.1f}", flush=True)
np.save(OUT / "pause.npy", pz.astype(np.float32)); np.save(OUT / "ribo_log2median.npy", xl.astype(np.float32))

# ---------- labels (gene level) ----------
if DS == "hela":
    W = pd.read_csv(TV / "webel2024_hela_pxd042233/intensities_wide_selected_N07444_M04547.csv", index_col=0)
    W = W.loc[:, W.notna().mean() >= 0.5]; W = W.div(W.median(1), axis=0); v = W.median()  # per-run median-normalised, then median over runs
    v.index = [sym2gene.get(s.split(";")[0]) for s in v.index]
else:
    up2gene = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").gene; vals = []
    for f in ("MS200353_proteinGroups.txt", "MS201158_proteinGroups.txt"):
        pg = pd.read_csv(TV / f"zhang2023_embryo_pxd035696/{f}", sep="\t", low_memory=False)
        pg = pg[(pg.get("Reverse", "") != "+") & (pg.get("Potential contaminant", "") != "+") & (pg.get("Only identified by site", "") != "+")]
        def g_of(row):
            for a in str(row["Majority protein IDs"]).split(";"):
                a = a.split("|")[1] if "|" in a else a; g = up2gene.get(a.split("-")[0])
                if g is not None: return g
            return sym2gene.get(str(row.get("Gene names", "")).split(";")[0])
        pg["gene"] = pg.apply(g_of, axis=1)
        m = pg.dropna(subset=["gene"]).set_index("gene")[[f"Intensity {s}" for s in ("GV", "MII", "PN5", "L2C", "4C", "8C")]].replace(0, np.nan)
        vals.append(m.groupby(level=0).max())  # one row per gene per file before aligning the two files
    v = pd.concat(vals, axis=1).mean(1)
v = v[v.index.notna() & (v > 0)]; v = v[~v.index.duplicated()]
rep = ref.assign(cnt=x).dropna(subset=["gene"]).sort_values("cnt", ascending=False).drop_duplicates("gene")
rep_node = pd.Series(rep.index.to_numpy(), index=rep.gene.to_numpy()); v = v[v.index.isin(rep_node.index)]
lab_nodes = rep_node[v.index].to_numpy(); y = np.zeros(N, np.float32); y[lab_nodes] = core.log2_median(v.to_numpy()).astype(np.float32)
pd.DataFrame({"node": lab_nodes, "gene": v.index, "label": y[lab_nodes]}).to_csv(OUT / "labels.csv", index=False)
print(f"labelled genes {len(lab_nodes)}; ribo vs label r {pearsonr(xl[lab_nodes], y[lab_nodes])[0]:.3f}", flush=True)

edge_index = core.load_edge_index(MD / f"networks/{CFG['sp']}_ppi_unknown.csv")
data = Data(x=torch.tensor(xl, dtype=torch.float32).view(-1, 1), edge_index=edge_index, y=torch.tensor(y).view(-1, 1))
data.pause = torch.tensor(pz, dtype=torch.float32).view(-1, 1)
data.seq = torch.tensor(np.load(MD / f"bulk/{CFG['sp']}_sequence_unknown.npy"), dtype=torch.float32)
tx2gene = ref.drop_duplicates("tx").set_index("tx").gene
def stats(nodes, pred):
    return {"n": int(len(nodes)), "pearson": float(pearsonr(pred[nodes], y[nodes])[0]), "spearman": float(spearmanr(pred[nodes], y[nodes])[0]),
            "ribo_pearson": float(pearsonr(xl[nodes], y[nodes])[0])}
summary = {"dataset": DS, "runs": runs, "n_labelled": int(len(lab_nodes)), "folds": []}
for k in range(5):
    O = OUT / f"fold{k}"; O.mkdir(exist_ok=True)
    g = pd.read_csv(R / f"revision/server_b/results/{CFG['cv']}/fold{k}/genes.csv")
    tg = set(g[g.split == "test"].transcript_id.str.split(".").str[0].map(tx2gene).dropna())
    is_t = np.isin(ref.gene.to_numpy()[lab_nodes], list(tg)); ft, elig = lab_nodes[is_t], lab_nodes[~is_t]; res = []
    for s in SEEDS:
        tr, va, te = (elig[i] for i in core.notebook_split(len(elig), s))
        model, info = core.train_model(data, tr, va, s, dev, patience=CFG["patience"], lr=7e-2, max_epochs=3000)
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
        pred = core.predict(model, data, dev); torch.save(model.state_dict(), O / f"model_seed{s}.pth")
        r = {"fold": k, "seed": s, **info, "internal_test": stats(te, pred), "fold_test_genes": stats(ft, pred) if len(ft) > 2 else None}; res.append(r); print(json.dumps(r), flush=True)
    best = max(res, key=lambda r: r["best_val_r2"]); shutil.copy(O / f"model_seed{best['seed']}.pth", O / "phase0_best.pth")
    summary["folds"].append({"fold": k, "n_excluded": int(len(ft)), "best_seed": best["seed"], "runs": res})
json.dump(summary, open(OUT / "summary.json", "w"), indent=1); print("done", flush=True)
