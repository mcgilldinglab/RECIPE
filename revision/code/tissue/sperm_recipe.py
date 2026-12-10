"""7 Dec (user: external validation B, criteria file deliverables_round2/external_truth_selection_criteria_20261207.md).
RECIPE single-cell module (GitHub package v2 functions, unchanged; same design as embryo_riboitp_recipe.py) on Ribo-seq of purified mouse
spermatogenic cells (Wang ZY et al. 2020 Nature, ArrayExpress E-MTAB-7247: pachytene spermatocytes, round spermatids, elongating spermatids,
2 replicates each; each library = one 'cell'), re-processed with code/external_ribo/userpipe_part{A,B}.sbatch (TruSeq adapter, no dedup)
-> public/sperm_wang2020/processed_userpipe/<ERR>/nodedup/fc_s1.txt (transcript-level CDS counts).
Label = stage-pooled abundance of the independent TMT10 proteome of FACS-purified germ cells (Li et al. 2022, PXD020874; MaxQuant MS1
'Intensity' of the pooled TMT mixtures = spermatogonia + spermatocytes + round + elongated spermatids, 2 TMT groups -> mean).
The per-stage reporter intensities (truth) are used only by sperm_eval.py.
Mouse RECIPE resources as the other mouse runs (universe mouse_reference; seq / PPI unknown; phase 0 mouse_unknown_seed1.pth or PHASE0_CKPT;
pausing High_Pause_Countsc18nc or PAUSE_NPY). Genes = universe transcripts with >= 1 CDS read in any library. 5-fold CV over labelled genes
(fixed permutation seed 0; fold k test, k+1 val), as the embryo / HeLa runs. RNA-seq of the same cells (authors' CDS read counts) saved for the eval.
Outputs OUT_DIR/{cells.csv, raw_counts.npy, rna_cells.csv, rna_counts.npy}, OUT_DIR/fold<k>/{genes.csv, prediction_seed<s>.npy, prediction_nohead.npy, summary.json}
Usage (env PHASE2_SEEDS): sperm_recipe.py OUT_DIR"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, torch
R = Path("/lustre10/scratch/luyingsu/recipe"); sys.path.insert(0, os.environ.get("RECIPE_SRC", str(R / "github_RECIPE_r3/RECIPE/src")))  # 8 Dec: RECIPE_SRC=github_RECIPE_r4 (head_mode gene default)
from recipe.single_cell_v2 import (encode_cells, finetune_pseudobulk, gene_level_base, libsize_log_median_input, set_all_seeds,  # noqa: E402
                                   smoothed_deviation, strip_version, train_phase2_with_restart, within_condition_cell_graph)
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); SEEDS = [int(s) for s in os.environ.get("PHASE2_SEEDS", "15 0 8").split()]
TV = R / "public/tissue_validation"; MD = R / "RECIPE/data"; PUB = R / "public/sperm_wang2020"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)  # noqa: E731
ST = {"spermatocytes": "Spermatocyte", "roundSpermatids": "Round", "elongatingSpermatids": "Elongated"}

ref = pd.read_csv(MD / "bulk/mouse_reference.csv"); ref["tx"] = strip_version(ref.transcript_id); ref["prot"] = strip_version(ref.protein_id_x)
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
# Ribo-seq (our pipeline)
runs = pd.read_csv(PUB / "meta/ena_runs.tsv", sep="\t"); cols, stage = [], []
X = pd.DataFrame(index=ref.tx)
for _, r in runs.iterrows():
    fc = pd.read_csv(PUB / f"processed_userpipe/{r.run_accession}/nodedup/fc_s1.txt", sep="\t", comment="#"); fc["tx"] = strip_version(fc.Geneid)
    X[r.run_accession] = fc.groupby("tx")[fc.columns[6]].max().reindex(ref.tx).fillna(0).to_numpy()
    stage.append(ST[r.sample_title.split("_")[1]])
stage = np.array(stage); keep = X.sum(1).to_numpy() > 0; gidx = np.where(keep)[0]; genes = ref.tx.to_numpy()[gidx]; X = X.iloc[gidx]; X.index = genes
log(f"Ribo libraries {X.shape[1]} {pd.Series(stage).value_counts().to_dict()}, universe genes with CDS reads {len(genes)} / {len(ref)}")
pd.DataFrame({"cell": X.columns, "stage": stage}).to_csv(OUT / "cells.csv", index=False); np.save(OUT / "raw_counts.npy", X.to_numpy(np.float32))
# RNA-seq of the same cells (authors' CDS read counts, gene level -> universe transcript of that gene)
g2tx = bm[bm.tx.isin(set(genes))].drop_duplicates("gene").set_index("gene").tx; rcols, rstage = [], []; RN = pd.DataFrame(index=genes)
for k_, s_ in ST.items():
    for i in (1, 2):
        t = pd.read_csv(PUB / f"rna_authors/mouse_{k_}_rna_{i}.txt", sep="\t"); t["tx"] = t.Gene_ID.map(g2tx)
        RN[f"{k_}_rna_{i}"] = t.dropna(subset=["tx"]).groupby("tx").CDS_read_count.sum().reindex(genes).fillna(0).to_numpy(); rstage.append(s_)
pd.DataFrame({"cell": RN.columns, "stage": rstage}).to_csv(OUT / "rna_cells.csv", index=False); np.save(OUT / "rna_counts.npy", RN.to_numpy(np.float32))
# label: pooled TMT mixture MS1 intensity (Li 2022), mean of the 2 TMT groups
pg = pd.read_csv(TV / "sperm_li2022_pxd020874/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+") & (pg.get("Only identified by site") != "+")]
up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot; prot2tx = dict(zip(ref.prot, ref.tx))
sym2tx = {}
for s_, t_ in zip(bm[bm.tx.isin(set(ref.tx))].symbol, bm[bm.tx.isin(set(ref.tx))].tx): sym2tx.setdefault(s_, t_)
def pg_tx(row):
    for a in str(row["Majority protein IDs"]).split(";"):
        a = a.split("|")[1] if "|" in a else a; p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return sym2tx.get(str(row["Gene names"]).split(";")[0])
pg["tx"] = pg.apply(pg_tx, axis=1); pg = pg.dropna(subset=["tx"])
pg["pooled"] = pg[["Intensity Goup1", "Intensity Goup2"]].replace(0, np.nan).mean(1)
pg = pg.dropna(subset=["pooled"]).sort_values("pooled", ascending=False).drop_duplicates("tx")
inten = pg.set_index("tx").pooled.reindex(genes); has = inten.notna().to_numpy(); med = float(np.nanmedian(inten))
labels = np.where(has, np.log2(inten.fillna(0).to_numpy() / med + 1), 0.0); lab = np.where(has)[0]; log(f"labelled genes {len(lab)}"); assert len(lab) > 100
fr = np.array(["Sperm"] * X.shape[1]); rich = np.ones(X.shape[1], bool)
per_cell, pseudobulk, scale = libsize_log_median_input(X, rich, has)
pause = ref.High_Pause_Countsc18nc.fillna(0).to_numpy(np.float32)[gidx]
if os.environ.get("PAUSE_NPY"): pause = np.load(os.environ["PAUSE_NPY"]).astype(np.float32)[gidx]; log("pause from", os.environ["PAUSE_NPY"])
P = pd.read_csv(MD / "networks/mouse_ppi_unknown.csv").to_numpy(np.float32); ppi = sp.coo_matrix(P[np.ix_(gidx, gidx)]); del P
seq = np.load(MD / "bulk/mouse_sequence_unknown.npy", mmap_mode="r")[gidx].astype(np.float32)
PHASE0 = os.environ.get("PHASE0_CKPT", str(R / "RECIPE/models/bulk/mouse_unknown_seed1.pth")); log("phase 0", PHASE0)
state0 = torch.load(PHASE0, map_location="cpu", weights_only=False); state0 = state0 if isinstance(state0, dict) else state0.state_dict()
cbg = per_cell.T.to_numpy(np.float32); edge = within_condition_cell_graph(cbg, fr, n_neighbors=3, n_pcs=50, seed=42); devn = (smoothed_deviation(cbg, edge, rich) if os.environ.get("DEV_SMOOTH", "knn") == "knn" else (cbg - cbg[rich].mean(0, keepdims=True)).astype(np.float32)); print("RECIPE_SRC", sys.path[0], "| DEV_SMOOTH", os.environ.get("DEV_SMOOTH", "knn"), flush=True)
perm = np.random.default_rng(0).permutation(lab); folds = np.array_split(perm, 5); sym = bm.drop_duplicates("tx").set_index("tx").symbol
for k in range(5):
    O = OUT / f"fold{k}"; O.mkdir(exist_ok=True)
    te, va = np.sort(folds[k]), np.sort(folds[(k + 1) % 5]); tr = np.sort(np.setdiff1d(lab, np.r_[te, va])); split = (tr, va, te)
    spl = np.full(len(genes), "unlabelled", dtype=object); spl[tr], spl[va], spl[te] = "train", "val", "test"
    pd.DataFrame({"transcript_id": genes, "symbol": [sym.get(t, "") for t in genes], "split": spl, "label": np.where(has, labels, np.nan)}).to_csv(O / "genes.csv", index=False)
    state1, ft = finetune_pseudobulk(state0, pseudobulk, labels, split, ppi, seq, pause, dev, seed=8)
    z, _ = encode_cells(state1, per_cell, fr, {"Sperm": pause}, ppi, seq, dev)
    base, binfo = gene_level_base(per_cell.to_numpy(), X.to_numpy(), rich, labels, tr, ppi)
    np.save(O / "prediction_nohead.npy", (base[None, :] + devn).astype(np.float32)); res = []
    for s in SEEDS:
        set_all_seeds(s); _, pred, info = train_phase2_with_restart(z, base, devn, labels, split, rich, edge, seed=s, device=dev, lam=1.0)
        np.save(O / f"prediction_seed{s}.npy", pred.astype(np.float32)); res.append(info)
    json.dump({"fold": k, "n_train": len(tr), "n_val": len(va), "n_test": len(te), "phase1": ft, "gene_base": binfo, "runs": res}, open(O / "summary.json", "w"), indent=1, default=float)
    log(f"fold {k}: phase1 {ft}; phase2 " + "; ".join(f"s{r['seed']} val {r['best_val_r2']:.3f} test {r['test_r2_at_best_val']:.3f} bcv {r['between_cell_var_share']:.2f}" for r in res))
log("done")
