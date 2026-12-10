"""7 Dec (user: other datasets with matched proteomes). RECIPE single-cell module (GitHub package v2 functions, unchanged) on RIBOmap
HeLa-FUCCI single-cell translatomes (Zeng et al. 2023; 981 genes, 1,949 cells, FUCCI phase G1 / S / G2M), trained ONLY on the
phase-pooled HeLa abundance (Herr et al. 2020 MCP, PXD011836, MaxQuant 'Intensity E1' = MS1 intensity of the TMT total-proteome
experiment, all phases pooled). The phase-resolved TMT reporter ratios of the same experiment (G1 / S / G2M, 3 replicates each) are
the external truth (hela_ribomap_eval.py), never used here.
Human RECIPE bulk resources: universe data/bulk/human_reference.csv (ENST / ENSP), human sequence embeddings and PPI (unknown task),
phase-0 models/bulk/human_unknown_seed0.pth, pausing input High_Pause_Countsnc (HEK293T bulk; same vector for every cell).
Genes = universe genes measured by RIBOmap (symbol -> Ensembl gene -> universe transcript); labelled genes split by 5-fold CV:
fixed permutation (seed 0), fold FOLD = test, fold FOLD+1 = validation, rest = train, so every labelled gene is tested once over
FOLD = 0..4. One condition; all cells are the control. Variant 'nohead' = gene-level base + lambda(1) * deviation.
Outputs OUT_DIR/fold<k>/: genes.csv, prediction_seed<s>.npy, prediction_nohead.npy (cells x genes), summary.json; OUT_DIR/cells.csv,
raw_counts.npy (genes x cells, all universe-mapped genes).
Usage (env PHASE2_SEEDS): hela_ribomap_recipe.py OUT_DIR"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, torch
R = Path("/lustre10/scratch/luyingsu/recipe"); sys.path.insert(0, os.environ.get("RECIPE_SRC", str(R / "github_RECIPE_r3/RECIPE/src")))  # 8 Dec: RECIPE_SRC=github_RECIPE_r4 (head_mode gene default)
from recipe.single_cell_v2 import (encode_cells, finetune_pseudobulk, gene_level_base, libsize_log_median_input, set_all_seeds,  # noqa: E402
                                   smoothed_deviation, strip_version, train_phase2_with_restart, within_condition_cell_graph)
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); SEEDS = [int(s) for s in os.environ.get("PHASE2_SEEDS", "15 0 8").split()]
TV = R / "public/tissue_validation"; MD = R / "RECIPE/data"; dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)  # noqa: E731

ref = pd.read_csv(MD / "bulk/human_reference.csv"); ref["tx"] = strip_version(ref.transcript_id); ref["prot"] = strip_version(ref.protein_x)
bm = pd.read_csv(TV / "orthologs/human_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
bm_u = bm[bm.tx.isin(set(ref.tx))]; UNIV = ref.tx.to_numpy()
gc = pd.read_csv(R / "public/reference/human_gencode38/gencode38_cds.csv", usecols=["transcript_id", "gene_name"]); gc["tx"] = gc.transcript_id.str.split(".").str[0]
gc = gc.drop_duplicates("tx").set_index("tx").gene_name.reindex(UNIV).dropna()  # 7 Dec: GENCODE v38 symbols (the BioMart table lacks ~2,500 universe transcripts)
sym2tx = {}
for s_, t_ in zip(gc.to_numpy(), gc.index): sym2tx.setdefault(s_, t_)
tx2sym = gc.to_dict()
X = pd.read_csv(TV / "ribomap/cell_culture_ribomap_expression_matrix_raw.csv", index_col=0)
meta = pd.read_csv(TV / "ribomap/cell_culture_ribomap_metadata.csv", skiprows=[1]).set_index("NAME").reindex(X.columns)
X = X[X.index.isin(sym2tx.keys())]; X.index = [sym2tx[s] for s in X.index]; X = X.groupby(level=0).sum()
gidx = np.where(ref.tx.isin(X.index))[0]; genes = ref.tx.to_numpy()[gidx]; X = X.reindex(genes)
log(f"RIBOmap HeLa cells {X.shape[1]}, phases {meta.cell_cycle.value_counts().to_dict()}, universe genes {len(genes)}")
pd.DataFrame({"cell": X.columns, "phase": meta.cell_cycle.to_numpy()}).to_csv(OUT / "cells.csv", index=False)
np.save(OUT / "raw_counts.npy", X.fillna(0).to_numpy(np.float32))
# label: HeLa MS1 intensity of the total-proteome TMT experiment (all phases pooled)
pg = pd.read_csv(TV / "herr2020_hela_cc/txt/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.Reverse != "+") & (pg["Potential contaminant"] != "+")]
up2prot = bm.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot; prot2tx = dict(zip(ref.prot, ref.tx))
def pg_tx(row):
    for a in str(row["Majority protein IDs"]).split(";"):
        p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return sym2tx.get(str(row["Gene names"]).split(";")[0])
pg["tx"] = pg.apply(pg_tx, axis=1); pg = pg.dropna(subset=["tx"]); pg = pg[pg["Intensity E1"] > 0].sort_values("Intensity E1", ascending=False).drop_duplicates("tx")
inten = pg.set_index("tx")["Intensity E1"].reindex(genes); has = inten.notna().to_numpy(); med = float(np.nanmedian(inten))
labels = np.where(has, np.log2(inten.fillna(0).to_numpy() / med + 1), 0.0); lab = np.where(has)[0]
log(f"labelled genes {len(lab)}")
# shared inputs
fr = np.array(["HeLa"] * X.shape[1]); rich = np.ones(X.shape[1], bool)
per_cell, pseudobulk, scale = libsize_log_median_input(X, rich, has)
pause = ref.High_Pause_Countsnc.fillna(0).to_numpy(np.float32)[gidx]
if os.environ.get("PAUSE_NPY"): pause = np.load(os.environ["PAUSE_NPY"]).astype(np.float32)[gidx]; log("pause from", os.environ["PAUSE_NPY"])  # 7 Dec: same-tissue pausing
P = pd.read_csv(MD / "networks/human_ppi_unknown.csv").to_numpy(np.float32); assert P.shape == (len(ref), len(ref))
ppi = sp.coo_matrix(P[np.ix_(gidx, gidx)]); del P
seq = np.load(MD / "bulk/human_sequence_unknown.npy", mmap_mode="r")[gidx].astype(np.float32)
state0 = torch.load(R / "RECIPE/models/bulk/human_unknown_seed0.pth", map_location="cpu", weights_only=False)
state0 = state0 if isinstance(state0, dict) else state0.state_dict()
P0FMT = os.environ.get("PHASE0_FMT")  # 7 Dec: same-tissue phase 0, one checkpoint per fold (e.g. .../fold{k}/phase0_best.pth)
cbg = per_cell.T.to_numpy(np.float32); edge = within_condition_cell_graph(cbg, fr, n_neighbors=3, n_pcs=50, seed=42); devn = (smoothed_deviation(cbg, edge, rich) if os.environ.get("DEV_SMOOTH", "knn") == "knn" else (cbg - cbg[rich].mean(0, keepdims=True)).astype(np.float32)); print("RECIPE_SRC", sys.path[0], "| DEV_SMOOTH", os.environ.get("DEV_SMOOTH", "knn"), flush=True)
perm = np.random.default_rng(0).permutation(lab); folds = np.array_split(perm, 5)
for k in range(5):
    O = OUT / f"fold{k}"; O.mkdir(exist_ok=True)
    te, va = np.sort(folds[k]), np.sort(folds[(k + 1) % 5]); tr = np.sort(np.setdiff1d(lab, np.r_[te, va])); split = (tr, va, te)
    spl = np.full(len(genes), "unlabelled", dtype=object); spl[tr], spl[va], spl[te] = "train", "val", "test"
    pd.DataFrame({"transcript_id": genes, "symbol": [tx2sym.get(t, "") for t in genes], "split": spl,
                  "label": np.where(has, labels, np.nan)}).to_csv(O / "genes.csv", index=False)
    st0 = state0 if not P0FMT else torch.load(P0FMT.format(k=k), map_location="cpu", weights_only=False)
    if P0FMT: log(f"fold {k} phase 0", P0FMT.format(k=k))
    state1, ft = finetune_pseudobulk(st0, pseudobulk, labels, split, ppi, seq, pause, dev, seed=8)
    z, _ = encode_cells(state1, per_cell, fr, {"HeLa": pause}, ppi, seq, dev)
    base, binfo = gene_level_base(per_cell.to_numpy(), X.fillna(0).to_numpy(), rich, labels, tr, ppi)
    np.save(O / "prediction_nohead.npy", (base[None, :] + devn).astype(np.float32)); runs = []
    for s in SEEDS:
        set_all_seeds(s); _, pred, info = train_phase2_with_restart(z, base, devn, labels, split, rich, edge, seed=s, device=dev, lam=1.0)
        np.save(O / f"prediction_seed{s}.npy", pred.astype(np.float32)); runs.append(info)
    json.dump({"fold": k, "n_train": len(tr), "n_val": len(va), "n_test": len(te), "phase1": ft, "gene_base": binfo, "runs": runs}, open(O / "summary.json", "w"), indent=1, default=float)
    log(f"fold {k}: phase1 {ft}; phase2 " + "; ".join(f"s{r['seed']} val {r['best_val_r2']:.3f} test {r['test_r2_at_best_val']:.3f} bcv {r['between_cell_var_share']:.2f}" for r in runs))
log("done")
