"""7 Dec (user: embryo validation). RECIPE single-cell module (GitHub package v2 functions, unchanged) on Ribo-ITP single mouse oocytes /
embryos (Ozadam et al. 2023 Nature, GSE185732 cds_counts: GV 5, MII 5, 1-cell 5, 2-cell 3, 4-cell 3, 8-cell 4; each sample = one
oocyte / embryo, treated as one 'cell'), trained ONLY on the stage-pooled embryo proteome (Kakihara et al. 2025 Genes Cells, jPOST
JPST003519 / PXD059122, MaxQuant LFQ, mean over GV, MII, 1-, 2-, 4-, 8-cell). The stage-resolved LFQ (2 replicates per stage) is the
external truth (embryo_riboitp_eval.py), never used here.
Mouse RECIPE resources as brain_ribomap_recipe.py (universe mouse_reference ENSMUST / ENSMUSP, mouse seq / PPI unknown, phase-0
mouse_unknown_seed1.pth, pausing High_Pause_Countsc18nc for every sample). Ribo-ITP transcript names (gene-2xx) -> gene symbol ->
universe transcript (Ensembl BioMart), counts summed per gene. Proteins: UniProt (Majority protein IDs) -> ENSMUSP -> universe.
5-fold CV over labelled genes exactly as hela_ribomap_recipe.py; one condition; variant 'nohead' = base + deviation.
Outputs OUT_DIR/fold<k>/{genes.csv, prediction_seed<s>.npy, prediction_nohead.npy, summary.json}, OUT_DIR/{cells.csv, raw_counts.npy,
rna_counts.npy, rna_cells.csv}.
Usage (env PHASE2_SEEDS): embryo_riboitp_recipe.py OUT_DIR"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, torch
R = Path("/lustre10/scratch/luyingsu/recipe"); sys.path.insert(0, os.environ.get("RECIPE_SRC", str(R / "github_RECIPE_r3/RECIPE/src")))  # 8 Dec: RECIPE_SRC=github_RECIPE_r4 (head_mode gene default)
from recipe.single_cell_v2 import (encode_cells, finetune_pseudobulk, gene_level_base, libsize_log_median_input, set_all_seeds,  # noqa: E402
                                   smoothed_deviation, strip_version, train_phase2_with_restart, within_condition_cell_graph)
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); SEEDS = [int(s) for s in os.environ.get("PHASE2_SEEDS", "15 0 8").split()]
TV = R / "public/tissue_validation"; MD = R / "RECIPE/data"; dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)  # noqa: E731
STAGES = ["GV", "MII", "1cell", "2cell", "4cell", "8cell"]

ref = pd.read_csv(MD / "bulk/mouse_reference.csv"); ref["tx"] = strip_version(ref.transcript_id); ref["prot"] = strip_version(ref.protein_id_x)
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
bm_u = bm[bm.tx.isin(set(ref.tx))]; sym2tx = {}
for s, t in zip(bm_u.symbol, bm_u.tx): sym2tx.setdefault(s, t)
c = pd.read_csv(TV / "riboitp_gse185732/GSE185732_cds_counts.csv.gz", index_col=0); c.index = c.index.str.rsplit("-", n=1).str[0]
c = c[c.index.isin(sym2tx.keys())]; c.index = [sym2tx[s] for s in c.index]; c = c.groupby(level=0).sum()
gidx = np.where(ref.tx.isin(c.index))[0]; genes = ref.tx.to_numpy()[gidx]; c = c.reindex(genes).fillna(0)
ribo = [x for x in c.columns if "RNAseq" not in x]; rna = [x for x in c.columns if "RNAseq" in x]
X = c[ribo]; stage = np.array([x.rsplit("-", 1)[0] for x in ribo]); rstage = np.array([x.split("-")[0] for x in rna])
log(f"Ribo-ITP samples {len(ribo)} {pd.Series(stage).value_counts().to_dict()}, RNA-seq {len(rna)}, universe genes {len(genes)}")
pd.DataFrame({"cell": ribo, "stage": stage}).to_csv(OUT / "cells.csv", index=False); np.save(OUT / "raw_counts.npy", X.to_numpy(np.float32))
pd.DataFrame({"cell": rna, "stage": rstage}).to_csv(OUT / "rna_cells.csv", index=False); np.save(OUT / "rna_counts.npy", c[rna].to_numpy(np.float32))
# label: stage-pooled LFQ
pg = pd.read_csv(TV / "kakihara2025_embryo/proteinGroups_Wholeembryo_2021_03ver.txt", sep="\t", low_memory=False)
pg = pg[(pg.Reverse != "+") & (pg["Potential contaminant"] != "+") & (pg["Only identified by site"] != "+")]
up2prot = bm_u.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot; prot2tx = dict(zip(ref.prot, ref.tx))
def pg_tx(ids):
    for a in str(ids).split(";"):
        if a.startswith("CON__") or a.startswith("REV__"): continue
        a = a.split("|")[1] if "|" in a else a  # 'sp|Q5U405|TMPSD_MOUSE' -> Q5U405
        p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    return None
pg["tx"] = pg["Majority protein IDs"].map(pg_tx); pg = pg.dropna(subset=["tx"])
L = pg[[f"LFQ intensity {s}_{i}" for s in STAGES for i in (1, 2)]].replace(0, np.nan); pg["pooled"] = L.mean(1)
pg = pg.dropna(subset=["pooled"]).sort_values("pooled", ascending=False).drop_duplicates("tx")
lfq = pg.set_index("tx").pooled.reindex(genes); has = lfq.notna().to_numpy(); med = float(np.nanmedian(lfq))
labels = np.where(has, np.log2(lfq.fillna(0).to_numpy() / med + 1), 0.0); lab = np.where(has)[0]; log(f"labelled genes {len(lab)}"); assert len(lab) > 100, "protein id mapping failed"
fr = np.array(["Embryo"] * len(ribo)); rich = np.ones(len(ribo), bool)
per_cell, pseudobulk, scale = libsize_log_median_input(X, rich, has)
pause = ref.High_Pause_Countsc18nc.fillna(0).to_numpy(np.float32)[gidx]
if os.environ.get("PAUSE_NPY"): pause = np.load(os.environ["PAUSE_NPY"]).astype(np.float32)[gidx]; log("pause from", os.environ["PAUSE_NPY"])  # 7 Dec: same-tissue pausing
P = pd.read_csv(MD / "networks/mouse_ppi_unknown.csv").to_numpy(np.float32); ppi = sp.coo_matrix(P[np.ix_(gidx, gidx)]); del P
seq = np.load(MD / "bulk/mouse_sequence_unknown.npy", mmap_mode="r")[gidx].astype(np.float32)
state0 = torch.load(R / "RECIPE/models/bulk/mouse_unknown_seed1.pth", map_location="cpu", weights_only=False)
state0 = state0 if isinstance(state0, dict) else state0.state_dict()
P0FMT = os.environ.get("PHASE0_FMT")  # 7 Dec: same-tissue phase 0, one checkpoint per fold (e.g. .../fold{k}/phase0_best.pth)
cbg = per_cell.T.to_numpy(np.float32); edge = within_condition_cell_graph(cbg, fr, n_neighbors=3, n_pcs=50, seed=42); devn = (smoothed_deviation(cbg, edge, rich) if os.environ.get("DEV_SMOOTH", "knn") == "knn" else (cbg - cbg[rich].mean(0, keepdims=True)).astype(np.float32)); print("RECIPE_SRC", sys.path[0], "| DEV_SMOOTH", os.environ.get("DEV_SMOOTH", "knn"), flush=True)
perm = np.random.default_rng(0).permutation(lab); folds = np.array_split(perm, 5); sym = bm_u.drop_duplicates("tx").set_index("tx").symbol
for k in range(5):
    O = OUT / f"fold{k}"; O.mkdir(exist_ok=True)
    te, va = np.sort(folds[k]), np.sort(folds[(k + 1) % 5]); tr = np.sort(np.setdiff1d(lab, np.r_[te, va])); split = (tr, va, te)
    spl = np.full(len(genes), "unlabelled", dtype=object); spl[tr], spl[va], spl[te] = "train", "val", "test"
    pd.DataFrame({"transcript_id": genes, "symbol": [sym.get(t, "") for t in genes], "split": spl, "label": np.where(has, labels, np.nan)}).to_csv(O / "genes.csv", index=False)
    st0 = state0 if not P0FMT else torch.load(P0FMT.format(k=k), map_location="cpu", weights_only=False)
    if P0FMT: log(f"fold {k} phase 0", P0FMT.format(k=k))
    state1, ft = finetune_pseudobulk(st0, pseudobulk, labels, split, ppi, seq, pause, dev, seed=8)
    z, _ = encode_cells(state1, per_cell, fr, {"Embryo": pause}, ppi, seq, dev)
    base, binfo = gene_level_base(per_cell.to_numpy(), X.to_numpy(), rich, labels, tr, ppi)
    np.save(O / "prediction_nohead.npy", (base[None, :] + devn).astype(np.float32)); runs = []
    for s in SEEDS:
        set_all_seeds(s); _, pred, info = train_phase2_with_restart(z, base, devn, labels, split, rich, edge, seed=s, device=dev, lam=1.0)
        np.save(O / f"prediction_seed{s}.npy", pred.astype(np.float32)); runs.append(info)
    json.dump({"fold": k, "n_train": len(tr), "n_val": len(va), "n_test": len(te), "phase1": ft, "gene_base": binfo, "runs": runs}, open(O / "summary.json", "w"), indent=1, default=float)
    log(f"fold {k}: phase1 {ft}; phase2 " + "; ".join(f"s{r['seed']} val {r['best_val_r2']:.3f} test {r['test_r2_at_best_val']:.3f} bcv {r['between_cell_var_share']:.2f}" for r in runs))
log("done")
