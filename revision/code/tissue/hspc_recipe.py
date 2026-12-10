"""7 Dec (user: external validation B primary = hematopoiesis; criteria file deliverables_round2/external_truth_selection_criteria_20261207.md).
RECIPE single-cell module (GitHub package v2 functions, unchanged; same design as sperm_recipe.py / embryo_riboitp_recipe.py) on ultra-low-input
Ribo-seq of sorted mouse bone-marrow populations (Wang H et al. 2025 Nat Cell Biol, GSE267887; 160 cells per library; LT-HSC, MPP, CLP, CMP,
GMP, MEP x 4 replicates; each library = one 'cell'). Input = the authors' gene-level RPF counts (GEO; replicates 1-2 csv, 3-4 featureCounts on
rmDup BAMs) -> universe transcript of the gene (env INPUT=authors; INPUT=userpipe for our re-processing, not yet available).
Label = abundance pooled over all adult runs of the independent proteome of the same sorted populations (Zaro et al. 2020 eLife, supplementary
file 1 'Table 1 Individual Runs'; mean of non-zero values). Per-state values (truth) only in hspc_eval.py.
Mouse RECIPE resources as the other mouse runs. 5-fold CV over labelled genes (fixed permutation seed 0; fold k test, k+1 val).
Usage (env PHASE2_SEEDS, INPUT): hspc_recipe.py OUT_DIR"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, torch
R = Path("/lustre10/scratch/luyingsu/recipe"); sys.path.insert(0, os.environ.get("RECIPE_SRC", str(R / "github_RECIPE_r3/RECIPE/src")))  # 8 Dec: RECIPE_SRC=github_RECIPE_r4 (head_mode gene default)
from recipe.single_cell_v2 import (encode_cells, finetune_pseudobulk, gene_level_base, libsize_log_median_input, set_all_seeds,  # noqa: E402
                                   smoothed_deviation, strip_version, train_phase2_with_restart, within_condition_cell_graph)
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); SEEDS = [int(s) for s in os.environ.get("PHASE2_SEEDS", "15 0 8").split()]
TV = R / "public/tissue_validation"; MD = R / "RECIPE/data"; PUB = R / "public/hspc_wang2025"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)  # noqa: E731

ref = pd.read_csv(MD / "bulk/mouse_reference.csv"); ref["tx"] = strip_version(ref.transcript_id); ref["prot"] = strip_version(ref.protein_id_x)
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
# Ribo-seq: authors' gene-level counts (GEO GSE267887)
ST = ["LT.HSC", "MPP", "CLP", "CMP", "GMP", "MEP"]; CD = R / "public/hspc_wang2025/geo/counts"
g2tx = bm[bm.tx.isin(set(ref.tx))].drop_duplicates("gene").set_index("gene").tx; cols, stage = {}, []
import glob as _g
for f in sorted(_g.glob(str(CD / "GSM*_RPF_counts.*.gz"))):
    nm = Path(f).name.split("_", 1)[1].replace("_RPF_counts.csv.gz", "").replace("_RPF_counts.txt.gz", ""); st_, rep = nm.rsplit("_", 1)
    if st_ not in ST: continue
    if f.endswith(".csv.gz"): t = pd.read_csv(f); t = t.set_index("Ensembl.Gene.ID")["counts"]
    else: t = pd.read_csv(f, sep="\t", comment="#"); t = t.set_index("Geneid")[t.columns[-1]]
    t = t.groupby(level=0).sum(); cols[f"{st_}_{rep}"] = t; stage.append(st_)
G = pd.DataFrame(cols).fillna(0); G = G[G.index.isin(g2tx.index)]; G.index = g2tx[G.index].to_numpy(); G = G.groupby(level=0).sum()
X = G.reindex(ref.tx).fillna(0); stage = np.array(stage)
if os.environ.get("INPUT", "authors") == "userpipe":  # our re-processing (read 1, userpipe part A/B, no dedup): transcript-level CDS counts
    gs = dict(l.split() for l in open(PUB / "meta/gsm_state.txt")); er = pd.read_csv(PUB / "meta/ena_runs.tsv", sep="\t"); X = pd.DataFrame(index=ref.tx); stage = []
    for _, r in er.iterrows():
        fc = pd.read_csv(PUB / f"processed_userpipe/{r.run_accession}/nodedup/fc_s1.txt", sep="\t", comment="#"); fc["tx"] = strip_version(fc.Geneid)
        X[gs[r.sample_alias]] = fc.groupby("tx")[fc.columns[6]].max().reindex(ref.tx).fillna(0).to_numpy(); stage.append(gs[r.sample_alias].rsplit("_", 1)[0])
    stage = np.array(stage); log("input: userpipe re-processing")
keep = X.sum(1).to_numpy() > 0; gidx = np.where(keep)[0]; genes = ref.tx.to_numpy()[gidx]; X = X.iloc[gidx]; X.index = genes
log(f"Ribo libraries {X.shape[1]} {pd.Series(stage).value_counts().to_dict()}, universe genes with reads {len(genes)} / {len(ref)}; total counts per library {X.sum(0).astype(int).to_dict()}")
pd.DataFrame({"cell": X.columns, "stage": stage}).to_csv(OUT / "cells.csv", index=False); np.save(OUT / "raw_counts.npy", X.to_numpy(np.float32))
# label: Zaro 2020 adult runs pooled (mean of non-zero values)
Z = pd.read_excel(TV / "zaro2020_hspc_elife/elife-62210-supp1-v1.xlsx", sheet_name="Table 1 Individual Runs")
Z = Z[Z.iloc[:, 0].map(lambda v: isinstance(v, str))].set_index(Z.columns[0]); Z = Z[[c for c in Z.columns if not str(c).startswith("Old")]]
sym2tx = {}
for s_, t_ in zip(bm[bm.tx.isin(set(ref.tx))].symbol, bm[bm.tx.isin(set(ref.tx))].tx): sym2tx.setdefault(s_, t_)
Z = Z[Z.index.isin(sym2tx.keys())]; Z.index = [sym2tx[x] for x in Z.index]; Z = Z[~Z.index.duplicated()]
inten = Z.apply(pd.to_numeric, errors="coerce").replace(0, np.nan).mean(1).reindex(genes); has = inten.notna().to_numpy(); med = float(np.nanmedian(inten))
labels = np.where(has, np.log2(inten.fillna(0).to_numpy() / med + 1), 0.0); lab = np.where(has)[0]; log(f"labelled genes {len(lab)}"); assert len(lab) > 100
fr = np.array(["HSPC"] * X.shape[1]); rich = np.ones(X.shape[1], bool)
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
    z, _ = encode_cells(state1, per_cell, fr, {"HSPC": pause}, ppi, seq, dev)
    base, binfo = gene_level_base(per_cell.to_numpy(), X.to_numpy(), rich, labels, tr, ppi)
    np.save(O / "prediction_nohead.npy", (base[None, :] + devn).astype(np.float32)); res = []
    for s in SEEDS:
        set_all_seeds(s); _, pred, info = train_phase2_with_restart(z, base, devn, labels, split, rich, edge, seed=s, device=dev, lam=1.0)
        np.save(O / f"prediction_seed{s}.npy", pred.astype(np.float32)); res.append(info)
    json.dump({"fold": k, "n_train": len(tr), "n_val": len(va), "n_test": len(te), "phase1": ft, "gene_base": binfo, "runs": res}, open(O / "summary.json", "w"), indent=1, default=float)
    log(f"fold {k}: phase1 {ft}; phase2 " + "; ".join(f"s{r['seed']} val {r['best_val_r2']:.3f} test {r['test_r2_at_best_val']:.3f} bcv {r['between_cell_var_share']:.2f}" for r in res))
log("done")
