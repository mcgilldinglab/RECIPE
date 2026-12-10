"""10 Dec 2026 (user: RECIPE predictions on mouse-tissue scRibo-seq). Same design as hspc_recipe.py (RECIPE single-cell module, 5-fold CV over
labelled genes, fixed permutation seed 0; fold k test, k+1 val; phase-2 seeds 15 0 8), on dissociated single-cell Ribo-seq of mouse tissue:
  DATASET=epidermis : in vivo epidermis scRibo-seq (Sendoel lab, Mol Cell 2026, GEO GSE280255), young + old plates (the 'nuclease' and 'sca'
                      method plates excluded); gene symbols -> universe transcript. Label = epidermal-split proteome PXD012220 P47 (MaxQuant
                      LFQ, mean of 3 replicates with >= 2 valid; the adult age closest to the 8-week young mice; pre-specified).
  DATASET=ee        : primary mouse enteroendocrine cells (VanInsberghe et al. 2021 Nature, GEO GSE162060 EE_RPFcounts, 350 cells, proximal /
                      medial / distal). Label = whole-intestine proteome PXD047296 (ten-organ aging atlas, DIA-NN precursor matrix; per sample
                      sum of proteotypic precursors per gene, mean of log2 over samples with >= 50% valid). The label is tissue-level, NOT
                      enteroendocrine-specific (EE cells are ~1% of the epithelium).
Cells with < MIN_COUNTS (default 500) counts dropped. Label scale log2(x / median + 1). One condition per dataset; stage column = age group
(epidermis) or intestinal segment (ee), used only in the evaluation. Usage (env DATASET, PHASE2_SEEDS, MIN_COUNTS, RECIPE_SRC): OUT_DIR"""
import glob, json, os, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, torch
R = Path("/lustre10/scratch/luyingsu/recipe"); sys.path.insert(0, os.environ.get("RECIPE_SRC", str(R / "github_RECIPE_r4/RECIPE/src")))
from recipe.single_cell_v2 import (encode_cells, finetune_pseudobulk, gene_level_base, libsize_log_median_input, set_all_seeds,  # noqa: E402
                                   smoothed_deviation, strip_version, train_phase2_with_restart, within_condition_cell_graph)
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); SEEDS = [int(s) for s in os.environ.get("PHASE2_SEEDS", "15 0 8").split()]
DS = os.environ.get("DATASET", "epidermis"); MINC = int(os.environ.get("MIN_COUNTS", 500))
TV = R / "public/tissue_validation"; MD = R / "RECIPE/data"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)  # noqa: E731
ref = pd.read_csv(MD / "bulk/mouse_reference.csv"); ref["tx"] = strip_version(ref.transcript_id)
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
bu = bm[bm.tx.isin(set(ref.tx))]; sym2tx, g2tx = {}, {}
for s_, g_, t_ in zip(bu.symbol, bu.gene, bu.tx): sym2tx.setdefault(s_, t_); g2tx.setdefault(g_, t_)

if DS == "epidermis":
    parts, stage = [], []
    for f in sorted(glob.glob(str(TV / "dure_gse280255/counts/GSM*_counts.csv.gz"))):
        nm = re.sub(r"^GSM\d+_|_counts\.csv\.gz$", "", Path(f).name)
        if not nm.startswith(("young", "old")): continue
        t = pd.read_csv(f, index_col=0); t.columns = [f"{nm}_{c}" for c in t.columns]; parts.append(t); stage += ["young" if nm.startswith("young") else "old"] * t.shape[1]
    M = pd.concat(parts, axis=1).fillna(0); stage = np.array(stage); M = M[M.index.isin(sym2tx.keys())]; M.index = [sym2tx[s] for s in M.index]
    pg = pd.read_csv(TV / "pxd012220_epidermis/proteinGroups.txt", sep="\t", low_memory=False)
    for c in ("Reverse", "Potential contaminant", "Only identified by site"):
        if c in pg: pg = pg[pg[c] != "+"]
    pg = pg[pg["Gene names"].notna()]; L = np.log2(pg[[f"LFQ intensity P47_{i}" for i in (1, 2, 3)]].replace(0, np.nan))
    lab_s = pd.Series(np.exp2(L.mean(1).where(L.notna().sum(1) >= 2)).to_numpy(), index=pg["Gene names"].map(lambda s: str(s).split(";")[0]).to_numpy())
else:
    M = pd.read_csv(TV / "gse162060_ee_scribo/GSE162060_EE_RPFcounts.csv.gz", index_col=0)
    meta = pd.read_csv(TV / "gse162060_ee_scribo/GSE162060_EE_metadata.csv.gz", index_col=0); stage = meta.reindex(M.columns).sort_population.astype(str).to_numpy()
    gid = M.index.str.split(".").str[0]; M = M[gid.isin(g2tx.keys())]; M.index = [g2tx[g] for g in M.index.str.split(".").str[0]]
    pr = pd.read_csv(TV / "pxd047296_intestine/IntestineDIANNreport.pr_matrix.tsv", sep="\t", low_memory=False)
    pr = pr[(pr.Proteotypic == 1) & pr.Genes.notna() & ~pr.Genes.astype(str).str.contains(";")]; sc = [c for c in pr.columns if c.endswith(".mzML")]
    Gq = pr.groupby("Genes")[sc].sum(min_count=1); L = np.log2(Gq.replace(0, np.nan))
    lab_s = pd.Series(np.exp2(L.mean(1).where(L.notna().mean(1) >= 0.5)).to_numpy(), index=Gq.index)
M = M.groupby(level=0).sum(); tot = M.sum(0).to_numpy(); ok = tot >= MINC; M = M.loc[:, ok]; stage = stage[ok]
X = M.reindex(ref.tx).fillna(0); keep = X.sum(1).to_numpy() > 0; gidx = np.where(keep)[0]; genes = ref.tx.to_numpy()[gidx]; X = X.iloc[gidx]; X.index = genes
log(f"{DS}: cells {X.shape[1]} (>= {MINC} counts; dropped {int((~ok).sum())}) {pd.Series(stage).value_counts().to_dict()}, genes with reads {len(genes)}, median counts/cell {np.median(X.sum(0)):.0f}")
pd.DataFrame({"cell": X.columns, "stage": stage}).to_csv(OUT / "cells.csv", index=False); np.save(OUT / "raw_counts.npy", X.to_numpy(np.float32))
lab_s = lab_s.dropna(); lab_s = lab_s[lab_s.index.isin(sym2tx.keys())]; lab_s.index = [sym2tx[s] for s in lab_s.index]; lab_s = lab_s.groupby(level=0).max()
inten = lab_s.reindex(genes); has = inten.notna().to_numpy(); med = float(np.nanmedian(inten))
labels = np.where(has, np.log2(inten.fillna(0).to_numpy() / med + 1), 0.0); lab = np.where(has)[0]; log(f"labelled genes {len(lab)}"); assert len(lab) > 100
fr = np.array([DS] * X.shape[1]); rich = np.ones(X.shape[1], bool)
per_cell, pseudobulk, scale = libsize_log_median_input(X, rich, has)
pause = ref.High_Pause_Countsc18nc.fillna(0).to_numpy(np.float32)[gidx]
P = pd.read_csv(MD / "networks/mouse_ppi_unknown.csv").to_numpy(np.float32); ppi = sp.coo_matrix(P[np.ix_(gidx, gidx)]); del P
seq = np.load(MD / "bulk/mouse_sequence_unknown.npy", mmap_mode="r")[gidx].astype(np.float32)
PHASE0 = os.environ.get("PHASE0_CKPT", str(R / "RECIPE/models/bulk/mouse_unknown_seed1.pth")); log("phase 0", PHASE0, "| RECIPE_SRC", sys.path[0])
state0 = torch.load(PHASE0, map_location="cpu", weights_only=False); state0 = state0 if isinstance(state0, dict) else state0.state_dict()
cbg = per_cell.T.to_numpy(np.float32); edge = within_condition_cell_graph(cbg, fr, n_neighbors=3, n_pcs=min(50, X.shape[1] - 1), seed=42)
devn = smoothed_deviation(cbg, edge, rich)
perm = np.random.default_rng(0).permutation(lab); folds = np.array_split(perm, 5); sym = bm.drop_duplicates("tx").set_index("tx").symbol
for k in range(5):
    O = OUT / f"fold{k}"; O.mkdir(exist_ok=True)
    te, va = np.sort(folds[k]), np.sort(folds[(k + 1) % 5]); tr = np.sort(np.setdiff1d(lab, np.r_[te, va])); split = (tr, va, te)
    spl = np.full(len(genes), "unlabelled", dtype=object); spl[tr], spl[va], spl[te] = "train", "val", "test"
    pd.DataFrame({"transcript_id": genes, "symbol": [sym.get(t, "") for t in genes], "split": spl, "label": np.where(has, labels, np.nan)}).to_csv(O / "genes.csv", index=False)
    state1, ft = finetune_pseudobulk(state0, pseudobulk, labels, split, ppi, seq, pause, dev, seed=8)
    z, _ = encode_cells(state1, per_cell, fr, {DS: pause}, ppi, seq, dev)
    base, binfo = gene_level_base(per_cell.to_numpy(), X.to_numpy(), rich, labels, tr, ppi)
    np.save(O / "prediction_nohead.npy", np.maximum(base[None, :] + devn, 0).astype(np.float32)); res = []
    for s in SEEDS:
        set_all_seeds(s); _, pred, info = train_phase2_with_restart(z, base, devn, labels, split, rich, edge, seed=s, device=dev, lam=1.0)
        np.save(O / f"prediction_seed{s}.npy", pred.astype(np.float32)); res.append(info)
    json.dump({"fold": k, "n_train": len(tr), "n_val": len(va), "n_test": len(te), "phase1": ft, "gene_base": binfo, "runs": res}, open(O / "summary.json", "w"), indent=1, default=float)
    log(f"fold {k}: phase1 {ft}; phase2 " + "; ".join(f"s{r['seed']} val {r['best_val_r2']:.3f} test {r['test_r2_at_best_val']:.3f}" for r in res))
log("done")
