"""7 Dec (user: tissue validation, download and run). RECIPE single-cell module (GitHub package v2 functions, unchanged) applied to
RIBOmap mouse-brain single-cell translatomes (Zeng et al. 2023 Science; Zenodo 8041114), trained ONLY on the whole-brain bulk proteome
(Sharma et al. 2015 Nat Neurosci, PXD001250 'Brain SingleShot Q' LFQ, 4 replicates). The acutely isolated cell-type proteomes of the same
MaxQuant search (Brain Astrocytes / Microglia / Neurons / Oligodendrocytes) are NOT used here; they are the external truth for
brain_ribomap_eval.py.
Mouse RECIPE resources (no cross-species mapping): gene universe = data/bulk/mouse_reference.csv (ENSMUST / ENSMUSP), mouse sequence
embeddings and PPI (unknown task), phase-0 = models/bulk/mouse_unknown_seed1.pth; restricted to genes measured by RIBOmap
(RIBOmap symbol -> Ensembl gene -> universe transcript, Ensembl BioMart). Pausing input: the mouse bulk high-pause counts
(High_Pause_Countsc18nc; no footprints in RIBOmap), same vector for every cell.
Cells: RIBOmap rep1, level_1 != Mix, proportional random sample of N_CELLS (default 8000, seed 0); one condition ('Brain').
Labelled genes (RIBOmap-measured and whole-brain proteome, >= 2 of 4 valid LFQ): random 70 / 15 / 15 train / val / test (SPLIT_SEED).
label = log2(LFQ / median + 1). Phase 1 (pseudo-bulk fine-tune), encoding, cell graph (k 3, 50 PCs), gene-level base, deviation (lambda 1),
phase 2 for PHASE2_SEEDS - exactly as recipe.single_cell_v2_workflow.
Outputs (OUT_DIR): genes.csv (transcript, protein, symbol, split, label), cells.csv, prediction_seed<s>.npy (cells x genes, float32,
log2(protein / median + 1)), raw_counts.npy (genes x cells), summary.json.
Usage (env SPLIT_SEED, N_CELLS, PHASE2_SEEDS): brain_ribomap_recipe.py OUT_DIR"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, torch
R = Path("/lustre10/scratch/luyingsu/recipe"); sys.path.insert(0, os.environ.get("RECIPE_SRC", str(R / "github_RECIPE_r3/RECIPE/src")))  # 8 Dec: RECIPE_SRC=github_RECIPE_r4 (head_mode gene default)
from recipe.single_cell_v2 import (encode_cells, finetune_pseudobulk, gene_level_base, libsize_log_median_input, set_all_seeds,  # noqa: E402
                                   smoothed_deviation, strip_version, train_phase2_with_restart, within_condition_cell_graph)

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
SPLIT_SEED = int(os.environ.get("SPLIT_SEED", 0)); N_CELLS = int(os.environ.get("N_CELLS", 8000))
SEEDS = [int(s) for s in os.environ.get("PHASE2_SEEDS", "15 0 8").split()]
TV = R / "public/tissue_validation"; MD = R / "RECIPE/data"; dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)  # noqa: E731

# ---- mouse universe and id maps -------------------------------------------------------------------------------------------------------
ref = pd.read_csv(MD / "bulk/mouse_reference.csv"); ref["tx"] = strip_version(ref.transcript_id); ref["prot"] = strip_version(ref.protein_id_x)
bm = pd.read_csv(TV / "orthologs/mouse_gene_tx_ensp_uniprot.tsv", sep="\t", dtype=str)
bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]; bm_u = bm[bm.tx.isin(set(ref.tx))]
tx2sym = bm_u.drop_duplicates("tx").set_index("tx").symbol
# ---- RIBOmap ----------------------------------------------------------------------------------------------------------------------------
meta = pd.read_csv(TV / "ribomap/tissue_metadata.csv", skiprows=[1]).set_index("NAME")
cand = meta[(meta.protocol == "RIBOmap") & (meta.replicate == os.environ.get("REPLICATE", "rep1")) & (meta.level_1 != "Mix")]  # 9 Dec: env REPLICATE (rep2 = the replicate with author region labels)
CELL_TYPE = os.environ.get("CELL_TYPE")  # 9 Dec: restrict to the cells of one type (own-type design: label = that type's isolated proteome)
if CELL_TYPE:
    _NEUR = {"Telencephalon projecting neurons", "Telencephalon interneurons", "Di/Mesencephalon neurons"}
    _typ = lambda l2: l2 if l2 in ("Astrocyte", "Microglia", "Oligodendrocyte") else ("Neuron" if (l2 in _NEUR or str(l2).startswith("Cholinergic")) else None)  # noqa: E731
    cand = cand[cand.level_2.map(_typ) == CELL_TYPE]
rng = np.random.default_rng(0); cells = np.sort(rng.choice(cand.index.to_numpy(), size=min(N_CELLS, len(cand)), replace=False))
def load_npz(f, keep_cells):  # sparse cache from ribomap_to_npz.py (the 119k-column CSV is too slow to parse with pandas)
    z_ = np.load(f, allow_pickle=False); M_ = sp.csr_matrix((z_["data"], z_["indices"], z_["indptr"]), shape=tuple(z_["shape"]))
    ci = pd.Index(z_["cells"]).get_indexer(keep_cells); assert (ci >= 0).all()
    return pd.DataFrame(M_[:, ci].toarray(), index=z_["genes"], columns=keep_cells)
X = load_npz(TV / "ribomap/ribomap_raw.npz", cells); log("RIBOmap", X.shape, "cells by level_2:", meta.loc[cells, "level_2"].value_counts().to_dict())
sym2tx = {}
for s, t in zip(bm_u.symbol, bm_u.tx): sym2tx.setdefault(s, t)
X = X[X.index.isin(sym2tx.keys())]; X.index = [sym2tx[s] for s in X.index]; X = X.groupby(level=0).sum()
gidx = np.where(ref.tx.isin(X.index))[0]; genes = ref.tx.to_numpy()[gidx]; X = X.reindex(genes)
log(f"universe {len(ref)}, RIBOmap genes mapped {len(genes)}")
# ---- whole-brain proteome label (Sharma 2015) ------------------------------------------------------------------------------------------
pg = pd.read_csv(TV / "sharma2015/singleshot/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+") & (pg.get("Only identified by site") != "+")]
up2prot = bm_u.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot").prot; prot2tx = dict(zip(ref.prot, ref.tx))
def pg_tx(row):
    for a in str(row["Majority protein IDs"]).split(";"):
        p = up2prot.get(a.split("-")[0])
        if p in prot2tx: return prot2tx[p]
    g = str(row["Gene names"]).split(";")[0]
    return sym2tx.get(g)
pg["tx"] = pg.apply(pg_tx, axis=1); pg = pg.dropna(subset=["tx"])
LABEL = os.environ.get("LABEL", "wholebrain")  # 8 Dec: wholebrain (default) | iso_mean | loo_<CellType> (mean of the OTHER 3 isolated types)
ISO = {"Astrocyte": "Brain Astrocytes", "Microglia": "Brain Microglia", "Neuron": "Brain Neurons", "Oligodendrocyte": "Brain Oligodendrocytes"}
if LABEL == "wholebrain":
    BR = [f"LFQ intensity Brain SingleShot Q {i}" for i in (1, 2, 3, 4)]; L = pg[BR].replace(0, np.nan)
    pg["brain_lfq"] = L.mean(1).where(L.notna().sum(1) >= 2)
else:  # geometric mean over the label cell types of the per-type mean LFQ (>= 2 of 3 replicates); every label type required
    assert LABEL == "iso_mean" or (LABEL[:4] in ("loo_", "iso_") and LABEL[4:] in ISO), LABEL
    per = []
    for t_ in [t for t in ISO if LABEL == "iso_mean" or (LABEL.startswith("loo_") and t != LABEL[4:]) or (LABEL.startswith("iso_") and t == LABEL[4:])]:
        Lt = pg[[f"LFQ intensity {ISO[t_]} {i}" for i in (1, 2, 3)]].replace(0, np.nan); per.append(Lt.mean(1).where(Lt.notna().sum(1) >= 2))
    P_ = pd.concat(per, axis=1); pg["brain_lfq"] = np.exp2(np.log2(P_).mean(1).where(P_.notna().all(1)))
log("label source", LABEL)
pg = pg.sort_values("brain_lfq", ascending=False).drop_duplicates("tx")
lfq = pg.set_index("tx").brain_lfq.reindex(genes)
has = lfq.notna().to_numpy(); med = float(np.nanmedian(lfq)); labels = np.where(has, np.log2(lfq.fillna(0).to_numpy() / med + 1), 0.0)
lab = np.where(has)[0]; r2 = np.random.default_rng(SPLIT_SEED).permutation(lab); n1, n2 = int(0.7 * len(lab)), int(0.85 * len(lab))
split = (np.sort(r2[:n1]), np.sort(r2[n1:n2]), np.sort(r2[n2:]))
if os.environ.get("SPLIT_FROM"):  # 8 Dec: reuse the gene split of another run (test genes of the phase-0 leakage guard); newly labelled genes -> train
    old = pd.read_csv(os.environ["SPLIT_FROM"]).set_index("transcript_id").split.reindex(genes).to_numpy()
    split = (np.where(has & (old != "val") & (old != "test"))[0], np.where(has & (old == "val"))[0], np.where(has & (old == "test"))[0]); log("split from", os.environ["SPLIT_FROM"])
sp_lab = np.full(len(genes), "unlabelled", dtype=object)
for k, ids in zip(("train", "val", "test"), split): sp_lab[ids] = k
log(f"labelled genes {len(lab)} (train {len(split[0])}, val {len(split[1])}, test {len(split[2])})")
pd.DataFrame({"transcript_id": genes, "protein_id": ref.prot.to_numpy()[gidx], "symbol": [tx2sym.get(t, "") for t in genes], "split": sp_lab,
              "label": np.where(has, labels, np.nan)}).to_csv(OUT / "genes.csv", index=False)
pd.DataFrame({"cell": cells, "level_1": meta.loc[cells, "level_1"].to_numpy(), "level_2": meta.loc[cells, "level_2"].to_numpy(),
              "level_3": meta.loc[cells, "level_3"].to_numpy()}).to_csv(OUT / "cells.csv", index=False)
np.save(OUT / "raw_counts.npy", X.fillna(0).to_numpy(np.float32))
# ---- RECIPE single-cell module ----------------------------------------------------------------------------------------------------------
fr = np.array(["Brain"] * len(cells)); rich = np.ones(len(cells), bool)
per_cell, pseudobulk, scale = libsize_log_median_input(X, rich, has)
pause = ref.High_Pause_Countsc18nc.fillna(0).to_numpy(np.float32)[gidx]
if os.environ.get("PAUSE_NPY"): pause = np.load(os.environ["PAUSE_NPY"]).astype(np.float32)[gidx]; log("pause from", os.environ["PAUSE_NPY"])  # 7 Dec: same-tissue pausing
if os.environ.get("PAUSE_ZERO") == "1": pause = np.zeros_like(pause); log("PAUSE_ZERO: pausing feature set to 0 for every gene (ablation)")  # 8 Dec: no-pausing control
P = pd.read_csv(MD / "networks/mouse_ppi_unknown.csv").to_numpy(np.float32); assert P.shape == (len(ref), len(ref))
ppi = sp.coo_matrix(P[np.ix_(gidx, gidx)]); del P
seq = np.load(MD / "bulk/mouse_sequence_unknown.npy", mmap_mode="r")[gidx].astype(np.float32); assert seq.shape[0] == len(ref.tx[gidx])
PHASE0 = os.environ.get("PHASE0_CKPT", str(R / "RECIPE/models/bulk/mouse_unknown_seed1.pth")); log("phase 0", PHASE0)  # 7 Dec: same-tissue phase 0 option
state0 = torch.load(PHASE0, map_location="cpu", weights_only=False)
state0 = state0 if isinstance(state0, dict) else state0.state_dict()
state1, ft = finetune_pseudobulk(state0, pseudobulk, labels, split, ppi, seq, pause, dev, seed=8); log("phase 1", ft)
z, _ = encode_cells(state1, per_cell, fr, {"Brain": pause}, ppi, seq, dev); log("encoded", z.shape)
cbg = per_cell.T.to_numpy(np.float32); edge = within_condition_cell_graph(cbg, fr, n_neighbors=3, n_pcs=50, seed=42)
devn = (smoothed_deviation(cbg, edge, rich) if os.environ.get("DEV_SMOOTH", "knn") == "knn" else (cbg - cbg[rich].mean(0, keepdims=True)).astype(np.float32)); print("RECIPE_SRC", sys.path[0], "| DEV_SMOOTH", os.environ.get("DEV_SMOOTH", "knn"), flush=True); base, binfo = gene_level_base(per_cell.to_numpy(), X.fillna(0).to_numpy(), rich, labels, split[0], ppi)
np.save(OUT / "prediction_nohead.npy", np.maximum(base[None, :] + devn, 0).astype(np.float32))  # 9 Dec: non-negative  # 7 Dec variant: gene-level base + lambda(1) * deviation, no cell-graph head
runs = []
for s in SEEDS:
    set_all_seeds(s); _, pred, info = train_phase2_with_restart(z, base, devn, labels, split, rich, edge, seed=s, device=dev, lam=1.0)
    np.save(OUT / f"prediction_seed{s}.npy", pred.astype(np.float32)); runs.append(info); log("phase 2", info)
json.dump({"n_cells": len(cells), "n_genes": len(genes), "n_labelled": int(has.sum()), "split_seed": SPLIT_SEED, "input_scale": scale,
           "phase1": ft, "gene_base": binfo, "runs": runs, "edges": int(edge.shape[1])}, open(OUT / "summary.json", "w"), indent=1, default=float)
log("done")
