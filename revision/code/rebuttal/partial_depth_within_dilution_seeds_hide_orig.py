"""[T18, 10 Nov (user): copy of partial_depth_within_dilution_seeds_hide.py for the current models: RECIPE_PPI=published (old unknown
PPI; edge-only now refers to this graph), RECIPE_PAUSE=original_mousekd. Nothing else changed.]
[T18, 4 Nov: copy of partial_depth_within_dilution_seeds.py; only HIDE is read from the environment (default 0.30).]
Figure R3, depth design defined WITHIN the dilution series, EDGE-ONLY variant (28 Oct; copy of partial_depth_within_dilution.py,
which is unchanged): only proteins with >= 1 STRING v2 PPI edge enter train / val / lost / random test; the edgeless proteins stay as
nodes of the graph but are never in the loss, early stopping, Ribo-seq calibration or metrics (split "no_edge" in pred_*.csv.gz).
Otherwise as below (copy of partial_depth_missingness.py, which is unchanged).
Lost at X ng = proteins of our HEK293T table whose gene IS detected at 500 ng but NOT at X ng (X = 100, 20, 4) in the DIA dilution
series PXD029738 (DIA-NN, precursor and protein-group q < 0.01), so cross-study detection differences do not enter the set.
Per seed, 30% of the lost set is withheld, the other 70% stay available for training; a random 8.33% of the remaining proteins is
also held out (Fig. 3 test split); the rest is split train:val = 75:16.7. Training as in Fig. 3, STRING v2 PPI.
Metrics (KD, NC) on the withheld lost proteins, the random test proteins and both together: R^2, Pearson, Spearman, cosine.
Per-protein predictions per depth and seed: pred_<depth>ng_seed<s>.csv.gz.
Baseline: Ribo-seq calibrated on the training proteins. Usage: partial_depth_within_dilution.py OUT_DIR"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import pearsonr, spearmanr

assert os.environ.get("RECIPE_PPI") == "published", os.environ.get("RECIPE_PPI")  # T18 10 Nov: current models (old unknown PPI)
assert os.environ.get("RECIPE_PAUSE") == "original_mousekd", os.environ.get("RECIPE_PAUSE")  # published pausing columns
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_reruns")  # B port of A's common (RECIPE_PAUSE support)
import common.recipe_bulk_core as core  # noqa: E402
from common.recipe_bulk_core import DATA_DIR, TRAIN_FRAC, VAL_FRAC, load_species, predict, train_model  # noqa: E402

PUB = Path("/scratch/luyingsu/recipe/from_A_rebuttal_final/recipe_revision_data/public_data_20261021/PXD029738")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); core.CACHE_DIR = OUT / "cache"
SEEDS, HIDE, RTEST, REF_NG, DEPTHS = [int(s) for s in os.environ.get("SEEDS", "0 1 8 12 48").split()], float(os.environ.get("HIDE", "0.30")), 0.0833, 500, (100, 20, 4)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("PPI", core.ppi_variant(), dev, flush=True)


def detected_genes(ng):
    r = pd.read_csv(PUB / f"DIANN_noirt_{ng}ng_fasta_report.tsv", sep="\t", usecols=["Genes", "Q.Value", "PG.Q.Value"])
    r = r[(r["Q.Value"] < 0.01) & (r["PG.Q.Value"] < 0.01)].dropna(subset=["Genes"])
    return {g for s in r["Genes"].astype(str) for g in s.split(";")}


def metrics(y, p):
    return {"n": int(len(y)), "r2": float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), "pearson": float(pearsonr(y, p)[0]),
            "spearman": float(spearmanr(y, p)[0]), "cosine": float(y @ p / (np.linalg.norm(y) * np.linalg.norm(p)))}


sd = load_species("human"); n = len(sd.df)
eg = pd.read_csv(DATA_DIR / "ENSP_GENE.csv").drop_duplicates("protein_id").set_index("protein_id")["gene_name"]
genes = sd.df["protein_x"].astype(str).str.split(".").str[0].map(eg); has_gene = genes.notna().to_numpy()
ei = sd.nc.edge_index.cpu().numpy(); ei = ei[:, ei[0] != ei[1]]
has_edge = np.bincount(ei.ravel(), minlength=n) > 0; with_edge = np.flatnonzero(has_edge)
at_ref = has_gene & has_edge & genes.isin(detected_genes(REF_NG)).to_numpy()
print(f"proteins: {n}, with a PPI edge: {has_edge.sum()}; with a gene and an edge: {(has_gene & has_edge).sum()}, "
      f"of these detected at {REF_NG} ng: {at_ref.sum()}", flush=True)
rows, sizes = [], {}
for ng in DEPTHS:
    lost = np.flatnonzero(at_ref & ~genes.isin(detected_genes(ng)).to_numpy())
    sizes[ng] = {"n_detected_at_500ng": int(at_ref.sum()), "n_lost": int(len(lost)), "n_withheld": int(round(HIDE * len(lost)))}
    for seed in SEEDS:
        t0 = time.time(); rng = np.random.default_rng(seed)
        hid = np.sort(rng.choice(lost, size=int(round(HIDE * len(lost))), replace=False))
        rest = rng.permutation(np.setdiff1d(with_edge, hid))
        n_rt = int(round(RTEST * len(with_edge)))
        rt, rest = np.sort(rest[:n_rt]), rest[n_rt:]
        n_val = int(round(len(rest) * VAL_FRAC / (TRAIN_FRAC + VAL_FRAC)))
        va, tr = np.sort(rest[:n_val]), np.sort(rest[n_val:])
        model, info = train_model(sd.nc, tr, va, seed=seed, device=dev, patience=sd.spec.patience)
        slope, icpt = np.polyfit(sd.nc.x.view(-1).cpu().numpy()[tr], sd.nc.y.view(-1).cpu().numpy()[tr], 1)
        sets = {"lost_hidden": hid, "random_test": rt, "all_test": np.sort(np.r_[hid, rt])}
        idx_all = np.arange(n)
        pred = pd.DataFrame({"transcript_id": sd.df["transcript_id"], "lost": np.isin(idx_all, lost),
                             "split": np.where(np.isin(idx_all, hid), "test", np.where(np.isin(idx_all, rt), "random_test", np.where(np.isin(idx_all, va), "val", np.where(has_edge, "train", "no_edge"))))})
        assert not (np.isin(np.r_[tr, va, hid, rt], with_edge, invert=True)).any()
        for cond, data in (("NC", sd.nc), ("KD", sd.kd)):
            y = data.y.view(-1).cpu().numpy().astype(float); x = data.x.view(-1).cpu().numpy().astype(float)
            pred[f"y_{cond}"] = y
            for m, v in {"RECIPE": predict(model, data, dev).astype(float), "Ribo-seq": slope * x + icpt}.items():
                pred[f"{m}_{cond}"] = v
                for s, idx in sets.items():
                    rows.append({"depth_ng": ng, "seed": seed, "cond": cond, "method": m, "set": s, "n_lost": len(lost),
                                 "n_lost_in_train": int(np.isin(lost, tr).sum()), "best_epoch": info.get("best_epoch"), **metrics(y[idx], v[idx])})
        pred.to_csv(OUT / f"pred_{ng}ng_seed{seed}.csv.gz", index=False)
        r = [x for x in rows if x["depth_ng"] == ng and x["seed"] == seed and x["cond"] == "KD" and x["set"] == "all_test"]
        print(ng, seed, f"lost={len(lost)} hidden={len(hid)} rtest={len(rt)}",
              {x["method"]: {k: round(x[k], 3) for k in ("r2", "pearson", "spearman", "cosine")} for x in r}, f"{time.time() - t0:.0f}s", flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT / "metrics_long.csv", index=False)
json.dump({"edge_only": True, "n_proteins": int(n), "n_with_edge": int(has_edge.sum()), "ref_ng": REF_NG, "depths": DEPTHS, "hide": HIDE, "random_test": RTEST, "seeds": SEEDS, "ppi": core.ppi_variant(),
           "sizes": sizes}, open(OUT / "config.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(df[df.cond == "KD"].groupby(["depth_ng", "set", "method"])[["n", "r2", "pearson", "spearman", "cosine"]].agg(["mean", "std"]).round(3).to_string())
