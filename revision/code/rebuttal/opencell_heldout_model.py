"""Figure R7 (revised): held-out-protein model trained and evaluated on a public HEK293 proteome only.
Label = OpenCell whole-cell HEK293 proteome (PXD029191, MaxQuant iBAQ, mean over 3 replicates, gene-name mapping, log2(x/median+1);
A's opencell_labels()). Input = our HEK293T Ribo-seq (rNC2), pausing and sequence features, STRING v2 PPI (all 7,132 nodes in the
graph). Only proteins with an OpenCell value are labelled; they are split 75 / 16.7 / 8.3% into train / val / test per seed (Fig. 3
protocol, best val R^2). Metrics on the OpenCell test proteins: R^2, Pearson, Spearman, cosine; baseline = Ribo-seq calibrated on the
training proteins. No in-house MS value is used for training, model selection or evaluation. Usage: opencell_heldout_model.py OUT_DIR"""
import os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import pearsonr, spearmanr

os.environ.setdefault("RECIPE_PPI", "string_v2")
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_reruns")  # B port of A's common (RECIPE_PAUSE support)
import common.recipe_bulk_core as core  # noqa: E402
from common.recipe_bulk_core import DATA_DIR, TRAIN_FRAC, VAL_FRAC, load_species, log2_median, predict, train_model  # noqa: E402

PUB = Path("/scratch/luyingsu/recipe/from_A_rebuttal_final/recipe_revision_data/public_data_20261021/PXD029191/proteinGroups.txt")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); core.CACHE_DIR = OUT / "cache"
SEEDS = [0, 1, 8, 12, 48]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("PPI", core.ppi_variant(), dev, flush=True)


def opencell_labels(df):  # = A's public_proteome_supervision.py
    pg = pd.read_csv(PUB, sep="\t", low_memory=False)
    for c in ("Reverse", "Potential contaminant", "Only identified by site"):
        pg = pg[pg[c] != "+"]
    pg = pg.dropna(subset=["Gene names"])
    pg["v"] = pg[["iBAQ HEK_1", "iBAQ HEK_2", "iBAQ HEK_3"]].replace(0, np.nan).mean(axis=1)
    pg["gene"] = pg["Gene names"].str.split(";").str[0]
    oc = pg.dropna(subset=["v"]).groupby("gene")["v"].max()
    eg = pd.read_csv(DATA_DIR / "ENSP_GENE.csv").drop_duplicates("protein_id").set_index("protein_id")["gene_name"]
    raw = df["protein_x"].astype(str).str.split(".").str[0].map(eg).map(oc).to_numpy(dtype=float)
    has = np.isfinite(raw); y = np.zeros(len(df), dtype=np.float32)
    y[has] = log2_median(raw[has].reshape(-1, 1)).ravel()
    return y, has


def metrics(y, p):
    return {"n": int(len(y)), "r2": float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), "pearson": float(pearsonr(y, p)[0]),
            "spearman": float(spearmanr(y, p)[0]), "cosine": float(y @ p / (np.linalg.norm(y) * np.linalg.norm(p)))}


sd = load_species("human"); y_oc, has = opencell_labels(sd.df); lab = np.flatnonzero(has)
print("OpenCell-labelled proteins", len(lab), "of", len(sd.df), flush=True)
g = sd.nc.clone(); g.y = torch.tensor(y_oc).view(-1, 1)
x = g.x.view(-1).cpu().numpy().astype(float)
rows, preds = [], {}
for seed in SEEDS:
    t0 = time.time(); perm = np.random.default_rng(seed).permutation(lab)
    n_tr, n_va = int(round(TRAIN_FRAC * len(lab))), int(round(VAL_FRAC * len(lab)))
    tr, va, te = np.sort(perm[:n_tr]), np.sort(perm[n_tr:n_tr + n_va]), np.sort(perm[n_tr + n_va:])
    model, info = train_model(g, tr, va, seed=seed, device=dev, patience=sd.spec.patience)
    p = predict(model, g, dev).astype(float)
    slope, icpt = np.polyfit(x[tr], y_oc[tr], 1)
    for m, v in {"RECIPE": p, "Ribo-seq": slope * x + icpt}.items():
        rows.append({"seed": seed, "method": m, "n_train": len(tr), "n_val": len(va), "best_epoch": info.get("best_epoch"), **metrics(y_oc[te].astype(float), v[te])})
    preds[seed] = pd.DataFrame({"transcript_id": sd.df["transcript_id"], "opencell": np.where(has, y_oc, np.nan), "recipe": p, "ribo_cal": slope * x + icpt,
                                "split": np.select([np.isin(np.arange(len(x)), tr), np.isin(np.arange(len(x)), va), np.isin(np.arange(len(x)), te)],
                                                   ["train", "val", "test"], "unlabelled")})
    preds[seed].to_csv(OUT / f"pred_seed{seed}.csv.gz", index=False)
    print(seed, {r["method"]: {k: round(r[k], 3) for k in ("n", "r2", "pearson", "spearman", "cosine")} for r in rows[-2:]}, f"{time.time() - t0:.0f}s", flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT / "metrics_long.csv", index=False)
print(df.groupby("method")[["n", "r2", "pearson", "spearman", "cosine"]].agg(["mean", "std"]).round(3).to_string())
