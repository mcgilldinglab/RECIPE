"""[18 Dec (user, S10 retry): copy of partial_depth_within_dilution_allmissing_orig.py (unchanged). Train on EVERY protein of our
HEK293T table that is not lost at X ng (POOL=nonlost forced, incl. proteins not detected at 500 ng), predict ONLY the lost proteins:
no random test set (RTEST = 0); validation (early stopping only) = VAL_FRAC (16.7%) of the non-lost pool, training = the other 83.3%.
Metrics only on the withheld lost proteins (set "lost_hidden"). Everything else as below.]
[16 Dec (user: is the S10 design reasonable?): copy for the current models: RECIPE_PPI=published (original network),
RECIPE_PAUSE=original_mousekd; SEEDS and DEPTHS from the environment (defaults: the 20 S10 seeds, 100 20 4). Nothing else changed.]
T10 (R1C2, 28 Oct): depth design within the dilution series with ALL lost proteins withheld (copy of
partial_depth_within_dilution.py, which is unchanged). Lost at X ng = proteins of our HEK293T table whose gene IS detected at 500 ng
but NOT at X ng (X = 100, 20, 4) in the DIA dilution series PXD029738 (DIA-NN, precursor and protein-group q < 0.01). Every lost protein
is withheld (HIDE = 1.0); the random 8.33% test split and the train:val = 75:16.7 split are drawn from the proteins still detected at
X ng (gene detected at X ng), so training, early stopping and the Ribo-seq calibration use only proteins measured at that depth.
Proteins that are neither (no gene, or not detected at 500 ng nor at X ng) stay as graph nodes but are never in the loss or the
metrics (split "unused"). Training as in Fig. 3, STRING v2 PPI. Per-protein predictions: pred_<depth>ng_seed<s>.csv.gz.
Options (environment; defaults = the brief):
  EDGE_ONLY=1      lost / train / val / random test restricted to proteins with >= 1 PPI edge (as the T3 edge-only variant)
  REF_SCALE=c      normalisation log2(v / (c * median) + 1) for Ribo-seq input and MS target (c = 1: Fig. 3 / core.log2_median)
  MS_MEDIAN=detected  MS median taken over the proteins detected at X ng only (default: over all proteins, as core)
  POOL=nonlost     train / val / random test drawn from every eligible protein that is not lost (incl. the proteins not detected at
                   500 ng); default POOL=detected = only proteins whose gene is detected at X ng
Usage: partial_depth_within_dilution_allmissing.py OUT_DIR"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import pearsonr, spearmanr

assert os.environ.get("RECIPE_PPI") == "published", os.environ.get("RECIPE_PPI")
assert os.environ.get("RECIPE_PAUSE") == "original_mousekd", os.environ.get("RECIPE_PAUSE")
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_reruns")  # B port of A's common (RECIPE_PAUSE support)
import common.recipe_bulk_core as core  # noqa: E402
from common.recipe_bulk_core import DATA_DIR, TRAIN_FRAC, VAL_FRAC, load_species, predict, train_model  # noqa: E402

PUB = Path("/scratch/luyingsu/recipe/from_A_rebuttal_final/recipe_revision_data/public_data_20261021/PXD029738")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False); core.CACHE_DIR = OUT / "cache"
SEEDS = [int(v) for v in os.environ.get("SEEDS", "0 1 8 12 48 2 3 4 5 6 7 9 10 11 13 14 15 16 17 18").split()]
DEPTHS = tuple(int(v) for v in os.environ.get("DEPTHS", "100 20 4").split())
HIDE, RTEST, REF_NG = 1.0, 0.0, 500  # 18 Dec: no random test set
EDGE_ONLY = os.environ.get("EDGE_ONLY", "0") == "1"; C = float(os.environ.get("REF_SCALE", "1"))
MS_MEDIAN = os.environ.get("MS_MEDIAN", "all"); assert MS_MEDIAN in ("all", "detected")
POOL = os.environ.get("POOL", "nonlost"); assert POOL == "nonlost", POOL  # 18 Dec: train on every non-lost protein
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PPI", core.ppi_variant(), dev, f"EDGE_ONLY={EDGE_ONLY} REF_SCALE={C} MS_MEDIAN={MS_MEDIAN} POOL={POOL}", flush=True)


def detected_genes(ng):
    r = pd.read_csv(PUB / f"DIANN_noirt_{ng}ng_fasta_report.tsv", sep="\t", usecols=["Genes", "Q.Value", "PG.Q.Value"])
    r = r[(r["Q.Value"] < 0.01) & (r["PG.Q.Value"] < 0.01)].dropna(subset=["Genes"])
    return {g for s in r["Genes"].astype(str) for g in s.split(";")}


def metrics(y, p):
    return {"n": int(len(y)), "r2": float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), "pearson": float(pearsonr(y, p)[0]),
            "spearman": float(spearmanr(y, p)[0]), "cosine": float(y @ p / (np.linalg.norm(y) * np.linalg.norm(p)))}


def norm(v, ref):
    return torch.tensor(np.log2(v / (C * ref) + 1.0), dtype=torch.float32).view(-1, 1)


sd = load_species("human"); n = len(sd.df); spec = sd.spec
eg = pd.read_csv(DATA_DIR / "ENSP_GENE.csv").drop_duplicates("protein_id").set_index("protein_id")["gene_name"]
genes = sd.df["protein_x"].astype(str).str.split(".").str[0].map(eg); has_gene = genes.notna().to_numpy()
ei = sd.nc.edge_index.cpu().numpy(); ei = ei[:, ei[0] != ei[1]]
has_edge = np.bincount(ei.ravel(), minlength=n) > 0
use = has_gene & (has_edge if EDGE_ONLY else True)
at_ref = use & genes.isin(detected_genes(REF_NG)).to_numpy()
print(f"proteins: {n}, with a gene: {has_gene.sum()}, with an edge: {has_edge.sum()}, eligible: {use.sum()}, "
      f"of these detected at {REF_NG} ng: {at_ref.sum()}", flush=True)
raw = {c: sd.df[c].to_numpy(dtype=np.float64) for c in (spec.expr_nc, spec.target_nc, spec.expr_kd, spec.target_kd)}
rows, sizes = [], {}
for ng in DEPTHS:
    det = use & genes.isin(detected_genes(ng)).to_numpy()
    lost = np.flatnonzero(at_ref & ~det); pool = np.flatnonzero(det if POOL == "detected" else use & ~(at_ref & ~det))
    for data, xc, yc in ((sd.nc, spec.expr_nc, spec.target_nc), (sd.kd, spec.expr_kd, spec.target_kd)):
        data.x = norm(raw[xc], np.median(raw[xc]))
        data.y = norm(raw[yc], np.median(raw[yc][pool] if MS_MEDIAN == "detected" else raw[yc]))
    if C == 1 and MS_MEDIAN == "all":  # default normalisation must equal the core's
        assert np.allclose(sd.nc.y.view(-1).numpy(), core.log2_median(raw[spec.target_nc]), atol=1e-5)
    n_rt = 0; n_val = int(round(VAL_FRAC * len(pool)))  # 18 Dec: val = 16.7% of the non-lost pool, train = the rest
    sizes[ng] = {"n_proteins": int(n), "n_eligible": int(use.sum()), "n_detected_at_500ng": int(at_ref.sum()), "n_lost": int(len(lost)),
                 "n_withheld": int(round(HIDE * len(lost))), "n_detected_at_X": int(len(pool)), "n_random_test": n_rt, "n_val": n_val,
                 "n_train": int(len(pool) - n_rt - n_val), "frac_train_of_all": float((len(pool) - n_rt - n_val) / n),
                 "n_unused": int(n - len(lost) - len(pool))}
    print(ng, sizes[ng], flush=True)
    for seed in SEEDS:
        t0 = time.time(); rng = np.random.default_rng(seed)
        hid = np.sort(rng.choice(lost, size=int(round(HIDE * len(lost))), replace=False))
        rest = rng.permutation(pool)
        rt, rest = np.sort(rest[:n_rt]), rest[n_rt:]
        va, tr = np.sort(rest[:n_val]), np.sort(rest[n_val:])
        assert not np.intersect1d(np.r_[tr, va, rt], lost).size and len(hid) == len(lost) and len(rt) == 0
        assert len(tr) + len(va) == len(pool) and not np.intersect1d(tr, va).size
        model, info = train_model(sd.nc, tr, va, seed=seed, device=dev, patience=spec.patience)
        slope, icpt = np.polyfit(sd.nc.x.view(-1).cpu().numpy()[tr], sd.nc.y.view(-1).cpu().numpy()[tr], 1)
        sets = {"lost_hidden": hid}  # 18 Dec: only the lost proteins are predicted
        idx_all = np.arange(n)
        pred = pd.DataFrame({"transcript_id": sd.df["transcript_id"], "lost": np.isin(idx_all, lost),
                             "split": np.where(np.isin(idx_all, hid), "test", np.where(np.isin(idx_all, rt), "random_test",
                                      np.where(np.isin(idx_all, va), "val", np.where(np.isin(idx_all, tr), "train", "unused"))))})
        for cond, data in (("NC", sd.nc), ("KD", sd.kd)):
            y = data.y.view(-1).cpu().numpy().astype(float); x = data.x.view(-1).cpu().numpy().astype(float)
            pred[f"y_{cond}"] = y
            for m, v in {"RECIPE": predict(model, data, dev).astype(float), "Ribo-seq": slope * x + icpt}.items():
                pred[f"{m}_{cond}"] = v
                for s, idx in sets.items():
                    rows.append({"depth_ng": ng, "seed": seed, "cond": cond, "method": m, "set": s, "n_lost": len(lost),
                                 "n_train": len(tr), "best_epoch": info.get("best_epoch"), **metrics(y[idx], v[idx])})
        pred.to_csv(OUT / f"pred_{ng}ng_seed{seed}.csv.gz", index=False)
        r = [x for x in rows if x["depth_ng"] == ng and x["seed"] == seed and x["cond"] == "KD"]
        print(ng, seed, f"lost={len(lost)} train={len(tr)} val={len(va)} best_epoch={info.get('best_epoch')}",
              {(x["set"], x["method"]): round(x["pearson"], 3) for x in r}, f"{time.time() - t0:.0f}s", flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT / "metrics_long.csv", index=False)
json.dump({"edge_only": EDGE_ONLY, "ref_scale": C, "ms_median": MS_MEDIAN, "pool": POOL, "ref_ng": REF_NG, "depths": DEPTHS, "hide": HIDE,
           "random_test": RTEST, "seeds": SEEDS, "ppi": core.ppi_variant(), "sizes": sizes}, open(OUT / "config.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(df[df.cond == "KD"].groupby(["depth_ng", "set", "method"])[["n", "r2", "pearson", "spearman", "cosine"]].agg(["mean", "std"]).round(3).to_string())
