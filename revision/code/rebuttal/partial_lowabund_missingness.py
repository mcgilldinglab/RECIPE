"""Figure R2 (revised design, user 2026-10-25): partial abundance-dependent missingness.
Low-abundance proteins = lowest 15% by mean log2 raw MS intensity (6 replicates, as in A's run_sigmoid_missingness.py).
Per seed, 30% of them are withheld (test); the other 70% and all remaining proteins are split train:val = 75:16.7 (A's ratio).
Training as in Fig. 3 (A's train_model: rNC2 -> NC3, best val R^2, patience 200 human / 400 mouse), STRING v2 PPI (RECIPE_PPI=string_v2).
With --random-test F, a random fraction F of the remaining proteins is also held out (Fig. 3 test split, 8.33%).
Metrics (KD and NC) on: the withheld low-abundance proteins ("low_hidden"), the random test proteins ("random_test") and both
together ("all_test"): R^2, Pearson r, Spearman r, cosine similarity (uncentred).
Baseline: Ribo-seq calibrated on the training proteins (linear fit; identical ranks to raw Ribo-seq, but on the MS scale for R^2/cosine).
Usage: partial_lowabund_missingness.py OUT_DIR [--low 0.15] [--hide 0.30] [--seeds 0 1 8 12 48] [--species human mouse]"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import pearsonr, spearmanr

os.environ.setdefault("RECIPE_PPI", "string_v2")
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_reruns")  # B port of A's common (RECIPE_PAUSE support)
import common.recipe_bulk_core as core  # noqa: E402
from common.recipe_bulk_core import TRAIN_FRAC, VAL_FRAC, load_species, predict, train_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--low", type=float, default=0.15); ap.add_argument("--hide", type=float, default=0.30)
ap.add_argument("--random-test", type=float, default=0.0)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 8, 12, 48]); ap.add_argument("--species", nargs="+", default=["human", "mouse"])
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
core.CACHE_DIR = OUT / "cache"  # keep A's tree untouched
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PPI", core.ppi_variant(), "device", dev, flush=True)


def metrics(y, p):
    return {"n": int(len(y)), "r2": float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), "pearson": float(pearsonr(y, p)[0]),
            "spearman": float(spearmanr(y, p)[0]), "cosine": float(y @ p / (np.linalg.norm(y) * np.linalg.norm(p)))}


rows = []
for sp in args.species:
    sd = load_species(sp)
    a = np.log2(sd.df[list(sd.spec.ms_replicates)].to_numpy(dtype=np.float64)).mean(axis=1)
    low = np.flatnonzero(a <= np.quantile(a, args.low))
    for seed in args.seeds:
        t0 = time.time(); rng = np.random.default_rng(seed)
        test = np.sort(rng.choice(low, size=int(round(args.hide * len(low))), replace=False))
        rest = rng.permutation(np.setdiff1d(np.arange(len(a)), test))
        n_rt = int(round(args.random_test * len(a)))
        rtest, rest = np.sort(rest[:n_rt]), rest[n_rt:]
        n_val = int(round(len(rest) * VAL_FRAC / (TRAIN_FRAC + VAL_FRAC)))
        val, train = np.sort(rest[:n_val]), np.sort(rest[n_val:])
        sets = {"low_hidden": test} | ({"random_test": rtest, "all_test": np.sort(np.r_[test, rtest])} if n_rt else {})
        model, info = train_model(sd.nc, train, val, seed=seed, device=dev, patience=sd.spec.patience)
        x_tr, y_tr = sd.nc.x.view(-1).cpu().numpy()[train], sd.nc.y.view(-1).cpu().numpy()[train]
        slope, icpt = np.polyfit(x_tr, y_tr, 1)
        pred = pd.DataFrame({"transcript_id": sd.df["transcript_id"], "log2_raw_intensity": a, "low15": np.isin(np.arange(len(a)), low),
                             "split": np.where(np.isin(np.arange(len(a)), test), "test", np.where(np.isin(np.arange(len(a)), rtest), "random_test", np.where(np.isin(np.arange(len(a)), val), "val", "train")))})
        for cond, data in (("NC", sd.nc), ("KD", sd.kd)):
            y = data.y.view(-1).cpu().numpy().astype(float); x = data.x.view(-1).cpu().numpy().astype(float)
            p = {"RECIPE": predict(model, data, dev).astype(float), "Ribo-seq": slope * x + icpt}
            pred[f"y_{cond}"] = y
            for m, v in p.items():
                pred[f"{m}_{cond}"] = v
                for sname, idx in sets.items():
                    rows.append({"species": sp, "seed": seed, "cond": cond, "method": m, "set": sname, "n_low": len(low),
                                 "n_low_in_train": int(np.isin(low, train).sum()), "best_epoch": info.get("best_epoch"), **metrics(y[idx], v[idx])})
        pred.to_csv(OUT / f"pred_{sp}_seed{seed}.csv.gz", index=False)
        r = [x for x in rows if x["species"] == sp and x["seed"] == seed and x["cond"] == "KD"]
        print(sp, seed, f"low={len(low)} test={len(test)} random_test={len(rtest)}",
              {(x["set"], x["method"]): {k: round(x[k], 3) for k in ("r2", "pearson", "spearman", "cosine")} for x in r},
              f"{time.time() - t0:.0f}s", flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT / "metrics_long.csv", index=False)
json.dump(vars(args) | {"ppi": core.ppi_variant()}, open(OUT / "config.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(df[df.cond == "KD"].groupby(["species", "set", "method"])[["r2", "pearson", "spearman", "cosine"]].agg(["mean", "std"]).round(3).to_string())
