"""Merge scTranslator (author protocol) over the 10 seeds per split: ensemble = mean of the 10 seeds' per-gene test predictions,
Pearson vs y on the covered test genes; also the mean of per-seed r. NoModel (Rich pseudo-bulk) on the same genes for reference.
Writes results/fig7_bench/sctranslator_author/merged_{per_split,overall}.csv"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr

R = Path("/lustre10/scratch/luyingsu/recipe/revision/server_b/results/fig7_bench/sctranslator_author")
SL = [3, 4, 6, 10, 13, 14, 17, 18, 19, 20]
rows = []
for S in SL:
    ds = sorted(R.glob(f"split{S}_seed*/result.json"))
    if not ds: continue
    js = [json.load(open(f)) for f in ds]
    P = [pd.read_csv(f.parent / "test_pred.csv").set_index("transcript_id") for f in ds]
    yv = P[0]["y"]
    row = {"split": S, "n_seeds": len(js), "n_test_covered": len(yv)}
    for col, tag in (("pred", "final"), ("pred_valbest", "valbest"), ("pred_zeroshot", "zeroshot")):
        ens = pd.concat([p[col] for p in P], axis=1).mean(1).reindex(yv.index)
        row[f"{tag}_ens10_r"] = float(pearsonr(yv, ens)[0])
    row["final_mean_seed_r"] = float(np.mean([j["test_pearson"] for j in js]))
    row["final_sd_seed_r"] = float(np.std([j["test_pearson"] for j in js]))
    row["train_gene_r_mean"] = float(np.mean([j["train_pearson_rich"] for j in js]))
    rows.append(row)
df = pd.DataFrame(rows); df.to_csv(R / "merged_per_split.csv", index=False)
num = df.drop(columns="split")
summ = pd.DataFrame({"mean": num.mean(), "sd": num.std(), "n": num.notna().sum()}); summ.to_csv(R / "merged_overall.csv")
print(df.round(4).to_string(index=False)); print(summ.round(4).to_string())
