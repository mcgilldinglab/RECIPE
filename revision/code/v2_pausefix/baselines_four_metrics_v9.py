# T18 copy (30 Nov, letter v9): original network + corrected pausing; RECIPE and GraphSAGE arms from ppi_robustness_oldppi_orig; output task_matched_baselines_oldppi_orig. Otherwise identical to baselines_four_metrics.py.
"""Figure R16 (rebuttal v5): task-matched, RNA-seq and TE baselines on STRING v2 with the four rebuttal metrics.
Predictions are rebuilt exactly as in task_matched_baselines.py and te_baselines.py (same splits, NC training labels, KD test
proteins); GraphSAGE degree-preserving / no-PPI from the saved test predictions of ppi_robustness_20261021; RECIPE from the
model_v2_freeze reference retrains. Metrics: R^2, Pearson r, Spearman r, cosine similarity (uncentred).
Output: results/v2_reruns/pausefix/task_matched_baselines_20261021/baselines_four_metrics_by_seed.csv"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score

os.environ["RECIPE_PPI"] = "published"; os.environ["RECIPE_PAUSE"] = "original_mousekd"  # T18 v9
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "task_matched_baselines_20261021")); sys.path.insert(0, str(HERE / "translation_efficiency_baseline_20261023"))
from common.recipe_bulk_core import DATA_DIR, load_species, notebook_split  # noqa: E402
from task_matched_baselines import BASE, SEEDS, adjacency, label_propagation, neighbor_mean  # noqa: E402
from te_baselines import rna_condition  # noqa: E402


def four(y, p):
    return {"n": len(y), "r2": r2_score(y, p), "pearson": pearsonr(y, p)[0], "spearman": spearmanr(y, p)[0],
            "cosine": float(y @ p / (np.linalg.norm(y) * np.linalg.norm(p)))}


rows = []
for species in ("human", "mouse"):
    sd = load_species(species); n = len(sd.df)
    A = adjacency(sd.nc.edge_index, n)
    y_nc, y_kd = sd.nc.y.view(-1).numpy(), sd.kd.y.view(-1).numpy()
    x_nc, x_kd = sd.nc.x.view(-1).numpy(), sd.kd.x.view(-1).numpy()
    if species == "human":
        tids = sd.df["transcript_id"].astype(str).str.split(".").str[0].to_numpy()
        rna = pd.read_csv(DATA_DIR / "a293ts2newdedump.csv")
        rna_nc, _ = rna_condition(rna, tids, "NC"); rna_kd, _ = rna_condition(rna, tids, "KD")
    for seed in SEEDS:
        tr, va, te = notebook_split(n, seed)
        mask = np.zeros(n, bool); mask[tr] = True
        nb, _ = neighbor_mean(A, y_nc, mask)
        s1, i1 = np.polyfit(x_nc[tr], y_nc[tr], 1)
        b, *_ = np.linalg.lstsq(np.c_[np.ones(len(tr)), x_nc[tr], nb[tr]], y_nc[tr], rcond=None)
        ref = pd.read_csv(BASE / f"ppi_robustness_oldppi_orig/runs/{species}/none/seed{seed}/test_predictions_KD.csv")  # T18 v9: RECIPE = unperturbed arm (same script as the graph ablations)
        assert np.array_equal(np.sort(ref.idx.to_numpy()), np.sort(te))
        rec = np.full(n, np.nan); rec[ref.idx.to_numpy()] = ref.p_KD.to_numpy()
        preds = {"recipe": rec, "ribo_raw": x_kd, "linear": s1 * x_kd + i1, "ppi_neighbor_mean": nb,
                 "label_propagation": label_propagation(A, y_nc, mask), "ribo_plus_neighbor": b[0] + b[1] * x_kd + b[2] * nb}
        if species == "human":
            s_r, i_r = np.polyfit(rna_nc[tr], y_nc[tr], 1)
            te_nc, te_kd = x_nc - rna_nc, x_kd - rna_kd
            s_t, i_t = np.polyfit(te_nc[tr], y_nc[tr], 1)
            c, *_ = np.linalg.lstsq(np.c_[np.ones(len(tr)), rna_nc[tr], x_nc[tr]], y_nc[tr], rcond=None)
            preds.update({"rna_raw": rna_kd, "rna_linear": s_r * rna_kd + i_r, "te_raw": te_kd, "te_linear": s_t * te_kd + i_t,
                          "rna_ribo_linear": c[0] + c[1] * rna_kd + c[2] * x_kd})
        for name, p in preds.items():
            rows.append({"species": species, "seed": seed, "method": name, **four(y_kd[te], p[te])})
        for tag in ("degree_rand", "no_ppi"):
            t = pd.read_csv(BASE / f"ppi_robustness_oldppi_orig/runs/{species}/{tag}/seed{seed}/test_predictions_KD.csv")
            assert np.array_equal(np.sort(t.idx.to_numpy()), np.sort(te))
            rows.append({"species": species, "seed": seed, "method": f"graphsage_{tag}", **four(t.y_KD.to_numpy(), t.p_KD.to_numpy())})
t = pd.DataFrame(rows)
t.to_csv(BASE / "task_matched_baselines_oldppi_orig/baselines_four_metrics_by_seed.csv", index=False)
print(t.groupby(["species", "method"])[["r2", "pearson", "spearman", "cosine"]].agg(["mean", "std"]).round(3).to_string())
