"""R3C6: task-matched baselines on the IDENTICAL test splits as Module A (notebook split, seeds 0 1 8 12 48), KD evaluation.

Baselines that can predict proteins without MS supervision:
  ribo_raw              log2 median-normalized Ribo-seq of the condition
  linear                Ribo-seq -> protein linear fit on the training proteins
  ppi_neighbor_mean     mean measured (NC, training proteins only) abundance of a protein's PPI neighbours (global mean if none)
  label_propagation     iterative neighbour averaging with training labels clamped (20 iterations, Module A graph)
  ribo_plus_neighbor    linear model on [Ribo-seq, neighbour mean] fitted on training proteins
  graphsage_degree_rand RECIPE trained on a degree-preserving randomized graph   (from ppi_robustness_20261021)
  graphsage_no_ppi      RECIPE without PPI edges                                  (from ppi_robustness_20261021)
  recipe                RECIPE, frozen model v2 retrained seeds                   (from model_v2_freeze_20261021)
Stratification by PPI degree and by the number of supervised (training) neighbours.
Note: test proteins' KD targets are only compared; training labels come from NC as in RECIPE.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.recipe_bulk_core import load_species, notebook_split, regression_metrics  # noqa: E402

BASE = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix")
OUT = BASE / "task_matched_baselines_20261021"
SEEDS = (0, 1, 8, 12, 48)


def adjacency(edge_index, n):
    e = edge_index.numpy()
    e = e[:, e[0] != e[1]]
    A = sp.csr_matrix((np.ones(e.shape[1]), (e[0], e[1])), shape=(n, n))
    A.data[:] = 1.0
    return A


def neighbor_mean(A, y_nc, train_mask):
    lab = sp.diags(train_mask.astype(float))
    num = A @ (lab @ y_nc)
    den = A @ train_mask.astype(float)
    out = np.full(len(y_nc), y_nc[train_mask].mean())
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out, den


def label_propagation(A, y_nc, train_mask, iters=20):
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1
    P = sp.diags(1 / deg) @ A
    f = np.where(train_mask, y_nc, y_nc[train_mask].mean())
    for _ in range(iters):
        f = P @ f
        f[train_mask] = y_nc[train_mask]
    return f


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, strat = [], []
    for species in ("human", "mouse"):
        sd = load_species(species)
        n = len(sd.df)
        A = adjacency(sd.nc.edge_index, n)
        degree = np.asarray(A.sum(1)).ravel()
        y_nc, y_kd = sd.nc.y.view(-1).numpy(), sd.kd.y.view(-1).numpy()
        x_nc, x_kd = sd.nc.x.view(-1).numpy(), sd.kd.x.view(-1).numpy()
        for seed in SEEDS:
            tr, va, te = notebook_split(n, seed)
            mask = np.zeros(n, bool)
            mask[tr] = True
            nb, n_sup = neighbor_mean(A, y_nc, mask)
            lp = label_propagation(A, y_nc, mask)
            s1, i1 = np.polyfit(x_nc[tr], y_nc[tr], 1)
            X = np.c_[np.ones(len(tr)), x_nc[tr], nb[tr]]
            beta, *_ = np.linalg.lstsq(X, y_nc[tr], rcond=None)
            preds = {"ribo_raw": x_kd, "linear": s1 * x_kd + i1, "ppi_neighbor_mean": nb, "label_propagation": lp,
                     "ribo_plus_neighbor": beta[0] + beta[1] * x_kd + beta[2] * nb}
            ref = pd.read_csv(BASE / f"model_v2_freeze_20261021/module_A_reference_retrain/{species}/seed{seed}/predictions.csv")
            preds["recipe"] = ref["recipe_KD"].to_numpy()
            for tag in ("degree_rand", "no_ppi"):
                f = BASE / f"ppi_robustness_20261021/runs/{species}/{tag}/seed{seed}/metrics.json"
                if f.exists():
                    m = json.loads(f.read_text())["eval"]["KD"]["test"]
                    rows.append({"species": species, "seed": seed, "method": f"graphsage_{tag}", **m})
            for name, p in preds.items():
                rows.append({"species": species, "seed": seed, "method": name, **regression_metrics(y_kd[te], p[te])})
            # stratification (test proteins only)
            dq = pd.qcut(degree[te], 4, labels=["deg Q1 (low)", "deg Q2", "deg Q3", "deg Q4 (high)"], duplicates="drop")
            sq = pd.cut(n_sup[te], [-1, 0, 10, 100, np.inf], labels=["0 supervised nbrs", "1-10", "11-100", ">100"])
            for kind, lab in (("ppi_degree_quartile", dq), ("n_supervised_neighbours", sq)):
                for g in pd.unique(lab):
                    if pd.isna(g):
                        continue
                    idx = te[np.asarray(lab == g)]
                    if len(idx) < 10:
                        continue
                    for name in ("recipe", "linear", "ppi_neighbor_mean", "label_propagation", "ribo_plus_neighbor"):
                        strat.append({"species": species, "seed": seed, "stratum_kind": kind, "stratum": str(g), "method": name,
                                      **regression_metrics(y_kd[idx], preds[name][idx])})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "baselines_by_seed.csv", index=False)
    agg = t.groupby(["species", "method"])[["pearson", "spearman", "r2", "mae"]].agg(["mean", "std", "count"]).round(4)
    agg.to_csv(OUT / "baselines_summary.csv")
    s = pd.DataFrame(strat)
    s.to_csv(OUT / "stratified_by_seed.csv", index=False)
    sagg = s.groupby(["species", "stratum_kind", "stratum", "method"])[["n", "pearson", "mae"]].mean().round(3)
    sagg.to_csv(OUT / "stratified_summary.csv")
    print(agg.to_string())
    print(sagg.to_string())


if __name__ == "__main__":
    main()
