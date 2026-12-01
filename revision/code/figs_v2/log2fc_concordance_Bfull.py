"""R2C3 / R3C3 / R3C1 / R5C2 / R3mC3: replicate-level predictions, limma, and KD/NC fold-change concordance.

Replicates: Ribo-seq rNC1, rNC2, rKD1, rKD2 (2 per condition); MS NC1-3, KD1-3 (3 per condition). Each Ribo-seq replicate is
fed separately to a frozen model (pause counts of its condition) -> 2 predicted replicates per condition.
limma (~0 + condition, KD - NC, eBayes, BH) is run on: measured MS (3 v 3), RECIPE predictions (2 v 2) and raw Ribo-seq (2 v 2),
all on the log2(x / median + 1) scale used by the model.
Models: Module B (Fig. 2, all proteins); Module A published seed 8 and the five frozen retrained seeds (independent test set only).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from torch_geometric.utils import add_self_loops

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_pausefix")  # T17: the copy lives in figs_v2
from common.recipe_bulk_core import (  # noqa: E402
    DATA_DIR, MODEL_DIR, NeuralGraph, load_edge_index, load_species, log2_median, notebook_split, predict,
)

OUT = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix/log2fc_concordance_Bfull")  # T17: new folder
FREEZE = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix/model_v2_freeze_20261021")
RSCRIPT = "Rscript"
MB = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix/moduleB_v2_full")  # T17: full-schedule Module B (T15)
B = {"human": (MB / "human/seed12/model.pth", "all_sequence_outputsnew7132.npy", None),   # Fig. 2 seed (12) retrained on STRING v2
     "mouse": (MB / "mouse/seed5/model.pth", "all_sequence_outputsnewms7594.npy", None)}  # Fig. 2 seed (5)
LIMMA_R = r'''
suppressPackageStartupMessages(library(limma))
a <- commandArgs(trailingOnly = TRUE)
x <- as.matrix(read.csv(a[1], row.names = 1, check.names = FALSE))
g <- factor(ifelse(grepl("KD", colnames(x)), "KD", "NC"), levels = c("NC", "KD"))
d <- model.matrix(~0 + g); colnames(d) <- levels(g)
f <- eBayes(contrasts.fit(lmFit(x, d), makeContrasts(KD - NC, levels = d)))
t <- topTable(f, coef = 1, number = Inf, adjust.method = "BH", sort.by = "none")
write.csv(t, a[2])
'''


def graphs_for(sd, species, module):
    """Copy of NC / KD graphs with replicate-specific Ribo-seq input. Module B uses its own sequence file, PPI and self loops."""
    df = sd.df
    if module == "B":
        seq = torch.tensor(np.load(DATA_DIR / B[species][1]), dtype=torch.float32)
        from common.recipe_bulk_core import ppi_path
        ei, _ = add_self_loops(load_edge_index(ppi_path(species)))  # STRING v2 (RECIPE_PPI=string_v2) + self loops, as Module B
    out = {}
    for rep in ("rNC1", "rNC2", "rKD1", "rKD2"):
        base = sd.kd if "KD" in rep else sd.nc
        g = base.clone()
        g.x = torch.tensor(log2_median(df[[rep]].values), dtype=torch.float32).view(-1, 1)
        if module == "B":
            g.seq, g.edge_index = seq, ei
        out[rep] = g
    return out


def limma(mat: pd.DataFrame, path: Path) -> pd.DataFrame:
    mat.to_csv(path.with_suffix(".input.csv"))
    rs = OUT / "limma.R"
    rs.write_text(LIMMA_R)
    subprocess.run([RSCRIPT, str(rs), str(path.with_suffix(".input.csv")), str(path)], check=True)
    return pd.read_csv(path, index_col=0)


def compare(meas: pd.DataFrame, other: pd.DataFrame, idx) -> dict:
    m, o = meas.loc[idx], other.loc[idx]
    res = {"n": int(len(idx)), "logfc_pearson": float(pearsonr(m.logFC, o.logFC)[0]), "logfc_spearman": float(spearmanr(m.logFC, o.logFC)[0]),
           "t_spearman": float(spearmanr(m.t, o.t)[0])}
    for direction, sign in (("up", 1), ("down", -1)):
        sm = set(m.index[(m["adj.P.Val"] < 0.05) & (np.sign(m.logFC) == sign)])
        so = set(o.index[(o["adj.P.Val"] < 0.05) & (np.sign(o.logFC) == sign)])
        res[f"dep_{direction}"] = {"measured": len(sm), "other": len(so), "overlap": len(sm & so), "jaccard": len(sm & so) / max(len(sm | so), 1)}
        for k in (10, 20, 50, 100):
            tm = set((sign * m.t).nlargest(k).index)
            to = set((sign * o.t).nlargest(k).index)
            res[f"top{k}_{direction}_overlap"] = len(tm & to)
    res["expected_topN_overlap_random"] = {k: k * k / len(idx) for k in (10, 20, 50, 100)}
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    report = {}
    for species in ("human", "mouse"):
        sd = load_species(species)
        df = sd.df
        tid = df["transcript_id"].astype(str).str.split(".").str[0]
        meas = pd.DataFrame({c: log2_median(df[[c]].values).ravel() for c in ("NC1", "NC2", "NC3", "KD1", "KD2", "KD3")}, index=tid)
        ribo = pd.DataFrame({c: log2_median(df[[c]].values).ravel() for c in ("rNC1", "rNC2", "rKD1", "rKD2")}, index=tid)
        lm = limma(meas, OUT / f"{species}_limma_measured.csv")
        lr = limma(ribo, OUT / f"{species}_limma_riboseq.csv")
        rep = {"measured_DEP_counts_FDR0.05": {"up": int(((lm["adj.P.Val"] < 0.05) & (lm.logFC > 0)).sum()), "down": int(((lm["adj.P.Val"] < 0.05) & (lm.logFC < 0)).sum())}}
        models = [("B_fig2", "B", B[species][0], None),
                  ("A_v2_seed8", "A", FREEZE / f"module_A_reference_retrain/{species}/seed8/model.pth", None)]
        models += [(f"A_retrained_seed{s}", "A", FREEZE / f"module_A_reference_retrain/{species}/seed{s}/model.pth", s) for s in (0, 1, 8, 12, 48)]
        for name, module, ck, seed in models:
            g = graphs_for(sd, species, module)
            m = NeuralGraph()
            m.load_state_dict(torch.load(ck, map_location="cpu"))
            pred = pd.DataFrame({r.replace("r", "", 1): predict(m, g[r], device) for r in g}, index=tid)
            pred.columns = ["NC1", "NC2", "KD1", "KD2"]
            lp = limma(pred, OUT / f"{species}_limma_{name}.csv")
            idx = tid if seed is None else tid.iloc[notebook_split(len(df), seed)[2]]
            rep[name] = {"population": "all proteins" if seed is None else f"independent test set (split seed {seed})",
                         "recipe": compare(lm, lp, idx), "riboseq_same_proteins": compare(lm, lr, idx)}
            r = rep[name]
            print(species, name, "logFC r: RECIPE %.3f | Ribo %.3f ; DEP down overlap %s/%s vs %s" % (
                r["recipe"]["logfc_pearson"], r["riboseq_same_proteins"]["logfc_pearson"], r["recipe"]["dep_down"]["overlap"],
                r["recipe"]["dep_down"]["measured"], r["riboseq_same_proteins"]["dep_down"]["overlap"]), flush=True)
        report[species] = rep
    (OUT / "log2fc_concordance.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
