"""8 Dec (user: 'fix the single-cell model', GitHub PR #6 H1/H2). Post-hoc 'gene-level head' variant of a finished RECIPE single-cell run.
Phase-2 loss / validation / test only see the mean over reference ('rich') cells of base + head + lambda * deviation (single_cell_v2.train_phase2),
so the cell-to-cell variation of the GraphSAGE head is never supervised. Collapsing the head to its reference-cell mean per gene,
    P_gh[c, g] = nohead[c, g] + mean_{ref cells}(P[c, g] - nohead[c, g]),   nohead = base + lambda * deviation,
leaves every quantity the training objective sees unchanged (identical reference-cell means) and removes only the unsupervised per-cell part;
between-state structure then comes from lambda * smoothed Ribo-seq deviation alone. All external runs use every cell as reference (rich = all).
Writes a mirror directory DST: symlinks to every input file of SRC (and of SRC/fold<k>), prediction_seed*.npy replaced by the gene-head version,
eval* directories not copied (the unchanged eval scripts are then run on DST). Usage: genehead_posthoc.py SRC DST
DEV=raw (8 Dec): additionally replace the kNN-smoothed deviation by the UNSMOOTHED per-cell deviation (input minus reference-cell mean):
P = base + headmean + dev_raw. The external runs put every cell in one graph (k = 3), so smoothing averages libraries / cells of different
states. base = nohead - devn with devn recomputed exactly as in the recipes (libsize_log_median_input on raw_counts.npy with the labelled
genes as reference, within_condition_cell_graph k=3 / 50 PCs / seed 42, smoothed_deviation); checked: base must be constant across cells."""
import sys
from pathlib import Path
import os
import numpy as np, pandas as pd
sys.path.insert(0, "/lustre10/scratch/luyingsu/recipe/github_RECIPE_r3/RECIPE/src")
SRC, DST = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
RAW = os.environ.get("DEV") == "raw"; DEVS = None
if RAW:
    from recipe.single_cell_v2 import libsize_log_median_input, smoothed_deviation, within_condition_cell_graph
    X = pd.DataFrame(np.load(SRC / "raw_counts.npy").astype(np.float64)); G0 = pd.read_csv(SRC / ("fold0/genes.csv" if (SRC / "fold0").exists() else "genes.csv"))
    has = G0.split.ne("unlabelled").to_numpy(); rich = np.ones(X.shape[1], bool)
    pc, _, _ = libsize_log_median_input(X, rich, has); cbg = pc.T.to_numpy(np.float32)
    edge = within_condition_cell_graph(cbg, np.array(["all"] * X.shape[1]), n_neighbors=3, n_pcs=50, seed=42)
    devn = smoothed_deviation(cbg, edge, rich).astype(np.float64); dev_raw = cbg.astype(np.float64) - cbg.astype(np.float64).mean(0, keepdims=True)
    DEVS = (devn, dev_raw); print(f"DEV=raw: cells {X.shape[1]}, genes {X.shape[0]}, labelled {has.sum()}", flush=True)
def mirror(s: Path, d: Path):
    d.mkdir(parents=True, exist_ok=True)
    nh = np.load(s / "prediction_nohead.npy").astype(np.float64) if (s / "prediction_nohead.npy").exists() else None
    for f in sorted(s.iterdir()):
        if f.name.startswith("eval"): continue
        if f.is_dir():
            if f.name.startswith("fold"): mirror(f, d / f.name)
            continue
        t = d / f.name
        if t.exists() or t.is_symlink(): t.unlink()
        if f.name.startswith("prediction_seed") and f.suffix == ".npy":
            P = np.load(f).astype(np.float64); assert nh is not None and P.shape == nh.shape, (f, P.shape)
            G = nh + (P - nh).mean(0, keepdims=True)
            if RAW:
                base = nh - DEVS[0]; sd = base.std(0).max(); assert sd < 1e-3, f"base not constant across cells (max SD {sd})"
                G = base + (P - nh).mean(0, keepdims=True) + DEVS[1]
            print(f"{f.relative_to(SRC)}: ref-mean max |diff| {np.abs(G.mean(0) - P.mean(0)).max():.2e}, per-cell head SD removed "
                  f"{(P - nh).std(0).mean():.3f}", flush=True)
            np.save(t, G.astype(np.float32))
        else:
            t.symlink_to(f)
mirror(SRC, DST)
