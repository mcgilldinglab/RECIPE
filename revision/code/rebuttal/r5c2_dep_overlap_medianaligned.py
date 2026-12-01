"""R5C2 (old Figure R22) redone with the same normalisation for every data type (28 Oct).
The MS and Ribo-seq replicate tables are median-normalised (every sample has median 1 on the log2(x/median+1) scale), but the RECIPE
replicate predictions were not: the KD predictions are shifted downwards as a whole (human median 1.017 -> 0.955), which moves every
predicted log2FC by a constant and distorts the DEP calls and the t-ranking. Here every predicted sample is median-aligned over all
proteins (P - median(P) + 1) before limma (same design as limma.R: ~0 + condition, KD - NC, eBayes, BH); MS and Ribo-seq unchanged.
DEPs: unadjusted P < 0.05 and |log2FC| > 0.25 (and BH-adjusted). Top-N overlap: proteins ranked by the limma t statistic.
Settings: Fig 2 (Module B, all proteins); Fig 3 (held-out-protein model seed 8, all proteins, and its independent test split).
Usage: r5c2_dep_overlap_medianaligned.py OUT_DIR"""
import os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import hypergeom

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
B = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix")
FC, REF = B / "log2fc_concordance_20261021", B / "model_v2_freeze_20261021/module_A_reference_retrain"
RSCRIPT = "/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Compiler/gcccore/r/4.4.0/bin/Rscript"
ENV = dict(os.environ, R_LIBS_USER="/scratch/luyingsu/recipe/rlib")
NS = [10, 20, 50, 100, 200, 500]
SETTINGS = {"Fig2_moduleB": ("B_fig2", False), "Fig3_moduleA": ("A_v2_seed8", False), "Fig3_moduleA_testsplit": ("A_v2_seed8", True)}


def limma(inp, out):
    subprocess.run([RSCRIPT, str(FC / "limma.R"), str(inp), str(out)], check=True, env=ENV)
    return pd.read_csv(out, index_col=0)


def deps(t, d, adj=False):
    p = t["adj.P.Val"] if adj else t["P.Value"]
    return set(t.index[(p < 0.05) & ((t.logFC < -0.25) if d == "down" else (t.logFC > 0.25))])


def topn(meas, other, n, d):
    s = 1 if d == "up" else -1
    return len(set((s * meas.t).nlargest(n).index) & set((s * other.t).nlargest(n).index)) / n


rows, curves = [], []
for sp in ("human", "mouse"):
    meas_all = pd.read_csv(FC / f"{sp}_limma_measured.csv", index_col=0)
    ribo_all = pd.read_csv(FC / f"{sp}_limma_riboseq.csv", index_col=0)
    test = pd.read_csv(REF / f"{sp}/seed8/predictions.csv", usecols=["transcript_id", "split"])
    test = set(test.transcript_id[test.split.eq("test")].str.split(".").str[0])
    cache = {}
    for setting, (tag, only_test) in SETTINGS.items():
        if tag not in cache:
            x = pd.read_csv(FC / f"{sp}_limma_{tag}.input.csv", index_col=0)
            x = x - x.median() + 1
            x.to_csv(OUT / f"{sp}_limma_{tag}_medianaligned.input.csv")
            cache[tag] = (limma(OUT / f"{sp}_limma_{tag}_medianaligned.input.csv", OUT / f"{sp}_limma_{tag}_medianaligned.csv"),
                          pd.read_csv(FC / f"{sp}_limma_{tag}.csv", index_col=0))
        rec_al, rec_raw = cache[tag]
        idx = meas_all.index if not only_test else pd.Index([i for i in meas_all.index if i.split(".")[0] in test])
        meas, n = meas_all.loc[idx], len(idx)
        for name, tab in (("RECIPE (median-aligned)", rec_al.loc[idx]), ("RECIPE (raw, as v6)", rec_raw.loc[idx]), ("Ribo-seq", ribo_all.loc[idx])):
            for d in ("up", "down"):
                for adj in (False, True):
                    a, b = deps(meas, d, adj), deps(tab, d, adj); ov = len(a & b)
                    rows.append({"species": sp, "setting": setting, "method": name, "direction": d, "adjP": adj, "n": n, "measured": len(a),
                                 "predicted": len(b), "overlap": ov, "precision": ov / len(b) if b else np.nan,
                                 "recall": ov / len(a) if a else np.nan, "jaccard": ov / len(a | b) if (a | b) else np.nan,
                                 "hypergeom_log10_p": float(hypergeom.logsf(ov - 1, n, len(a), len(b)) / np.log(10)) if (a and b) else np.nan})
                for N in NS:
                    if N < n:
                        curves.append({"species": sp, "setting": setting, "method": name, "direction": d, "N": N,
                                       "overlap_fraction": topn(meas, tab, N, d), "random_expectation": N / n})
r, c = pd.DataFrame(rows), pd.DataFrame(curves)
r.to_csv(OUT / "dep_overlap_table.csv", index=False); c.to_csv(OUT / "topn_overlap.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print(r[~r.adjP].set_index(["species", "setting", "direction", "method"])[["measured", "predicted", "overlap", "precision", "recall", "jaccard"]].round(3).to_string())
print(c.pivot_table(index=["species", "setting", "direction", "N"], columns="method", values="overlap_fraction").round(3).to_string())
