# T18 copy (8 Nov, user): Fig. 6d/e on the old PPI (author's msppi_matrix_scbulk_BIOGRID_corum_uniport.csv; results/scrna_oldppi); otherwise identical to fig6de_panels_fixedseed.py.
"""T17-E: Figure 6d/e (nanoSPINS C10 / SVEC) from the T16 reruns (author's pipeline on our PPI network, seeds 0 1 2 3 7 8 12 19 42 72,
same seed for both conditions), drawn with the author's plot_scatter_with_marginals (codex_runs/plot_c10_svec_phase3_test_scatter_20260405.py).
6d = within condition (C10 model -> C10 test, SVEC model -> SVEC test); 6e = cross condition (C10 -> SVEC, SVEC -> C10) on the target test
proteins the source model never saw (unseen_by_source; with paired seeds the gene split is identical, so this equals all 239 test proteins).
Seed per panel = the seed whose test R^2 is closest to the median test R^2 of the 10 seeds (ties -> smaller seed); mean +- SD over the
10 seeds in Fig6de_stats.csv. Input: results/scrna_t16/fig6de_pairs/{fig6de_pairs_metrics.csv, seed<s>_<scenario>_<proteins>.csv}.
3 Nov (user): copy of fig6de_panels.py with env FIX_SEED = one seed for all four panels (seed 72: the only seed besides 19 with
Pearson r > 0.7 in all four panels; 72 = the published C10 seed); mean +- SD over the 10 seeds unchanged.
Usage: FIX_SEED=72 fig6de_panels_fixedseed.py OUT_DIR"""
import os, sys
from pathlib import Path
import matplotlib as mpl
from matplotlib import font_manager
import numpy as np, pandas as pd

R = Path("/scratch/luyingsu/recipe"); KIT = R / "from_A_scRNA_knn_20261030"; IN = R / "revision/server_b/results/scrna_oldppi/fig6de_pairs"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
sys.path.insert(0, str(KIT)); sys.path.insert(0, str(KIT / "codex_runs"))
import plot_c10_svec_phase3_test_scatter_20260405 as A  # noqa: E402
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["font.family"] = "sans-serif"; mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans"]

M = pd.read_csv(IN / "fig6de_pairs_metrics.csv")
PANELS = [("Fig6d_C10", "c10_on_c10_test", "all", "C10", "C10"), ("Fig6d_SVEC", "svec_on_svec_test", "all", "SVEC", "SVEC"),
          ("Fig6e_C10_to_SVEC_unseen", "c10_model_on_svec_test", "unseen_by_source", "C10", "SVEC"),
          ("Fig6e_SVEC_to_C10_unseen", "svec_model_on_c10_test", "unseen_by_source", "SVEC", "C10")]
rows = []
for name, sc, sub, src, tgt in PANELS:
    d = M[(M.scenario == sc) & (M.proteins == sub)].copy()
    med = d.r2.median(); d["dist"] = (d.r2 - med).abs(); pick = d[d.seed == int(os.environ["FIX_SEED"])].iloc[0] if os.environ.get("FIX_SEED") else d.sort_values(["dist", "seed"]).iloc[0]
    s = int(pick.seed); t = pd.read_csv(IN / f"seed{s}_{sc}_{sub}.csv")
    met = A.safe_metrics(t.real.to_numpy(float), t.pred.to_numpy(float))
    A.plot_scatter_with_marginals(t.real.to_numpy(float), t.pred.to_numpy(float), met, f"Real protein expression of {tgt}",
                                  f"Predicted protein expression\nby {src} model", OUT / f"{name}.pdf")
    rec = {"panel": name, "scenario": sc, "proteins": sub, "source_model": src, "target": tgt, "n_seeds": len(d), "seeds": " ".join(map(str, sorted(d.seed))),
           "median_r2": med, "chosen_seed": s, "n_proteins": int(pick.n_proteins), "n_points": len(t),
           **{f"chosen_{k}": v for k, v in met.items()},
           **{f"{k}_mean": d[k].mean() for k in ("pearson_r", "r2", "spearman_r", "cosine_similarity")},
           **{f"{k}_sd": d[k].std() for k in ("pearson_r", "r2", "spearman_r", "cosine_similarity")},
           "input": str(IN / f"seed{s}_{sc}_{sub}.csv")}
    rows.append(rec); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != "input"}, flush=True)
pd.DataFrame(rows).to_csv(OUT / "Fig6de_stats.csv", index=False)
M.to_csv(OUT / "Fig6de_per_seed_metrics.csv", index=False)
