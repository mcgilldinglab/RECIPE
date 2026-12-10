"""9 Dec (user: scRNA-seq panels from the gene-level split rerun, original Fig. 6d/e style). Runs results/scrna_genesplit/split_s<S>/
fig6de_pairs/seed<t>/ (5 gene-level splits x 3 training seeds). One run for all four panels, chosen by a fixed rule: the run whose mean
Pearson r over the four scenarios is closest to the mean over all runs (representative, not best). Drawn with the author's
plot_scatter_with_marginals (codex_runs/plot_c10_svec_phase3_test_scatter_20260405.py), as the earlier Fig. 6d/e. Mean +- SD over the 15
runs in Fig6de_stats.csv. Usage: fig6de_panels_genesplit.py OUT_DIR"""
import glob, sys
from pathlib import Path
import matplotlib as mpl
from matplotlib import font_manager
import numpy as np, pandas as pd
R = Path("/lustre10/scratch/luyingsu/recipe"); KIT = R / "from_A_scRNA_knn_20261030"; IN = R / "revision/server_b/results/scrna_genesplit"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
sys.path.insert(0, str(KIT)); sys.path.insert(0, str(KIT / "codex_runs"))
import plot_c10_svec_phase3_test_scatter_20260405 as A  # noqa: E402
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["font.family"] = "sans-serif"; mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans"]
M = []
for f in glob.glob(str(IN / "split_s*/fig6de_pairs/seed*/fig6de_pairs_metrics.csv")):
    d = pd.read_csv(f); d["split"] = int(Path(f).parts[-4].replace("split_s", "")); M.append(d)
M = pd.concat(M); M = M[M.proteins == "all"]
PANELS = [("Fig6d_SVEC", "svec_on_svec_test", "SVEC", "SVEC"), ("Fig6d_C10", "c10_on_c10_test", "C10", "C10"),
          ("Fig6e_SVEC_to_C10_unseen", "svec_model_on_c10_test", "SVEC", "C10"), ("Fig6e_C10_to_SVEC_unseen", "c10_model_on_svec_test", "C10", "SVEC")]
run = M.groupby(["split", "seed"]).pearson_r.mean(); target = M.pearson_r.mean(); S, T = (run - target).abs().sort_values().index[0]
print(f"runs {len(run)}; mean r {target:.4f}; chosen split {S} seed {T} (run mean r {run[(S, T)]:.4f})", flush=True)
rows = []
for name, sc, src, tgt in PANELS:
    t = pd.read_csv(IN / f"split_s{S}/fig6de_pairs/seed{T}/seed{T}_{sc}_all.csv"); met = A.safe_metrics(t.real.to_numpy(float), t.pred.to_numpy(float))
    A.plot_scatter_with_marginals(t.real.to_numpy(float), t.pred.to_numpy(float), met, f"Real protein expression of {tgt}",
                                  f"Predicted protein expression\nby {src} model", OUT / f"{name}.pdf")
    d = M[M.scenario == sc]
    rows.append({"panel": name, "scenario": sc, "chosen_split": S, "chosen_seed": T, "n_points": len(t), **{f"chosen_{k}": v for k, v in met.items()},
                 "n_runs": len(d), "pearson_r_mean": d.pearson_r.mean(), "pearson_r_sd": d.pearson_r.std(), "r2_mean": d.r2.mean()})
S_ = pd.DataFrame(rows); S_.to_csv(OUT / "Fig6de_stats.csv", index=False); M.to_csv(OUT / "Fig6de_per_run_metrics.csv", index=False); print(S_.round(4).to_string(index=False))
