"""9 Dec 2026 (user: scRNA-seq Fig. 6d/e with one point per gene; split 5). Reads results/scrna_genesplit/pergene/pergene_points_s<S>_<scenario>.csv
(code/scrna_split/pergene_r.py: truth and prediction averaged over the target condition's cells; identical truth rows of one gene merged)
and draws the four panels with the author's plot_scatter_with_marginals (as the earlier Fig. 6d/e).
Usage: fig6de_pergene.py OUT_DIR SPLIT COLUMN   (COLUMN = pred_ensemble | pred_seed<t> | rna_mean_log1p_cp10k)"""
import sys
from pathlib import Path
import matplotlib as mpl
from matplotlib import font_manager
import pandas as pd

R = Path("/lustre10/scratch/luyingsu/recipe"); KIT = R / "from_A_scRNA_knn_20261030"; IN = R / "revision/server_b/results/scrna_genesplit/pergene"
OUT, S, COL = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; OUT.mkdir(parents=True, exist_ok=True)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
sys.path.insert(0, str(KIT)); sys.path.insert(0, str(KIT / "codex_runs"))
import plot_c10_svec_phase3_test_scatter_20260405 as A  # noqa: E402
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["font.family"] = "sans-serif"; mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans"]
PANELS = [("Fig6d_SVEC", "svec_on_svec_test", "SVEC", "SVEC"), ("Fig6d_C10", "c10_on_c10_test", "C10", "C10"),
          ("Fig6e_SVEC_to_C10_unseen", "svec_model_on_c10_test", "SVEC", "C10"), ("Fig6e_C10_to_SVEC_unseen", "c10_model_on_svec_test", "C10", "SVEC")]
rows = []
for name, sc, src, tgt in PANELS:
    t = pd.read_csv(IN / f"pergene_points_s{S}_{sc}.csv"); x, y = t.real.to_numpy(float), t[COL].to_numpy(float); met = A.safe_metrics(x, y)
    ylab = f"Predicted protein expression\nby {src} model" if COL != "rna_mean_log1p_cp10k" else f"RNA expression of {tgt}"
    A.plot_scatter_with_marginals(x, y, met, f"Real protein expression of {tgt}\n(mean over cells, one point per gene)", ylab, OUT / f"{name}.pdf")
    rows.append({"panel": name, "scenario": sc, "split": S, "prediction": COL, "n_genes": len(t), **met})
D = pd.DataFrame(rows); D.to_csv(OUT / "Fig6de_pergene_stats.csv", index=False); print(D.round(4).to_string(index=False))
