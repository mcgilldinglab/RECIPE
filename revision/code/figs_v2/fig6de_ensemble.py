"""10 Dec 2026 (user: scRNA-seq Fig. 6 panels from split 6, mean of training seeds 0 / 8 / 15, one point per cell x gene, original colours).
Gene-level split run results/scrna_genesplit/split_s<S>/fig6de_pairs/seed<t>/seed<t>_<scenario>_all.csv (same pair order for every seed:
checked); prediction = mean of the seeds' predictions; drawn with the author's plot_scatter_with_marginals (as the published Fig. 6d/e).
Usage: fig6de_ensemble.py OUT_DIR SPLIT SEED [SEED ...]"""
import sys
from pathlib import Path
import matplotlib as mpl
from matplotlib import font_manager
import numpy as np, pandas as pd

R = Path("/lustre10/scratch/luyingsu/recipe"); KIT = R / "from_A_scRNA_knn_20261030"; IN = R / "revision/server_b/results/scrna_genesplit"
OUT, S, SEEDS = Path(sys.argv[1]), int(sys.argv[2]), [int(s) for s in sys.argv[3:]]; OUT.mkdir(parents=True, exist_ok=True)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
sys.path.insert(0, str(KIT)); sys.path.insert(0, str(KIT / "codex_runs"))
import plot_c10_svec_phase3_test_scatter_20260405 as A  # noqa: E402
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["font.family"] = "sans-serif"; mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans"]
PANELS = [("Fig6d_SVEC", "svec_on_svec_test", "SVEC", "SVEC"), ("Fig6d_C10", "c10_on_c10_test", "C10", "C10"),
          ("Fig6e_SVEC_to_C10_unseen", "svec_model_on_c10_test", "SVEC", "C10"), ("Fig6e_C10_to_SVEC_unseen", "c10_model_on_svec_test", "C10", "SVEC")]
rows = []
for name, sc, src, tgt in PANELS:
    T = [pd.read_csv(IN / f"split_s{S}/fig6de_pairs/seed{t}/seed{t}_{sc}_all.csv") for t in SEEDS]
    assert all(np.allclose(t.real.to_numpy(), T[0].real.to_numpy()) for t in T), f"pair order differs between seeds ({sc})"
    x = T[0].real.to_numpy(float); y = np.mean([t.pred.to_numpy(float) for t in T], 0); met = A.safe_metrics(x, y)
    A.plot_scatter_with_marginals(x, y, met, f"Real protein expression of {tgt}", f"Predicted protein expression\nby {src} model", OUT / f"{name}.pdf")
    rows.append({"panel": name, "scenario": sc, "split": S, "seeds": "/".join(map(str, SEEDS)), "n_points": len(x), **met,
                 **{f"pearson_r_seed{t}": np.corrcoef(x, tt.pred.to_numpy(float))[0, 1] for t, tt in zip(SEEDS, T)}})
D = pd.DataFrame(rows); D.to_csv(OUT / "Fig6de_stats.csv", index=False); print(D.round(4).to_string(index=False))
