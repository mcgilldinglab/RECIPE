# T18 copy (27 Nov, user): self loops as the notebook (existing ones kept, one added per node), model from
# moduleB_full_oldppi_nbsl.py (default OUT_NAME moduleB_oldppi_full_orig_nbsl). Otherwise identical to oldppi_moduleB_predict.py.
"""T18 (7 Nov, user): replicate-level predictions of the Module B model trained on the old 'unknown' PPI (moduleB_full_oldppi.py),
as figs_v2/log2fc_concordance_Bfull.py: each Ribo-seq replicate (rNC1, rNC2 with NC pausing; rKD1, rKD2 with KD pausing) fed to the
model (same sequence file, same PPI + one self loop per node as in training); limma KD vs NC (2 vs 2, r5c2_limma2.R) on the raw
predictions (Fig. 2 d/e use them unaligned, as the notebook) and on the median-aligned ones (S26). Measured MS limma is unchanged
(log2fc_concordance_Bfull/<sp>_limma_measured.csv). Usage: oldppi_moduleB_predict.py SPECIES SEED OUT_DIR"""
import os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch_geometric.utils import add_self_loops, remove_self_loops
os.environ["RECIPE_PPI"] = "published"
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_pausefix")
import common.recipe_bulk_core as core  # noqa: E402
from common.recipe_bulk_core import DATA_DIR, NeuralGraph, load_edge_index, load_species, log2_median, ppi_path, predict  # noqa: E402
sp, seed, OUT = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True); core.CACHE_DIR = OUT / "cache"
SEQ = {"human": "all_sequence_outputsnew7132.npy", "mouse": "all_sequence_outputsnewms7594.npy"}
MP = Path(f"/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix/{os.environ.get('OUT_NAME', 'moduleB_oldppi_full_orig_nbsl')}/{sp}/seed{seed}/model.pth")  # env OUT_NAME as moduleB_full_oldppi.py
LIM = "/scratch/luyingsu/recipe/revision/server_b/code/rebuttal/r5c2_limma2.R"
sd = load_species(sp); df = sd.df; tid = df["transcript_id"].astype(str).str.split(".").str[0]
seq = torch.tensor(np.load(DATA_DIR / SEQ[sp]), dtype=torch.float32); ei, _ = add_self_loops(load_edge_index(ppi_path(sp)))  # notebook: existing self loops kept
m = NeuralGraph(); m.load_state_dict(torch.load(MP, map_location="cpu"))
P = {}
for rep in ("rNC1", "rNC2", "rKD1", "rKD2"):
    g = (sd.kd if "KD" in rep else sd.nc).clone(); g.x = torch.tensor(log2_median(df[[rep]].values), dtype=torch.float32).view(-1, 1)
    g.seq, g.edge_index = seq, ei; P[rep.replace("r", "", 1)] = predict(m, g, torch.device("cpu"))
P = pd.DataFrame(P, index=tid)[["NC1", "NC2", "KD1", "KD2"]]
for tag, X in (("B_oldppi", P), ("B_oldppi_medianaligned", P - P.median())):
    X.to_csv(OUT / f"{sp}_limma_{tag}.input.csv")
    subprocess.run(["bash", "-lc", f"module load gcc/12.3 r/4.4.0 r-bundle-bioconductor/3.20 >/dev/null 2>&1; Rscript {LIM} {OUT}/{sp}_limma_{tag}.input.csv A,A,B,B {OUT}/{sp}_limma_{tag}.csv"], check=True)
y = log2_median(df[["KD3"]].values).ravel(); from scipy.stats import pearsonr
print(sp, "KD r (rKD2 -> KD3, all proteins) = %.4f" % pearsonr(P.KD2, y)[0], flush=True)
