# T18 copy (9 Nov, user): predictions / limma of moduleA_retrain_orig (published pausing columns, mouse KD = C18-KD).
"""T18 (8 Nov, user): replicate-level predictions of Module A (Fig. 3, reference design) trained on the old unknown PPI with the relabelled
human pausing (run_moduleA_oldppi_nckd.py), as log2fc_concordance.py does for A_v2_seed8: each Ribo-seq replicate (rNC1, rNC2 with NC
pausing; rKD1, rKD2 with KD pausing) fed to the model on the graphs of load_species (old PPI, no extra self loops, default sequence file),
all proteins; limma KD vs NC (2 vs 2, r5c2_limma2.R) on the raw and median-aligned predictions.
Usage: oldppi_moduleA_predict.py SPECIES SEED OUT_DIR"""
import os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
os.environ["RECIPE_PPI"] = "published"; os.environ["RECIPE_PAUSE"] = "original_mousekd"
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_reruns")
import common.recipe_bulk_core as core  # noqa: E402
from common.recipe_bulk_core import NeuralGraph, load_species, log2_median, predict  # noqa: E402
sp, seed, OUT = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True); core.CACHE_DIR = OUT / "cache"
MP = Path(f"/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix/moduleA_retrain_orig/{sp}/seed{seed}/model.pth")
LIM = "/scratch/luyingsu/recipe/revision/server_b/code/rebuttal/r5c2_limma2.R"
sd = load_species(sp); df = sd.df; tid = df["transcript_id"].astype(str).str.split(".").str[0]
m = NeuralGraph(); m.load_state_dict(torch.load(MP, map_location="cpu"))
P = {}
for rep in ("rNC1", "rNC2", "rKD1", "rKD2"):
    g = (sd.kd if "KD" in rep else sd.nc).clone(); g.x = torch.tensor(log2_median(df[[rep]].values), dtype=torch.float32).view(-1, 1)
    P[rep.replace("r", "", 1)] = predict(m, g, torch.device("cpu"))
P = pd.DataFrame(P, index=tid)[["NC1", "NC2", "KD1", "KD2"]]
for tag, X in (("A_oldppi", P), ("A_oldppi_medianaligned", P - P.median())):
    X.to_csv(OUT / f"{sp}_limma_{tag}.input.csv")
    subprocess.run(["bash", "-lc", f"module load gcc/12.3 r/4.4.0 r-bundle-bioconductor/3.20 >/dev/null 2>&1; Rscript {LIM} {OUT}/{sp}_limma_{tag}.input.csv A,A,B,B {OUT}/{sp}_limma_{tag}.csv"], check=True)
from scipy.stats import pearsonr
print(sp, seed, "KD r (rKD2 -> KD3, all proteins) = %.4f" % pearsonr(P.KD2, log2_median(df[["KD3"]].values).ravel())[0], flush=True)
