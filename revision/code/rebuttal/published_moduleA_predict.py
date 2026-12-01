"""T18 (8 Nov, user: back to the published pausing columns): the PUBLISHED Module A checkpoints ('241103预测未知...best_models<s>[ms].pth',
old unknown PPI, trained on NC with the published NC pausing column) evaluated with RECIPE_PAUSE=original_mousekd (human: published columns;
mouse: published NC, KD = C18-KD). Writes, in the layout of run_moduleA_oldppi_nckd.py / oldppi_moduleA_predict.py:
OUT/<sp>/seed<s>/{model.pth (copy), predictions.csv (notebook split of seed s; y_true / recipe / ribo_raw for NC and KD), metrics.json}
and PRED/<sp>/seed<s>/<sp>_limma_A_pub{,_medianaligned}.csv (replicate predictions rNC1/rNC2/rKD1/rKD2, limma 2 vs 2).
Usage: published_moduleA_predict.py SPECIES SEED"""
import json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
os.environ["RECIPE_PPI"] = "published"; os.environ["RECIPE_PAUSE"] = "original_mousekd"
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_reruns")
import common.recipe_bulk_core as core  # noqa: E402
from common.recipe_bulk_core import MODEL_DIR, NeuralGraph, load_species, log2_median, notebook_split, predict, regression_metrics  # noqa: E402
sp, seed = sys.argv[1], int(sys.argv[2]); B = Path("/scratch/luyingsu/recipe/revision/server_b/results")
OUT = B / "v2_reruns/pausefix/moduleA_published_orig" / sp / f"seed{seed}"; PRED = B / "fig3_published_orig" / sp / f"seed{seed}"
OUT.mkdir(parents=True, exist_ok=False); PRED.mkdir(parents=True, exist_ok=False); core.CACHE_DIR = PRED / "cache"
ck = MODEL_DIR / f"241103预测未知cpmlog1p均一化e_200best_models{seed}{'ms' if sp == 'mouse' else ''}.pth"; shutil.copy2(ck, OUT / "model.pth")
sd = load_species(sp); df = sd.df; n = len(df); m = NeuralGraph(); m.load_state_dict(torch.load(ck, map_location="cpu")); m.eval()
tr, va, te = notebook_split(n, seed); split = np.full(n, "train", dtype=object); split[va], split[te] = "val", "test"
pdf = pd.DataFrame({"transcript_id": df["transcript_id"], "split": split}); met = {"species": sp, "seed": seed, "checkpoint": str(ck), "pause": "original_mousekd", "eval": {}}
for cond, g in (("NC", sd.nc), ("KD", sd.kd)):
    y = g.y.view(-1).numpy(); x = g.x.view(-1).numpy(); p = predict(m, g, torch.device("cpu"))
    pdf[f"y_true_{cond}"], pdf[f"recipe_{cond}"], pdf[f"ribo_raw_{cond}"] = y, p, x
    met["eval"][cond] = {"test": {"recipe": regression_metrics(y[te], p[te]), "ribo_raw": regression_metrics(x[te], y[te])}}
pdf.to_csv(OUT / "predictions.csv", index=False); (OUT / "metrics.json").write_text(json.dumps(met, indent=2, default=float))
tid = df["transcript_id"].astype(str).str.split(".").str[0]; P = {}
for rep in ("rNC1", "rNC2", "rKD1", "rKD2"):
    g = (sd.kd if "KD" in rep else sd.nc).clone(); g.x = torch.tensor(log2_median(df[[rep]].values), dtype=torch.float32).view(-1, 1)
    P[rep.replace("r", "", 1)] = predict(m, g, torch.device("cpu"))
P = pd.DataFrame(P, index=tid)[["NC1", "NC2", "KD1", "KD2"]]
LIM = "/scratch/luyingsu/recipe/revision/server_b/code/rebuttal/r5c2_limma2.R"
for tag, X in (("A_pub", P), ("A_pub_medianaligned", P - P.median())):
    X.to_csv(PRED / f"{sp}_limma_{tag}.input.csv")
    subprocess.run(["bash", "-lc", f"module load gcc/12.3 r/4.4.0 r-bundle-bioconductor/3.20 >/dev/null 2>&1; Rscript {LIM} {PRED}/{sp}_limma_{tag}.input.csv A,A,B,B {PRED}/{sp}_limma_{tag}.csv"], check=True)
print(sp, seed, "test r NC %.4f KD %.4f" % (met["eval"]["NC"]["test"]["recipe"]["pearson"], met["eval"]["KD"]["test"]["recipe"]["pearson"]), flush=True)
