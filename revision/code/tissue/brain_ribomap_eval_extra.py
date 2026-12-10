"""7 Dec: control for brain_ribomap_eval.py 'level r': how much of the per-type level correlation needs cell-type information?
Per type, Pearson over test genes (isolated / cultured truth) of
  RECIPE type mean (as in the main eval) | RECIPE all-cell mean used for every type (no cell-type information) |
  raw RIBOmap type mean | raw RIBOmap all-cell mean | measured whole-brain proteome (Sharma 'Brain SingleShot Q'; the label, held out
  of training for these test genes) used for every type.
Usage: brain_ribomap_eval_extra.py OUT_DIR"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr
D = Path(sys.argv[1]); sys.argv = [sys.argv[0], str(D)]
src = open(Path(__file__).with_name("brain_ribomap_eval.py")).read().split("cen = lambda")[0]  # reuse loading / truth construction
exec(compile(src, "brain_ribomap_eval.py", "exec"))  # defines G, C, raw, ct, TYPES, METH, TR, norm
rows = []
Rn = norm(raw); allraw = np.log2(Rn.mean(1) + 0.1 * np.median(Rn.mean(1)[Rn.mean(1) > 0]))
for f in sorted(glob.glob(str(D / "prediction_seed*.npy"))):
    s = Path(f).stem.replace("prediction_seed", ""); P = np.maximum(np.exp2(np.load(f).astype(np.float64)) - 1, 0).T; allrec = np.log2(P.mean(1) + 1e-3)
    for tk, T in TR.items():
        m = G.split.eq("test").to_numpy() & T.notna().all(1).to_numpy()
        for t in TYPES:
            y = T[m][t].to_numpy()
            rows.append({"truth": tk, "seed": s, "type": t, "n": int(m.sum()),
                         "RECIPE_type_mean": pearsonr(METH[f"RECIPE seed {s}"][m][t], y)[0], "RECIPE_all_cells": pearsonr(allrec[m], y)[0],
                         "RIBOmap_type_mean": pearsonr(METH["RIBOmap (raw)"][m][t], y)[0], "RIBOmap_all_cells": pearsonr(allraw[m], y)[0],
                         "whole_brain_proteome": pearsonr(np.log2(G.label[m].to_numpy()), y)[0]})
X = pd.DataFrame(rows); X.to_csv(D / "eval/level_control.csv", index=False); pd.set_option("display.width", 220)
print(X.groupby(["truth", "type"])[["RECIPE_type_mean", "RECIPE_all_cells", "RIBOmap_type_mean", "RIBOmap_all_cells", "whole_brain_proteome"]].mean().round(3).to_string())
