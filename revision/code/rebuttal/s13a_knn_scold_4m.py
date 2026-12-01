"""T18 (30 Nov): Supplementary Fig. S13a with the four letter metrics. Copy of s13a_knn_scold.py (scold_s15 chain of the revised Figure 6,
original single-cell network, corrected pausing; stage 2 with k = 3, 5, 7, 10, 15; seeds 12, 123, 8; restart rule of chain v3) that also
scores the held-out genes as sc_v2_four_metrics.py did for the v8 panel: Rich-cell gene means of the last epoch vs the stage-2 target
(507 test genes), R^2, Pearson r, Spearman r, cosine similarity; plus the pseudo-bulk metrics. Usage: s13a_knn_scold_4m.py OUT_DIR"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import pearsonr, spearmanr
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/round2"); sys.path.insert(0, "/scratch/luyingsu/recipe/RECIPE/src")
import b2_sc_stage2 as b2  # noqa: E402
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
R = Path("/scratch/luyingsu/recipe")
sd = torch.load(R / "revision/server_b/results/round2_b2/fig6_chain_v3/scold_s15/scold_s15_finetuned.pth", map_location="cpu")
Z = b2.stage1_z({k: v.cpu() for k, v in sd.items()}, b2.normalize_like_notebook(b2.raw), R / "RECIPE/data/networks/single_cell_transfer_ppi.csv", remap=True, pause_mode="corrected")
expv = b2.expn.T.to_numpy(); rows = []


def run(seed, k):
    m, info = b2.train_stage2(seed, Z, expv, k=k)
    bte = b2.knn_batch(expv, Z, b2.test_g, k)
    with torch.no_grad():
        tp, tu = b2.gene_mean(m(bte.x, bte.edge_index), bte)
    y, p = b2.Y[tu].cpu().numpy(), tp.cpu().numpy(); const = float(np.std(p)) < 1e-6
    info.update({"n_test_genes": len(y), "r2": b2.r2(b2.Y[tu], tp), "pearson": np.nan if const else pearsonr(y, p)[0],
                 "spearman": np.nan if const else spearmanr(y, p)[0], "cosine": float(y @ p / (np.linalg.norm(y) * np.linalg.norm(p) + 1e-12))})
    del bte; torch.cuda.empty_cache()
    return m, info


for k in (3, 5, 7, 10, 15):
    for s in (12, 123, 8):
        m, info = run(s, k); P = b2.predict_all(m, Z, expv, k=k); info["restarted"] = False
        if info["last_test_r2"] < 0 or b2.collapsed(P):
            m, info = run(s + 1000, k); P = b2.predict_all(m, Z, expv, k=k); info["restarted"] = True
        info.update({"k": k, "seed": s, "collapsed": b2.collapsed(P), **b2.pseudobulk_metrics(P)}); rows.append(info); print(info, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "knn_stage2_four_metrics.csv", index=False)
        del m, P; torch.cuda.empty_cache()
print("done")
