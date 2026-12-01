"""T18 (30 Nov, user: letter figures on the Figure 6 workflow): Supplementary Fig. S13a (number of neighbours k of the per-cell gene kNN graph)
on the chain of the revised Figure 6: stage-1 z from the fine-tuned model of scold_s15 (phase-0 seed 15, original single-cell network
RECIPE/data/networks/single_cell_transfer_ppi.csv, corrected fraction pausing; exactly as b2_fig6_chain_v3.py computes z), stage 2 = b2_sc_stage2
(train_stage2 / predict_all) with k = 3, 5, 7, 10, 15 and the seeds of the published analysis (12, 123, 8); restart rule of chain v3 (seed + 1000
if the last test R^2 < 0 or the matrix collapses). Metrics: pseudo-bulk of the Rich cells vs bulk on the held-out genes (b2.pseudobulk_metrics).
Usage: s13a_knn_scold.py OUT_DIR"""
import sys
from pathlib import Path
import pandas as pd, torch
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/round2"); sys.path.insert(0, "/scratch/luyingsu/recipe/RECIPE/src")
import b2_sc_stage2 as b2  # noqa: E402
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
R = Path("/scratch/luyingsu/recipe")
sd = torch.load(R / "revision/server_b/results/round2_b2/fig6_chain_v3/scold_s15/scold_s15_finetuned.pth", map_location="cpu")
Z = b2.stage1_z({k: v.cpu() for k, v in sd.items()}, b2.normalize_like_notebook(b2.raw), R / "RECIPE/data/networks/single_cell_transfer_ppi.csv", remap=True, pause_mode="corrected")
expv = b2.expn.T.to_numpy(); rows = []
for k in (3, 5, 7, 10, 15):
    for s in (12, 123, 8):
        m, info = b2.train_stage2(s, Z, expv, k=k); P = b2.predict_all(m, Z, expv, k=k); info["restarted"] = False
        if info["last_test_r2"] < 0 or b2.collapsed(P):
            m, info = b2.train_stage2(s + 1000, Z, expv, k=k); P = b2.predict_all(m, Z, expv, k=k); info["restarted"] = True
        info.update({"k": k, "seed": s, "collapsed": b2.collapsed(P), **b2.pseudobulk_metrics(P)}); rows.append(info); print(info, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "knn_stage2.csv", index=False)
print("done")
