"""T18 (2 Dec, user: "多尝试一些seed, 看看哪个seed下游出图的效果最好"): one table of every unified-split single-cell run (20 phase-0 seeds x 10
stage-2 seeds, chain v4) with
  selection metrics (no test genes): phase-0 validation R^2 (run_module_d summary), stage-1 fine-tuning best validation R^2, stage-2 best
  validation R^2;
  downstream metrics: Fig. 6a / 7f test-gene pseudo-bulk Pearson r (507 genes, = stage-2 test_r2_at_best_val companion) and the six one-sided
  Wilcoxon P of Fig. 6b/c (fig6_predp_scan.py output).
Two rankings, both written:
  A (pre-specified, recommended): phase-0 seed by stage-1 validation R^2, stage-2 seed by stage-2 validation R^2;
  B (downstream, as requested): runs with all six Fig. 6b/c P < 0.05, ordered by the largest of the six P.
The fixed choices made before this rerun (Fig. 6 = phase-0 15 / stage-2 15; Fig. 7f = stage-2 0 8 12 24 48) are flagged.
Usage: rank_usplit_runs.py PREDP_CSV OUT_DIR"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

B = Path("/scratch/luyingsu/recipe/revision/server_b"); predp, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
T = B / "deliverables_round2/tables/b2/fig6_chain_v4_usplit"; P0 = B / "results/sc_usplit"
rows = []
for f in sorted(T.glob("scu_s*_stage2.csv")):
    S = int(f.stem.split("_s")[1].split("_")[0]); d = pd.read_csv(f)
    hist = pd.read_csv(T / f"scu_s{S}_finetune_history.csv"); ft_val = hist.val_r2.max()
    summ = next((P0 / f"phase0_s{S}").rglob("*summary*.json"), None); p0_val = np.nan
    if summ is not None:
        js = json.load(open(summ)); sl = js.get("self_learning") or {}
        p0_val = (sl.get("final_val_metrics") or sl.get("val_metrics") or {}).get("r2", np.nan) if isinstance(sl, dict) else np.nan
    for _, r in d.iterrows():
        # 3 Dec fix: a restarted run is trained with seed + 1000 but its matrix is saved as seed<s> (chain v4: save_mat(..., f"seed{s}")),
        # so join on the requested seed s; before this fix the 32 restarted runs were dropped from the rankings.
        restarted = str(r.restarted).strip().lower() in ("true", "1")
        s_req = int(r.seed) - 1000 if restarted else int(r.seed)
        rows.append({"phase0_seed": S, "stage2_seed": s_req, "seed_trained": int(r.seed), "run": f"scu_s{S}/seed{s_req}", "restarted": restarted, "collapsed": r.collapsed,
                     "phase0_val_r2": p0_val, "finetune_best_val_r2": ft_val, "stage2_best_val_r2": r.best_val_r2,
                     "stage2_test_r2": r.test_r2_at_best_val, "pseudobulk_vs_NC3_test_r": r.get("pseudobulk_vs_NC3_test_r", np.nan)})
R = pd.DataFrame(rows)
D = pd.read_csv(predp); pc = [c for c in D.columns if c.endswith("pred_p")]
D["max_p"] = D[pc].max(1); D["n_sig_6bc"] = (D[pc] < 0.05).sum(1)
R = R.merge(D[["run", "6a_all_r", "6a_heldout_r", "max_p", "n_sig_6bc"] + pc], on="run", how="left")
R["prespecified"] = np.where((R.phase0_seed == 15) & (R.stage2_seed == 15), "Fig6", np.where((R.phase0_seed == 15) & R.stage2_seed.isin([0, 8, 12, 24, 48]), "Fig7f", ""))
R.to_csv(OUT / "usplit_all_runs.csv", index=False)
# ranking A: validation only
best_p0 = R.groupby("phase0_seed").finetune_best_val_r2.first().idxmax()
A = R[(R.phase0_seed == best_p0) & ~R.collapsed.astype(bool)].sort_values("stage2_best_val_r2", ascending=False)
A.to_csv(OUT / "ranking_A_validation.csv", index=False)
# ranking B: downstream
Bk = R[(R.n_sig_6bc == 6) & ~R.collapsed.astype(bool)].sort_values("max_p")
Bk.to_csv(OUT / "ranking_B_downstream.csv", index=False)
pd.set_option("display.width", 250)
print("runs:", len(R), "| phase-0 seeds:", R.phase0_seed.nunique(), "| collapsed:", int(R.collapsed.astype(bool).sum()))
print("\nacross all runs (median [min, max]):")
for c in ("stage2_best_val_r2", "stage2_test_r2", "6a_heldout_r", "max_p"):
    print(f"  {c}: {R[c].median():.3g} [{R[c].min():.3g}, {R[c].max():.3g}]")
print(f"  runs with all six Fig. 6b/c P < 0.05: {int((R.n_sig_6bc == 6).sum())} / {len(R)}")
print(f"\nA: best phase-0 seed by fine-tuning validation R2 = {best_p0}; top stage-2 seeds:")
print(A.head(5)[["run", "finetune_best_val_r2", "stage2_best_val_r2", "6a_heldout_r", "n_sig_6bc", "max_p"]].to_string(index=False))
print("\nB: downstream (all six P < 0.05, smallest max P):")
print(Bk.head(8)[["run", "finetune_best_val_r2", "stage2_best_val_r2", "6a_heldout_r", "n_sig_6bc", "max_p"]].to_string(index=False))
print("\npre-specified runs:"); print(R[R.prespecified != ""][["run", "prespecified", "stage2_best_val_r2", "6a_heldout_r", "n_sig_6bc", "max_p"]].to_string(index=False))
