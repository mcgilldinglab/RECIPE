"""12 Dec: final Fig 7 / S7 benchmark table, every method on the same 10 gene splits (3 4 6 10 13 14 17 18 19 20) and the same
10 seeds (0 6 7 8 12 15 24 42 48 123). Held-out (test) gene r of the Rich pseudo-bulk; per split = mean over seeds (scTranslator: also the
10-seed ensemble). Paired vs RECIPE (r4L1): mean difference, splits RECIPE better, Wilcoxon signed-rank P.
Inputs
  RECIPE r4L1, no-model, 3-feature linear base : results/confirm_new_splits_r4L1/summary/per_split.csv
  ablation no-PPI base                         : results/confirm_new_splits_r4L1_noppi/summary/per_split.csv (+ per_run.csv)
  ablation no-head (base + lambda*Ribo dev)    : results/confirm_new_splits_r4L1/ablation_nohead/s*/fig6_stats/fig6_stats_nohead_s*.csv
  expression-only baselines, 10 seeds          : results/confirm_new_splits/baselines_10seeds/s*/{percell,gene}/*_runs.csv
                                                 (SVM percell: seeds of job 28994133 + missing seeds of 29022060, see README)
  scTranslator author protocol, 10 seeds       : results/fig7_bench/sctranslator_author/merged_per_split.csv
Outputs: results/fig7_bench/final/{per_split,overall,downstream}.csv"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

SB = Path("/lustre10/scratch/luyingsu/recipe/revision/server_b/results"); OUT = SB / "fig7_bench/final"; OUT.mkdir(parents=True, exist_ok=True)
SPLITS = [3, 4, 6, 10, 13, 14, 17, 18, 19, 20]
B8 = ["6b_1_pred_p", "6b_2_pred_p", "6b_3_pred_p", "6c_1_pred_p", "6c_2_pred_p", "6c_3_pred_p", "S6_Arg_set_pred_p", "S6_Leu_set_pred_p"]

full = pd.read_csv(SB / "confirm_new_splits_r4L1/summary/per_split.csv").set_index("split")
nop = pd.read_csv(SB / "confirm_new_splits_r4L1_noppi/summary/per_split.csv").set_index("split")
sct = pd.read_csv(SB / "fig7_bench/sctranslator_author/merged_per_split.csv").set_index("split")
T = pd.DataFrame(index=pd.Index(SPLITS, name="split"))
T["RECIPE"] = full.recipe_r; T["RECIPE_noPPI"] = nop.recipe_r
T["NoModel"] = full.nomodel_r; T["LinearBase3"] = full.linear_base_r

down = []
for S in SPLITS:
    st = pd.read_csv(SB / f"confirm_new_splits_r4L1/ablation_nohead/s{S}/fig6_stats/fig6_stats_nohead_s{S}.csv").iloc[0]
    fc = pd.read_csv(SB / f"confirm_new_splits_r4L1/ablation_nohead/s{S}/fc/Fig6bc_fold_change_stats.csv")
    T.loc[S, "RECIPE_noHead"] = st["6a_heldout_r"]
    down.append({"model": "noHead", "split": S, "seed": np.nan, "n8": int((st[B8] < 0.05).sum()), "all8": bool((st[B8] < 0.05).all()),
                 "fc_r_Arg": fc.loc[fc.panel == "6b_heldout", "pred_r"].iloc[0], "fc_r_Leu": fc.loc[fc.panel == "6c_heldout", "pred_r"].iloc[0]})
    for lv in ("percell", "gene"):
        for f in sorted((SB / f"confirm_new_splits/baselines_10seeds/s{S}/{lv}").glob("*_runs.csv")):
            if "firstjob" in f.name: continue
            b = pd.read_csv(f); m = b.method.iloc[0]
            if m == "NoModel": continue                       # identical to NoModel above (deterministic, 1 run)
            assert m == "NoModel" or b.seed.nunique() == 10, (f, b.seed.nunique())
            T.loc[S, f"{m}_{lv}"] = b.test_pearson.mean()
T["scTranslator_ens10"] = sct.final_ens10_r; T["scTranslator_valbest_ens10"] = sct.valbest_ens10_r
T["scTranslator_mean_seed"] = sct.final_mean_seed_r; T["scTranslator_zeroshot_ens10"] = sct.zeroshot_ens10_r
T.to_csv(OUT / "per_split.csv")

ov = []
for c in T.columns:
    v = T[c]; row = {"method": c, "n_splits": int(v.notna().sum()), "mean": v.mean(), "sd": v.std()}
    if c != "RECIPE":
        d = T.RECIPE - v
        row.update({"recipe_minus": d.mean(), "recipe_better_splits": int((d > 0).sum()), "wilcoxon_P": wilcoxon(d).pvalue})
    ov.append(row)
ov = pd.DataFrame(ov); ov.to_csv(OUT / "overall.csv", index=False)

for tag, root in (("full", "confirm_new_splits_r4L1"), ("noPPI", "confirm_new_splits_r4L1_noppi")):
    r = pd.read_csv(SB / f"{root}/summary/per_run.csv")
    for _, x in r.iterrows():
        down.append({"model": tag, "split": x.split, "seed": x.seed, "n8": x.n8, "all8": x.all8, "fc_r_Arg": x.get("fc_r_Arg"), "fc_r_Leu": x.get("fc_r_Leu")})
D = pd.DataFrame(down); D.to_csv(OUT / "downstream.csv", index=False)
pd.set_option("display.width", 200)
print(ov.round(4).to_string(index=False))
print(D.groupby("model")[["all8", "fc_r_Arg", "fc_r_Leu"]].agg(["mean", "count"]).round(3))
