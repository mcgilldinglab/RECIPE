"""6 Dec: pre-registered summary of the confirmation on 10 NEW gene splits (3 4 6 10 13 14 17 18 19 20), final single-cell model = GitHub package
v2 (main ab69476) with the translatome condition module (centring all), 10 phase-2 seeds per split.
Reported (written before any result was seen):
  gene level  : held-out-gene r of the Rich pseudo-bulk (6a) - RECIPE (mean over seeds), no-model reference (Rich pseudo-bulk of the input),
                3-feature linear base, per-cell and gene-level baselines (mean over their seeds); paired over splits (mean difference,
                splits better, Wilcoxon signed-rank P)
  downstream  : 8 tests (6b x3, 6c x3, S6c, S6d), pass rate over all runs, per test
  deprivation : held-out-protein fold change vs the AHA translatome (r, mean bias) for RECIPE and raw Ribo-seq; top-protein tests A and B
  model       : validation R^2, restarts, between-cell variance share
Outputs: results/confirm_new_splits/summary/{per_run,per_split,overall}.csv"""
import glob, json, os
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import pearsonr, wilcoxon
from sklearn.linear_model import LinearRegression

R = Path("/lustre10/scratch/luyingsu/recipe"); SB = R / "revision/server_b"; C = SB / os.environ.get("CONFIRM_DIR", "results/confirm_new_splits");  # 8 Dec: CONFIRM_DIR=results/confirm_new_splits_r4 (revised code)
OUT = C / "summary"; OUT.mkdir(parents=True, exist_ok=True)
SPLITS = (3, 4, 6, 10, 13, 14, 17, 18, 19, 20)
B8 = ["6b_1_pred_p", "6b_2_pred_p", "6b_3_pred_p", "6c_1_pred_p", "6c_2_pred_p", "6c_3_pred_p", "S6_Arg_set_pred_p", "S6_Leu_set_pred_p"]
G = R / "github_RECIPE_r3/RECIPE/data"
raw = pd.read_csv(G / "single_cell/expression_raw.csv", index_col=0).fillna(0); raw.index = raw.index.astype(str).str.split(".").str[0]
meta = pd.read_csv(G / "single_cell/metadata.csv", index_col=0); rich = (meta.fraction.reindex(raw.columns) == "Rich").to_numpy()
cds = pd.read_csv(G / "pausing/cds_annotations.csv"); cds["tx"] = cds.transcript_id_x.astype(str).str.split(".").str[0]
ref = pd.read_csv(G / "bulk/human_reference.csv")
nc3 = cds.drop_duplicates("tx").set_index("tx").NC3.reindex(raw.index).fillna(0).to_numpy(); y = np.log2(nc3 / np.median(ref.NC3) + 1)
Cn = raw.to_numpy(np.float64); tot = Cn.sum(0); Ln = Cn / np.where(tot > 0, tot, 1) * np.median(tot[tot > 0])
refg = np.isin(raw.index, ref.transcript_id.astype(str).str.split(".").str[0]); m = np.median(Ln[refg][:, rich].mean(1)); Xin = np.log2(Ln / m + 1)
pb = Xin[:, rich].mean(1); det = (Cn > 0).mean(1)
A = sp.csr_matrix((pd.read_csv(R / "RECIPE/data/networks/single_cell_transfer_ppi.csv").to_numpy(np.float32) != 0).astype(float)); A.setdiag(0); A.eliminate_zeros()

runs, splits = [], []
for S in SPLITS:
    s = pd.read_csv(SB / f"results/sc_unified_split/single_cell_split_rs{S}.csv").sort_values("node_index")
    tr, te = np.where(s.split == "train")[0], np.where(s.split == "test")[0]
    it = np.zeros(len(y)); it[tr] = 1; cnt = A @ it; nb = np.where(cnt > 0, (A @ (it * y)) / np.maximum(cnt, 1), y[tr].mean())
    F = np.column_stack([pb, det, nb]); base = LinearRegression().fit(F[tr], y[tr]).predict(F)
    row = {"split": S, "nomodel_r": pearsonr(pb[te], y[te])[0], "linear_base_r": pearsonr(base[te], y[te])[0]}
    summ = C / f"s{S}/single_cell_v2/single_cell_v2_summary.json"
    info = {r_["seed"]: r_ for r_ in json.load(open(summ))["runs"]} if summ.exists() else {}
    st = glob.glob(str(C / f"eval/s{S}/fig6_stats/fig6_stats_*.csv"))
    st = pd.read_csv(st[0]) if st else pd.DataFrame(columns=["matrix"])
    for _, r_ in st.iterrows():
        sd = int(str(r_.matrix).replace("prediction_condition_seed", "").replace("seed", ""))
        x = {"split": S, "seed": sd, "heldout_r": r_["6a_heldout_r"], "n8": int((r_[B8] < 0.05).sum()), "all8": bool((r_[B8] < 0.05).all()),
             **{c.replace("_pred_p", ""): r_[c] for c in B8}, **{k: info.get(sd, {}).get(k) for k in ("best_val_r2", "restarted", "between_cell_var_share")}}
        fc = C / f"eval/s{S}/fc_seed{sd}/Fig6bc_fold_change_stats.csv"
        if fc.exists():
            f_ = pd.read_csv(fc); h = f_[f_.panel.str.contains("heldout")].set_index("aa")
            for aa in ("Arg", "Leu"):
                x.update({f"fc_r_{aa}": h.loc[aa, "pred_r"], f"fc_bias_{aa}": h.loc[aa, "pred_mean_bias"], f"ribo_fc_r_{aa}": h.loc[aa, "ribo_r"], f"ribo_fc_bias_{aa}": h.loc[aa, "ribo_mean_bias"]})
        tp = C / f"eval/s{S}/top_seed{sd}/Fig6_top_protein_stats.csv"
        if tp.exists():
            t_ = pd.read_csv(tp).set_index("aa")
            for aa in ("Arg", "Leu"):
                x.update({f"topA_P_{aa}": t_.loc[aa, "A_pred_P"], f"topB_P_{aa}": t_.loc[aa, "B_pred_P"], f"topA_ribo_P_{aa}": t_.loc[aa, "A_ribo_P"], f"topB_ribo_P_{aa}": t_.loc[aa, "B_ribo_P"]})
        runs.append(x)
    rs = [x for x in runs if x["split"] == S]
    row["recipe_r"] = np.mean([x["heldout_r"] for x in rs]) if rs else np.nan; row["n_runs"] = len(rs)
    for f in glob.glob(str(C / f"baselines/s{S}/*/*_runs.csv")):
        b = pd.read_csv(f); row[f"{b.method.iloc[0]}_{b.level.iloc[0]}_r"] = b.test_pearson.mean()
    splits.append(row)
RUN = pd.DataFrame(runs); SPL = pd.DataFrame(splits); RUN.to_csv(OUT / "per_run.csv", index=False); SPL.to_csv(OUT / "per_split.csv", index=False)
ov = []
for c in [c for c in SPL.columns if c.endswith("_r")]:
    v = SPL[c].dropna(); row = {"quantity": c, "n_splits": len(v), "mean": v.mean(), "sd": v.std()}
    if c != "recipe_r":
        j = SPL[["recipe_r", c]].dropna(); d = j.recipe_r - j[c]
        row.update({"recipe_minus_mean": d.mean(), "recipe_better_splits": int((d > 0).sum()), "wilcoxon_P": wilcoxon(d).pvalue if len(d) >= 5 and d.abs().sum() > 0 else np.nan})
    ov.append(row)
if len(RUN):
    ov.append({"quantity": "runs passing all 8 tests", "n_splits": RUN.split.nunique(), "mean": RUN.all8.mean(), "sd": np.nan, "recipe_minus_mean": int(RUN.all8.sum()), "recipe_better_splits": len(RUN)})
    for c in [c.replace("_pred_p", "") for c in B8]:
        ov.append({"quantity": f"P<0.05 {c}", "mean": (RUN[c] < 0.05).mean()})
    for c in [c for c in RUN.columns if c.startswith(("fc_", "ribo_fc_"))]:
        ov.append({"quantity": c, "mean": RUN[c].mean(), "sd": RUN[c].std()})
    for c in [c for c in RUN.columns if c.startswith(("topA", "topB"))]:
        ov.append({"quantity": f"{c} (fraction P<0.05; median P)", "mean": (RUN[c] < 0.05).mean(), "sd": RUN[c].median()})
    for c in ("best_val_r2", "between_cell_var_share"):
        ov.append({"quantity": c, "mean": pd.to_numeric(RUN[c]).mean(), "sd": pd.to_numeric(RUN[c]).std()})
    ov.append({"quantity": "restarted runs", "mean": RUN.restarted.astype(float).sum()})
OV = pd.DataFrame(ov); OV.to_csv(OUT / "overall.csv", index=False)
pd.set_option("display.width", 250); print(OV.round(4).to_string(index=False)); print(SPL.round(3).to_string(index=False))
