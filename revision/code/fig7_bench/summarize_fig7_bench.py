"""Fig. 7f candidate baselines on RECIPE's gene splits, next to the existing RECIPE / baseline numbers.

RiboNN (published human multi-task TE model, HEK293T output): gene-level OLS fitted on the training genes, evaluated on the test genes
(Pearson r of prediction vs y = log2(NC3/median+1)); features: TE alone; Rich pseudo-bulk of the libsize input + TE; pseudo-bulk +
detection fraction + TE; and the same without TE (reference). Genes without a RiboNN prediction get the training-gene mean TE (and a flag
column is not used). scTranslator: results/fig7_bench/sctranslator/split<S>_seed<seed>/result.json (r on covered test genes), with the
NoModel r on the same covered genes for reference. RECIPE / existing baselines: results/confirm_new_splits/summary/per_split.csv.
env: SPLITS (default: the 10 confirmation splits)
"""
import os, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr

ROOT = Path("/lustre10/scratch/luyingsu/recipe"); D = ROOT / "github_RECIPE_r3/RECIPE/data"; R = ROOT / "revision/server_b/results"
OUT = R / "fig7_bench"; OUT.mkdir(parents=True, exist_ok=True)
SPLITS = [int(x) for x in os.environ.get("SPLITS", "3 4 6 10 13 14 17 18 19 20").split()]
strip = lambda ids: pd.Index(ids).astype(str).str.split(".").str[0]

expn = pd.read_csv(D / "single_cell/expression_raw.csv", index_col=0).fillna(0); genes, cells = strip(expn.index), expn.columns
meta = pd.read_csv(D / "single_cell/metadata.csv", index_col=0); meta = meta[~meta.index.duplicated()]
ref = meta.reindex(cells)["fraction"].to_numpy() == "Rich"
prot = pd.read_csv(D / "pausing/cds_annotations.csv"); prot["tx"] = strip(prot["transcript_id_x"])
raw = prot.drop_duplicates("tx").set_index("tx")["NC3"].reindex(genes).fillna(0).to_numpy(float)
hr = pd.read_csv(D / "bulk/human_reference.csv"); y = np.log2(raw / np.median(hr["NC3"].values) + 1)
C = np.clip(expn.to_numpy(np.float64), 0, None); tot = C.sum(0); L = C / np.where(tot > 0, tot, 1.0) * np.median(tot[tot > 0])
refg = np.isin(np.asarray(genes), strip(hr.transcript_id).to_numpy())
X = np.log2(L / float(np.median(L[refg][:, ref].mean(1))) + 1.0)
pb = X[:, ref].mean(1); det = (C > 0).mean(1)

te_tab = pd.read_csv(R / "fig7_bench/ribonn/ribonn_predicted_TE.csv").set_index("tx_id")
te_raw = te_tab["predicted_TE_HEK293T"].reindex(genes).to_numpy(); has_te = ~np.isnan(te_raw)

def split_of(S):
    f = D / f"splits/single_cell_split_rs{S}.csv"
    f = f if f.exists() else R / f"sc_unified_split/single_cell_split_rs{S}.csv"
    s = pd.read_csv(f); assert (strip(s.transcript_id) == genes).all(); sp = s.split.to_numpy()
    return [np.where(sp == k)[0] for k in ("train", "val", "test")]

def ols_r(feats, tr, te):
    A = np.column_stack([np.ones(len(genes))] + feats)
    b = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]; return float(pearsonr(y[te], A[te] @ b)[0])

per = pd.read_csv(R / "confirm_new_splits/summary/per_split.csv").set_index("split") if (R / "confirm_new_splits/summary/per_split.csv").exists() else None
rows = []
for S in SPLITS:
    tr, va, te = split_of(S)
    te_f = np.where(has_te, te_raw, np.nanmean(te_raw[tr]))
    r = {"split": S, "n_test": len(te), "test_with_TE": int(has_te[te].sum()),
         "NoModel_r": float(pearsonr(y[te], pb[te])[0]),
         "RiboNN_TE_only_r": ols_r([te_f], tr, te),
         "RiboNN_TE_only_r_TEgenes": ols_r([te_f], tr[has_te[tr]], te[has_te[te]]),
         "OLS_ribo_r": ols_r([pb], tr, te), "OLS_ribo_TE_r": ols_r([pb, te_f], tr, te),
         "OLS_ribo_det_r": ols_r([pb, det], tr, te), "OLS_ribo_det_TE_r": ols_r([pb, det, te_f], tr, te)}
    for tag, sub in (("scTranslator", "sctranslator_stage2_single-cell_scTranslator"), ("scTranslator2M", "sctranslator_scTranslator_2M")):
        sct = sorted((R / "fig7_bench" / sub).glob(f"split{S}_seed*/result.json"))
        if not sct: continue
        js = [json.load(open(f)) for f in sct]
        r.update({f"{tag}_ft_r": float(np.mean([j["test_pearson"] for j in js])), f"{tag}_zeroshot_r": float(np.mean([j["zeroshot_test_pearson"] for j in js])),
                  f"{tag}_n_seeds": len(js), f"{tag}_n_test_covered": js[0]["n_test_covered"]})
        cov = pd.read_csv(sct[0].parent / "test_pred.csv").transcript_id.astype(str)
        ci = np.where(np.isin(np.asarray(genes), cov.to_numpy()))[0]; r[f"NoModel_r_on_{tag}_genes"] = float(pearsonr(y[ci], pb[ci])[0])
    if per is not None and S in per.index:
        r.update({f"existing_{k}": v for k, v in per.loc[S].items()})
    rows.append(r)
df = pd.DataFrame(rows); df.to_csv(OUT / "fig7_bench_per_split.csv", index=False)
num = df.drop(columns=["split"]).select_dtypes("number")
summ = pd.DataFrame({"mean": num.mean(), "sd": num.std(), "n": num.notna().sum()}); summ.to_csv(OUT / "fig7_bench_overall.csv")
pd.set_option("display.width", 200); print(summ.round(4).to_string())
