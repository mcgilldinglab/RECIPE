# T18 copy (30 Nov, user: letter figures on the original network): graph = original ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_pbulk11619.csv
# (instead of the STRING v2 single-cell graph), output undetected_public_validation_oldppi_20261130. Otherwise identical to undetected_public_validation.py.
"""R5C3 (public-data part): are RECIPE predictions for proteins NOT detected in our MS supported by deep public
HEK293 proteomes?

Graph: the 11619-node HEK293T graph of the paper's single-cell section (data/bulk11619test.csv, all_sequence_outputsnewbulk11619.npy,
ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_pbulk11619.csv). 4059 nodes have our MS (NC3) = labelled; nodes whose protein
is absent from the facility report (data/081876-b1-pro.xlsx, 8282 proteins at any FDR) = 'MS-undetected'.
Inputs as Module A: x = log2(rNC2/median+1), pause = NC1 pause counts (file used by the 2504 notebook), DNABERT, PPI.
Training: labelled nodes only, split 75 / 16.7 / 8.3 (train / val for early stopping / test), seeds 0 1 8 12 48.
Public references (never used in training): OpenCell whole-cell HEK293 proteome PXD029191 (MaxQuant iBAQ, 3 replicates,
~24 fractions each) and the HEK293T DIA dilution series PXD029738 (DIA-NN, 4 / 20 / 100 / 500 ng).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Data

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.recipe_bulk_core import DATA_DIR, PROJECT_ROOT, load_edge_index, log2_median, predict, train_model  # noqa: E402

PUB = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/base/public_data_20261021")
OUT = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/base/undetected_public_validation_oldppi_20261130")
SEEDS = [0, 1, 8, 12, 48]


def build_graph():
    t = pd.read_csv(DATA_DIR / "bulk11619test.csv")
    t["tid"] = t["transcript_id"].astype(str).str.split(".").str[0]
    pz = pd.read_csv(PROJECT_ROOT / "RECIPE/data/pausing/pause_scorescdsallnewnohupNC1_38510FINAL.csv")
    pz["tid"] = pz["transcript_id_x"].astype(str).str.split(".").str[0]
    t = t.merge(pz.drop_duplicates("tid")[["tid", "High_Pause_Counts"]], on="tid", how="left")
    t["pause"] = t["High_Pause_Counts"].fillna(0)
    seq = np.load(DATA_DIR / "all_sequence_outputsnewbulk11619.npy")
    assert seq.shape[0] == len(t)
    # T18 (30 Nov): ORIGINAL 11,619-node network of the paper's single-cell section, in the order of bulk11619test.csv
    import scipy.sparse as _sp
    from torch_geometric.utils import from_scipy_sparse_matrix as _f
    _M = pd.read_csv(DATA_DIR / "ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_pbulk11619.csv", dtype=np.float32, engine="c").to_numpy()
    assert _M.shape == (len(t), len(t)), _M.shape
    ei, _ = _f(_sp.coo_matrix(_M)); del _M
    labelled = (t["NC3"] > 0).to_numpy()
    y = np.zeros(len(t), dtype=np.float32)
    y[labelled] = log2_median(t.loc[labelled, ["NC3"]].values).ravel()
    data = Data(x=torch.tensor(log2_median(t[["rNC2"]].values), dtype=torch.float32).view(-1, 1), edge_index=ei,
                y=torch.tensor(y).view(-1, 1))
    data.pause = torch.tensor(t["pause"].to_numpy(np.float32)).view(-1, 1)
    data.seq = torch.tensor(seq, dtype=torch.float32)
    report = pd.read_excel(DATA_DIR / "081876-b1-pro.xlsx", usecols=["Accession"])
    in_report = t["protein_id"].astype(str).str.split(".").str[0].isin(set(report["Accession"].str.split(".").str[0]))
    t["status"] = np.where(labelled, "measured (model label)", np.where(in_report, "in report, not a label", "MS-undetected"))
    return t, data, labelled


def public_tables():
    pg = pd.read_csv(PUB / "PXD029191/proteinGroups.txt", sep="\t", low_memory=False)
    for c in ("Reverse", "Potential contaminant", "Only identified by site"):
        pg = pg[pg[c] != "+"]
    pg = pg.dropna(subset=["Gene names"])
    ib = pg[["iBAQ HEK_1", "iBAQ HEK_2", "iBAQ HEK_3"]].replace(0, np.nan)
    pg["opencell_log2_ibaq"] = np.log2(ib).mean(axis=1)
    pg["gene"] = pg["Gene names"].str.split(";").str[0]
    opencell = pg.dropna(subset=["opencell_log2_ibaq"]).groupby("gene")["opencell_log2_ibaq"].max()
    det = {}
    for ng in (4, 20, 100, 500):
        r = pd.read_csv(PUB / f"PXD029738/DIANN_noirt_{ng}ng_fasta_report.tsv", sep="\t", usecols=["Genes", "Q.Value", "PG.Q.Value"])
        r = r[(r["Q.Value"] < 0.01) & (r["PG.Q.Value"] < 0.01)].dropna(subset=["Genes"])
        det[ng] = set(g for s in r["Genes"].astype(str) for g in s.split(";"))
    return opencell, det


def boot_spearman(a, b, rng, n=1000):
    a, b = np.asarray(a), np.asarray(b)
    point = spearmanr(a, b).statistic
    bs = [spearmanr(a[i], b[i]).statistic for i in (rng.integers(0, len(a), len(a)) for _ in range(n))]
    return {"n": int(len(a)), "spearman": float(point), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def main(device_name="cuda"):
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_name)
    t, data, labelled = build_graph()
    lab_idx = np.flatnonzero(labelled)
    preds = {}
    test_r = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(lab_idx)
        n_tr, n_va = int(round(0.75 * len(perm))), int(round(0.25 * 2 / 3 * len(perm)))
        tr, va, te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
        model, info = train_model(data, tr, va, seed=seed, device=device, patience=200)
        p = predict(model, data, device)
        preds[seed] = p
        yt = data.y.view(-1).cpu().numpy()
        test_r[seed] = {"pearson_test": float(np.corrcoef(yt[te], p[te])[0, 1]), "n_test": int(len(te)), **info}
        print(seed, test_r[seed], flush=True)
    t["recipe_pred_mean"] = np.mean([preds[s] for s in SEEDS], axis=0)
    t["recipe_pred_sd"] = np.std([preds[s] for s in SEEDS], axis=0)
    t["ribo_log2"] = data.x.view(-1).cpu().numpy()
    t["our_ms_log2"] = np.where(labelled, data.y.view(-1).cpu().numpy(), np.nan)

    opencell, det = public_tables()
    t["opencell_log2_ibaq"] = t["gene_name"].map(opencell)
    for ng, s in det.items():
        t[f"detected_dia_{ng}ng"] = t["gene_name"].isin(s)
    t.to_csv(OUT / "node_table_with_predictions.csv", index=False)

    rng = np.random.default_rng(0)
    res = {"model_test_set_within_our_MS": test_r, "counts": t["status"].value_counts().to_dict()}
    ribo_ok = t["rNC2"] > 0
    und = t[(t.status == "MS-undetected") & ribo_ok]
    mea = t[t.status == "measured (model label)"]
    res["n_undetected_with_riboseq"] = int(len(und))
    res["n_undetected_quantified_in_opencell"] = int(und["opencell_log2_ibaq"].notna().sum())
    q = und.dropna(subset=["opencell_log2_ibaq"])
    m = mea.dropna(subset=["opencell_log2_ibaq"])
    res["agreement_with_opencell"] = {
        "ceiling_our_MS_vs_opencell_measured_proteins": boot_spearman(m["our_ms_log2"], m["opencell_log2_ibaq"], rng),
        "measured_proteins_recipe": boot_spearman(m["recipe_pred_mean"], m["opencell_log2_ibaq"], rng),
        "undetected_recipe": boot_spearman(q["recipe_pred_mean"], q["opencell_log2_ibaq"], rng),
        "undetected_raw_riboseq": boot_spearman(q["ribo_log2"], q["opencell_log2_ibaq"], rng),
    }
    # detectability: among our MS-undetected proteins, is a higher prediction linked to detection by deeper MS?
    det_res = {}
    for name, flag in [("opencell_quantified", und["opencell_log2_ibaq"].notna())] + [(f"dia_{ng}ng", und[f"detected_dia_{ng}ng"]) for ng in det]:
        y = flag.astype(int).to_numpy()
        if 0 < y.sum() < len(y):
            det_res[name] = {"n_detected": int(y.sum()), "n": int(len(y)),
                             "auroc_recipe": float(roc_auc_score(y, und["recipe_pred_mean"])),
                             "auroc_raw_riboseq": float(roc_auc_score(y, und["ribo_log2"]))}
    res["detectability_among_undetected"] = det_res
    und = und.assign(tertile=pd.qcut(und["recipe_pred_mean"], 3, labels=["low", "mid", "high"]))
    res["fraction_quantified_in_opencell_by_predicted_tertile"] = und.groupby("tertile", observed=True)["opencell_log2_ibaq"].apply(lambda s: float(s.notna().mean())).to_dict()
    res["dia_detection_by_input_all_nodes"] = {ng: {st: float(t.loc[t.status == st, f"detected_dia_{ng}ng"].mean()) for st in t.status.unique()} for ng in det}
    (OUT / "undetected_public_validation.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:])
