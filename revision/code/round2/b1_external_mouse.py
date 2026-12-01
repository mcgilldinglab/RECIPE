"""B-1: external validation of the mouse "unknown" model on eEF2 liver (GSE136091) and mESC (GSE133794 / PXD014528).

(a) zero-shot: published C18-4 checkpoints 241103...models{0,1,8,12,48}ms.pth applied to each external Ribo-seq sample
    (x = log2(ribo/median+1) over the 7594 nodes, pause = High_Pause_Counts from compute_pausing.py on the new BAM).
(b) within-dataset: retrain with the Fig. 3 protocol (lr 7e-2, 3000 epochs, patience 400, best val R^2, notebook split
    0.25 then 1/3) on the proteins quantified in the external proteome; held-out test proteins evaluated.
Baselines on identical proteins/splits: raw Ribo-seq (log2-median) and a linear model on [Ribo, pause] (fitted on C18-4 NC
for zero-shot, on the training proteins for within-dataset). CIs: bootstrap over proteins (2000 resamples).
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression

sys.path.insert(0, "/scratch/luyingsu/recipe/revision/common")
import recipe_bulk_core as core  # noqa: E402
import os as _os
_orig_set_seed = core.set_seed
def _set_seed_threads(seed):  # keep the notebook seeding, but use all allocated CPU threads (core pins torch to 1 thread)
    _orig_set_seed(seed); torch.set_num_threads(int(_os.environ.get("SLURM_CPUS_PER_TASK", "1")))
core.set_seed = _set_seed_threads

ROOT = Path("/scratch/luyingsu/recipe")
# RIBO_DIR: per-run input folder under public/<ds>/ ("processed/{r}" = B's pipeline; e.g. "processed_userpipe/{r}/nodedup" = author's
# pipeline); RIBO_TAG: suffix of the output folder (tables/b1_<tag>) so the round-2 tables are kept
RIBO_DIR = _os.environ.get("RIBO_DIR", "processed/{r}"); RIBO_TAG = _os.environ.get("RIBO_TAG", "")
# PPI_SET switches the graph AND the C18-4 checkpoints together (models must be trained on the graph they are applied to):
#   big    = published integrated PPI + published checkpoints 241103...models{s}ms.pth (round-2 behaviour)
#   strict = STRING v12 10090, current-ENSMUSP match only; v2 = STRING v12 10090, ENSMUSP/ENSMUST incl. archived IDs (default)
#   checkpoints for strict/v2: results/ppi_small/c18_unknown/<tag>/model_seed{s}.pth (Fig. 3 protocol, train_eval.py --species mouse)
PPI_SET = _os.environ.get("PPI_SET", "v2")  # user 2026-10-23: v2 for all modules
_PS = ROOT / "revision/server_b/results/ppi_small"
PPI_CSV, CKPT_FMT = {
    "big": (ROOT / "RECIPE/data/networks/mouse_ppi_unknown.csv", str(ROOT / "from_A_round2/proj/model/241103预测未知cpmlog1p均一化e_200best_models{s}ms.pth")),
    "strict": (_PS / "mouse_ppi_string12.csv", str(_PS / "c18_unknown/mouse_ppi10090/model_seed{s}.pth")),
    "v2": (_PS / "mouse_ppi_string12_v2.csv", str(_PS / "c18_unknown/mouse_ppi10090v2/model_seed{s}.pth")),
}[PPI_SET]
CKPT_FMT = _os.environ.get("CKPT_FMT", CKPT_FMT)  # e.g. checkpoints retrained with the corrected pausing (RECIPE_PAUSE=recomputed)
OUT = ROOT / ("revision/server_b/deliverables_round2/tables/b1" + (f"_{RIBO_TAG}" if RIBO_TAG else "") + ("" if PPI_SET == "big" else f"_ppi{PPI_SET}")
              + _os.environ.get("OUT_SUFFIX", ""))
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 8, 12, 48]
RNG = np.random.default_rng(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ref = pd.read_csv(ROOT / "RECIPE/data/bulk/mouse_reference.csv")
import sys as _sys; _sys.path.insert(0, str(ROOT / "revision/server_b/code")); import pause_recomputed  # noqa: E402,E401
if pause_recomputed.enabled():  # C18-4 sanity check with the same pausing the checkpoints were trained on
    ref = pause_recomputed.apply(ref, "mouse", "High_Pause_Countsc18nc", "High_Pause_Countsc18ko")
ref["tx"] = ref.transcript_id.str.split(".").str[0]; ref["pid"] = ref.protein_id_x.astype(str).str.split(".").str[0]
N = len(ref)
seq = torch.tensor(np.load(ROOT / "RECIPE/data/bulk/mouse_sequence_unknown.npy"), dtype=torch.float32)
ei = core.load_edge_index(PPI_CSV)
t2g, t2s = {}, {}
for l in open(ROOT / "external/annotation/mouse_pct_transcripts.fa"):
    if l[0] == ">":
        f = l[1:].split("|"); t2g[f[0].split(".")[0]] = f[1].split(".")[0]; t2s[f[0].split(".")[0]] = f[5].upper()
ref["gene"] = ref.tx.map(t2g); ref["sym"] = ref.tx.map(t2s)
lg = core.log2_median


def graph(x, pause, y=None):
    from torch_geometric.data import Data
    d = Data(x=torch.tensor(x, dtype=torch.float32).view(-1, 1), edge_index=ei,
             y=torch.tensor(np.zeros(N) if y is None else y, dtype=torch.float32).view(-1, 1))
    d.pause = torch.tensor(pause, dtype=torch.float32).view(-1, 1); d.seq = seq
    return d


def load_ckpt(seed):
    m = core.NeuralGraph(); m.load_state_dict(torch.load(CKPT_FMT.format(s=seed), map_location="cpu"))
    return m.to(dev).eval()


def boot(a, b, fn=lambda a, b: pearsonr(a, b)[0], n=2000):
    a, b = np.asarray(a), np.asarray(b); idx = RNG.integers(0, len(a), (n, len(a)))
    v = np.array([fn(a[i], b[i]) for i in idx]); return np.percentile(v, [2.5, 97.5])


def boot_diff(y, p1, p2, n=2000):
    y, p1, p2 = map(np.asarray, (y, p1, p2)); idx = RNG.integers(0, len(y), (n, len(y)))
    d = np.array([pearsonr(y[i], p1[i])[0] - pearsonr(y[i], p2[i])[0] for i in idx])
    return np.percentile(d, [2.5, 97.5]), float((d <= 0).mean())


def corr_row(name, y, preds, extra):
    rows = []
    for k, p in preds.items():
        lo, hi = boot(y, p)
        rows.append({**extra, "set": name, "predictor": k, "n": len(y), "pearson": pearsonr(y, p)[0], "ci_lo": lo, "ci_hi": hi,
                     "spearman": spearmanr(y, p)[0]})
    if "RECIPE" in preds and "Ribo-seq" in preds:
        (dlo, dhi), pnull = boot_diff(y, preds["RECIPE"], preds["Ribo-seq"])
        for r in rows:
            if r["predictor"] == "RECIPE":
                r.update({"delta_vs_ribo_ci_lo": dlo, "delta_vs_ribo_ci_hi": dhi, "boot_p_delta_le0": pnull})
    return rows


# ---------- C18-4 sanity check + linear baseline (fitted on C18-4 NC, as the zero-shot calibration) ----------
c18_x, c18_p = lg(ref[["rNC2"]].values).ravel(), ref.High_Pause_Countsc18nc.fillna(0).to_numpy()
lin_c18 = LinearRegression().fit(np.c_[c18_x, np.log1p(c18_p)], lg(ref[["NC3"]].values).ravel())
sanity = []
for s in SEEDS:
    m = load_ckpt(s); _, va, te = core.notebook_split(N, s)
    kd = core.predict(m, graph(lg(ref[["rKD2"]].values).ravel(), ref.High_Pause_Countsc18ko.fillna(0).to_numpy()), dev)
    y = lg(ref[["KD3"]].values).ravel()
    sanity.append({"seed": s, "c18_kd_val_r": pearsonr(y[va], kd[va])[0], "c18_kd_test_r": pearsonr(y[te], kd[te])[0]})
pd.DataFrame(sanity).to_csv(OUT / "c18_checkpoint_sanity.csv", index=False); print(pd.DataFrame(sanity))


def ribo_inputs(ds, runs):
    X, P = {}, {}
    for r in runs:
        d = ROOT / f"public/{ds}" / RIBO_DIR.format(r=r)
        fc = pd.read_csv(d / "fc_s1.txt", sep="\t", comment="#"); fc["pid"] = fc.Geneid.str.split(".").str[0]
        cnt = fc.groupby("pid")[fc.columns[6]].max()
        X[r] = ref["tx" if fc.Geneid.str.startswith("ENSMUST").any() else "pid"].map(cnt).fillna(0).to_numpy()  # transcript- or protein-keyed counts
        pc = pd.read_csv(d / "pause_counts.csv"); pc["pid"] = pc.protein_id.str.split(".").str[0]
        P[r] = ref.pid.map(pc.set_index("pid").High_Pause_Counts).fillna(0).to_numpy()
    return X, P


def zero_shot(X, P):
    """ensemble mean over the 5 checkpoints (+ per-seed) of predictions for each run"""
    out = {}
    models = {s: load_ckpt(s) for s in SEEDS}
    for r in X:
        x = lg(X[r].reshape(-1, 1)).ravel()
        per = np.stack([core.predict(models[s], graph(x, P[r]), dev) for s in SEEDS])
        out[r] = {"ens": per.mean(0), "per": per, "ribo": x, "lin": lin_c18.predict(np.c_[x, np.log1p(P[r])])}
    return out


def within_dataset(X, P, train_run, ms_train, labeled, eval_sets, tag):
    """Fig. 3 protocol on labeled proteins only; eval_sets: {name: (run, ms_vector)} evaluated on test proteins"""
    rows, preds_all = [], []
    xin = lg(X[train_run].reshape(-1, 1)).ravel()
    y = np.zeros(N); y[labeled] = ms_train[labeled]
    for s in SEEDS:
        tr_i, va_i, te_i = core.notebook_split(len(labeled), s)
        tr, va, te = labeled[tr_i], labeled[va_i], labeled[te_i]
        model, info = core.train_model(graph(xin, P[train_run], y), tr, va, s, dev, patience=400)
        lin = LinearRegression().fit(np.c_[xin[tr], np.log1p(P[train_run][tr])], y[tr])
        zs = load_ckpt(s)
        for name, (run, ms) in eval_sets.items():
            xe = lg(X[run].reshape(-1, 1)).ravel()
            g = graph(xe, P[run])
            p_re, p_zs = core.predict(model, g, dev), core.predict(zs, g, dev)
            p_lin = lin.predict(np.c_[xe, np.log1p(P[run])])
            ok = te[np.isfinite(ms[te])]
            rows += corr_row(name, ms[ok], {"RECIPE (retrained)": p_re[ok], "RECIPE": p_re[ok], "RECIPE zero-shot": p_zs[ok],
                                            "Ribo-seq": xe[ok], "Linear (train split)": p_lin[ok]},
                             {"dataset": tag, "seed": s, "best_epoch": info["best_epoch"], "best_val_r2": info["best_val_r2"]})
            preds_all.append(pd.DataFrame({"seed": s, "set": name, "node": ok, "y": ms[ok], "recipe": p_re[ok],
                                           "zero_shot": p_zs[ok], "ribo": xe[ok], "linear": p_lin[ok]}))
    rows = [r for r in rows if r["predictor"] != "RECIPE (retrained)"]
    pooled = pd.concat(preds_all)
    prow = []
    for name, g in pooled.groupby("set"):  # pooled over the 5 test splits (mean per protein if repeated)
        g = g.groupby("node").mean(numeric_only=True)
        prow += corr_row(name + " (pooled test, 5 seeds)", g.y, {"RECIPE": g.recipe, "RECIPE zero-shot": g.zero_shot,
                                                                 "Ribo-seq": g.ribo, "Linear (train split)": g.linear}, {"dataset": tag, "seed": "pooled"})
    return pd.DataFrame(rows + prow), pooled


DATASETS = _os.environ.get("DATASETS", "eef2,mesc").split(",")
if "eef2" in DATASETS:
    # ================= eEF2 liver =================
    runs_meta = pd.read_csv(ROOT / "public/eef2_liver/meta/ena_runs.tsv", sep="\t")
    runs = dict(zip(runs_meta.sample_title, runs_meta.run_accession))
    ctrl = [runs[f"Ribo-seq_liver_control-{i}"] for i in (1, 2, 3)]; kd = [runs[f"Ribo-seq_liver_kd_7days-{i}"] for i in (1, 2, 3)]
    X, P = ribo_inputs("eef2_liver", ctrl + kd)
    ms = pd.read_csv(ROOT / "public/eef2_liver/proteome/41598_2020_72399_MOESM3_ESM.txt", sep="\t")
    mp = pd.read_csv(ROOT / "public/eef2_liver/proteome/uniprot_to_ensembl_mapping.csv")
    cols_c, cols_k = ["control_1", "control_2", "control_3"], ["knockdown_7days_1", "knockdown_7days_2"]
    for c in cols_c + cols_k:
        ms[c] = np.log2(ms[c] / ms[c].median() + 1)
    tx2node = {t: i for i, t in enumerate(ref.tx)}
    ribo_mean = np.mean([X[r] for r in ctrl + kd], axis=0)


    def map_eef2(mode):
        """protein -> node: exact transcript (primary) or gene-level (sensitivity, node with highest Ribo if several)"""
        pairs = []
        for u, g in mp.groupby("uniprot"):
            if mode == "exact":
                nodes = [tx2node[t] for t in g.Ensembl_Transcript.dropna() if t in tx2node]
            else:
                genes = set(g.Ensembl.dropna()); nodes = [i for i in np.where(ref.gene.isin(genes))[0]]
            if nodes:
                pairs.append((u, max(nodes, key=lambda i: ribo_mean[i])))
        pm = pd.DataFrame(pairs, columns=["ProteinID", "node"]).merge(ms, on="ProteinID")
        return pm.groupby("node")[cols_c + cols_k].mean()


    res_all, logfc_rows = [], []
    zs = zero_shot(X, P)
    for mode in ("exact", "gene"):
        t = map_eef2(mode); nodes = t.index.to_numpy()
        yc, yk = t[cols_c].mean(1).to_numpy(), t[cols_k].mean(1).to_numpy()
        for r in ctrl + kd:
            y = yc if r in ctrl else yk
            res_all += corr_row(f"zero-shot per sample ({'ctrl' if r in ctrl else 'KD-7d'})", y,
                                {"RECIPE": zs[r]["ens"][nodes], "Ribo-seq": zs[r]["ribo"][nodes], "Linear (C18-4 calibrated)": zs[r]["lin"][nodes]},
                                {"dataset": "eEF2 liver", "mapping": mode, "sample": r})
            for i, s in enumerate(SEEDS):
                res_all.append({"dataset": "eEF2 liver", "mapping": mode, "sample": r, "set": "zero-shot per checkpoint", "predictor": f"RECIPE seed{s}",
                                "n": len(y), "pearson": pearsonr(y, zs[r]["per"][i][nodes])[0]})
        # KD vs ctrl log2FC concordance (group means in log space)
        fc_ms = yk - yc
        fc = {k: np.mean([zs[r][key][nodes] for r in kd], 0) - np.mean([zs[r][key][nodes] for r in ctrl], 0)
              for k, key in (("RECIPE", "ens"), ("Ribo-seq", "ribo"), ("Linear (C18-4 calibrated)", "lin"))}
        logfc_rows += corr_row("KD-7d vs ctrl log2FC", fc_ms, fc, {"dataset": "eEF2 liver", "mapping": mode})
        pd.DataFrame({"node": nodes, "tx": ref.tx.values[nodes], "ms_log2fc": fc_ms, **{f"{k}_log2fc": v for k, v in fc.items()}}).to_csv(OUT / f"eef2_log2fc_{mode}.csv", index=False)
    pd.DataFrame(res_all).to_csv(OUT / "eef2_zero_shot.csv", index=False)
    pd.DataFrame(logfc_rows).to_csv(OUT / "eef2_log2fc_concordance.csv", index=False)

    # within-dataset (exact mapping): Ribo control-2 -> MS control_3 (mirrors rNC2 -> NC3); eval ctrl and KD on test proteins
    t = map_eef2("exact"); labeled = t.index.to_numpy()
    def vec(s): v = np.full(N, np.nan); v[labeled] = s; return v
    wd, pooled = within_dataset(X, P, ctrl[1], vec(t["control_3"].to_numpy()), labeled,
                                {"ctrl (Ribo control-2 -> MS control_3)": (ctrl[1], vec(t["control_3"].to_numpy())),
                                 "KD-7d (Ribo kd-2 -> MS kd_2)": (kd[1], vec(t["knockdown_7days_2"].to_numpy()))}, "eEF2 liver")
    wd.to_csv(OUT / "eef2_within_dataset.csv", index=False); pooled.to_csv(OUT / "eef2_within_dataset_predictions.csv", index=False)
    json.dump({"eef2_proteins_exact": int(len(map_eef2("exact"))), "eef2_proteins_gene": int(len(map_eef2("gene")))}, open(OUT / "counts_eef2.json", "w"), indent=1)
    print("eEF2 done", flush=True)

if "mesc" in DATASETS:
    # ================= mESC =================
    mm = pd.read_csv(ROOT / "public/mesc/meta/ena_runs.tsv", sep="\t")
    mruns = dict(zip(mm.sample_title.str.replace("RFP_", ""), mm.run_accession))
    cond_ribo = {c: [mruns[f"{c}_Rep1"], mruns[f"{c}_Rep2"]] for c in ["2iL", "2iL_d1", "2iL_d3", "2iL_d7", "SL", "SL_d1", "SL_d3", "SL_d7", "EpiLSCs"]}
    XM, PM = ribo_inputs("mesc", [r for v in cond_ribo.values() for r in v])
    # proteome: forward (1=2i, 2=SL, 3-5=SLDay1/3/7, 6=EpiLSCs) and reverse (7=2iL_run2, 8=SL_run2, 9-11=2iLDay1/3/7) LFQ tables
    F = pd.read_csv(ROOT / "public/mesc/proteome/Forward_sample_1_to_6_20141022_2i_FCS-Epi_proteinGroups.txt", sep="\t", low_memory=False)
    R = pd.read_csv(ROOT / "public/mesc/proteome/Reverse_samples_7_to_11_30-9-14_FCS_to_2i_proteinGroups_reanalysis.txt", sep="\t", low_memory=False)
    sym2nodes = ref.groupby("sym").apply(lambda g: g.index.to_numpy()).to_dict()
    xm_mean = np.mean([XM[r] for r in XM], axis=0)


    def lfq_table(df, groups):
        keep = pd.Series(True, index=df.index)
        for c in ("Reverse", "Potential contaminant", "Contaminant", "Only identified by site"):
            if c in df.columns:
                keep &= df[c].astype(str) != "+"
        df = df[keep].reset_index(drop=True)
        out = {}
        for name, num in groups.items():
            c = [f"LFQ intensity {num}{k}" for k in "ABC"]
            v = df[c].replace(0, np.nan); out[name] = v
        rows = []
        for i, gname in enumerate(df["Gene names"].astype(str)):
            s = gname.split(";")[0].upper()
            if s in sym2nodes:
                node = max(sym2nodes[s], key=lambda j: xm_mean[j])
                rows.append((node, *[np.log2(out[n].iloc[i].mean()) if out[n].iloc[i].notna().sum() >= 2 else np.nan for n in groups]))
        t = pd.DataFrame(rows, columns=["node", *groups]).groupby("node").mean()
        return t - t.median() + np.log2(2)  # median-centred log2 LFQ (Pearson / logFC are invariant to this shift)


    fwd = lfq_table(F, {"2iL": 1, "SL": 2, "SL_d1": 3, "SL_d3": 4, "SL_d7": 5, "EpiLSCs": 6})
    rev = lfq_table(R, {"SL_rev": 8, "2iL_d1": 9, "2iL_d3": 10, "2iL_d7": 11, "2iL_rev": 7})
    zsm = zero_shot(XM, PM)
    mrows, mfc, within_rows = [], [], []
    for tab, conds, base in ((fwd, ["2iL", "SL", "SL_d1", "SL_d3", "SL_d7", "EpiLSCs"], "2iL"), (rev, ["SL_rev", "2iL_d1", "2iL_d3", "2iL_d7", "2iL_rev"], "SL_rev")):
        def pr(c, key):  # Ribo condition used for a proteome column
            rc = {"SL_rev": "SL", "2iL_rev": "2iL"}.get(c, c)
            return np.mean([zsm[r][key] for r in cond_ribo[rc]], 0)
        for c in conds:
            y = tab[c].dropna(); nodes = y.index.to_numpy()
            mrows += corr_row(f"zero-shot condition {c}", y.to_numpy(), {"RECIPE": pr(c, "ens")[nodes], "Ribo-seq": pr(c, "ribo")[nodes],
                              "Linear (C18-4 calibrated)": pr(c, "lin")[nodes]}, {"dataset": "mESC", "table": "forward" if tab is fwd else "reverse"})
            if c != base:
                y2 = (tab[c] - tab[base]).dropna(); n2 = y2.index.to_numpy()
                mfc += corr_row(f"log2FC {c} vs {base}", y2.to_numpy(), {k: (pr(c, key) - pr(base, key))[n2] for k, key in
                                (("RECIPE", "ens"), ("Ribo-seq", "ribo"), ("Linear (C18-4 calibrated)", "lin"))}, {"dataset": "mESC"})
        # within-protein across-condition correlation (reviewer's "many experiments" test)
        full = tab[conds].dropna(); nodes = full.index.to_numpy()
        for k, key in (("RECIPE", "ens"), ("Ribo-seq", "ribo"), ("Linear (C18-4 calibrated)", "lin")):
            M = np.stack([pr(c, key)[nodes] for c in conds], 1); Y = full.to_numpy()
            rr = np.array([pearsonr(M[i], Y[i])[0] if M[i].std() > 0 and Y[i].std() > 0 else np.nan for i in range(len(nodes))])
            within_rows.append({"dataset": "mESC", "table": "forward" if tab is fwd else "reverse", "n_conditions": len(conds), "predictor": k,
                                "n_proteins": int(np.isfinite(rr).sum()), "median_within_protein_r": np.nanmedian(rr), "frac_r_gt_0": np.nanmean(rr > 0)})
    pd.DataFrame(mrows).to_csv(OUT / "mesc_zero_shot.csv", index=False)
    pd.DataFrame(mfc).to_csv(OUT / "mesc_log2fc_concordance.csv", index=False)
    pd.DataFrame(within_rows).to_csv(OUT / "mesc_within_protein.csv", index=False)
    # within-dataset: Ribo 2iL rep2 -> MS 2i (forward, mean of 3 reps); evaluate test proteins in every forward condition
    lab = fwd["2iL"].dropna().index.to_numpy()
    def v2(c): v = np.full(N, np.nan); s = fwd[c].dropna(); v[s.index.to_numpy()] = s.to_numpy(); return v
    wdm, pm = within_dataset(XM, PM, cond_ribo["2iL"][1], v2("2iL"), lab,
                             {f"{c} (Ribo {c} rep2 -> MS {c})": (cond_ribo[c][1], v2(c)) for c in ["2iL", "SL", "SL_d3", "EpiLSCs"]}, "mESC")
    wdm.to_csv(OUT / "mesc_within_dataset.csv", index=False); pm.to_csv(OUT / "mesc_within_dataset_predictions.csv", index=False)
    json.dump({"mesc_forward_proteins": int(len(fwd)), "mesc_reverse_proteins": int(len(rev))}, open(OUT / "counts_mesc.json", "w"), indent=1)
    print("mESC done", flush=True)
