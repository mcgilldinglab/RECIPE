"""Fig. 3 (human, unknown proteins) with a swapped PPI matrix.

Follows `2411代码整合预测未知早停 newseed.ipynb` (training), `2412出图人未知.ipynb` (Fig. 3a/b) and
`2411代码整合预测未知下游通路.ipynb` (prediction export for DEP / GO, Fig. 3c-e):
- train on NC: log2(rNC2/median+1) -> log2(NC3/median+1), pause = High_Pause_Countsnc, Adam lr 7e-2,
  3000 epochs, keep the epoch with best validation R^2, patience 200 (human)
- Fig. 3a: infer KD (rKD2 -> KD3, pause = High_Pause_Countskd), Pearson on validation proteins
- Fig. 3b: |rKD1 - KD1| vs |KD3 - pred| over all proteins, one-sided Welch t-test
- export rKD1/rKD2/rNC1/rNC2 predictions (same columns as 24077132kdncmergedfpred1.csv)

Usage: train_eval.py --ppi PPI.csv --tag NAME --seeds 8 12 --out DIR
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_ind

sys.path.insert(0, "/scratch/luyingsu/recipe/revision/common")
import recipe_bulk_core as core  # noqa: E402

ROOT = Path("/scratch/luyingsu/recipe")
MERGED = ROOT / "RECIPE/data/bulk/human_reference.csv"          # md5 == 24077132kdncmergedf.csv
SEQ = ROOT / "RECIPE/data/bulk/human_sequence_unknown.npy"      # 7132 x 9216
# --species mouse (C18-4, used by B-1 zero-shot): same protocol, patience 400 as in recipe_bulk_core.SPECIES["mouse"]
SPECIES = {"human": dict(merged=MERGED, seq=SEQ, pnc="High_Pause_Countsnc", pkd="High_Pause_Countskd", patience=200, pid="protein_x"),
           "mouse": dict(merged=ROOT / "RECIPE/data/bulk/mouse_reference.csv", seq=ROOT / "RECIPE/data/bulk/mouse_sequence_unknown.npy",
                         pnc="High_Pause_Countsc18nc", pkd="High_Pause_Countsc18ko", patience=400, pid="protein_id_x")}


def perturb_edges(ei, n, drop_frac, rewire, seed):
    """Drop a random fraction of undirected node pairs (both directions together, self loops kept),
    or rewire all non-loop pairs with a degree-preserving configuration-model shuffle."""
    rng = np.random.default_rng(seed)
    src, dst = ei.numpy()
    loop = src == dst
    lo, hi = np.minimum(src, dst), np.maximum(src, dst)
    pair = lo.astype(np.int64) * n + hi
    uniq = np.unique(pair[~loop])
    if rewire:
        ends = np.concatenate([uniq // n, uniq % n])
        rng.shuffle(ends)
        a, b = ends[: uniq.size], ends[uniq.size:]
        ok = a != b
        a, b = np.minimum(a[ok], b[ok]), np.maximum(a[ok], b[ok])
        new = np.unique(a * n + b)
        s, d = new // n, new % n
        keep_src = np.concatenate([s, d, src[loop]]); keep_dst = np.concatenate([d, s, dst[loop]])
        return torch.from_numpy(np.vstack([keep_src, keep_dst]).astype(np.int64))
    kept = uniq[rng.random(uniq.size) >= drop_frac]
    mask = loop | np.isin(pair, kept)
    return ei[:, torch.from_numpy(mask)]


def graph(df, seq, edge_index, expr, target, pause):
    return core._make_graph(df, None, seq, edge_index, expr, target, pause)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppi", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[8, 12])
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-frac", type=float, default=0.0, help="fraction of undirected node pairs removed")
    ap.add_argument("--rewire", action="store_true", help="degree-preserving random rewiring of all pairs")
    ap.add_argument("--perturb-seed", type=int, default=2024)
    ap.add_argument("--species", choices=list(SPECIES), default="human")
    a = ap.parse_args()
    sp_ = SPECIES[a.species]
    out = Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(sp_["merged"])
    sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code")
    import pause_recomputed  # RECIPE_PAUSE=recomputed: corrected pausing columns (2026-10-26)
    if pause_recomputed.enabled():
        df = pause_recomputed.apply(df, a.species, sp_["pnc"], sp_["pkd"])
    df[[sp_["pnc"], sp_["pkd"]]] = df[[sp_["pnc"], sp_["pkd"]]].fillna(0)
    seq = torch.tensor(np.load(sp_["seq"]), dtype=torch.float32)
    ei = core.load_edge_index(Path(a.ppi))
    if a.drop_frac > 0 or a.rewire:
        ei = perturb_edges(ei, len(df), a.drop_frac, a.rewire, a.perturb_seed)
    print(f"[{a.tag}] device={device} nodes={len(df)} directed_edges={ei.shape[1]} "
          f"drop_frac={a.drop_frac} rewire={a.rewire}", flush=True)

    nc = graph(df, seq, ei, "rNC2", "NC3", sp_["pnc"])
    infer = {  # input column -> (target, pause), as in the downstream notebook
        "rKD2": ("KD3", sp_["pkd"]),
        "rKD1": ("KD3", sp_["pkd"]),
        "rNC1": ("NC3", sp_["pnc"]),
        "rNC2": ("NC3", sp_["pnc"]),
    }
    lg = lambda c: core.log2_median(df[[c]].values).ravel()  # noqa: E731

    rows = []
    for seed in a.seeds:
        tr, va, te = core.notebook_split(len(df), seed)
        model, info = core.train_model(nc, tr, va, seed, device, patience=sp_["patience"], log_every=500)
        torch.save(model.state_dict(), out / f"model_seed{seed}.pth")

        preds = {}
        for inp, (tgt, pz) in infer.items():
            preds[f"{inp}_pred"] = core.predict(model, graph(df, seq, ei, inp, tgt, pz), device)
        kd_true, kd_pred = lg("KD3"), preds["rKD2_pred"]

        # Fig. 3b exactly as in 2412出图人未知.ipynb cell 13 (all proteins)
        ribo_abs = np.abs(lg("rKD1") - lg("KD1"))
        pred_abs = np.abs(kd_true - kd_pred)
        t_all = ttest_ind(ribo_abs, pred_abs, alternative="greater")
        t_all_w = ttest_ind(ribo_abs, pred_abs, alternative="greater", equal_var=False)
        t_val_w = ttest_ind(ribo_abs[va], pred_abs[va], alternative="greater", equal_var=False)

        rec = {"ppi": a.tag, "seed": seed, **info}
        for name, idx in (("kd_val", va), ("kd_test", te), ("kd_all", np.arange(len(df)))):
            m = core.regression_metrics(kd_true[idx], kd_pred[idx])
            rec.update({f"{name}_{k}": v for k, v in m.items()})
        nc_pred = core.predict(model, nc, device)
        rec.update({f"nc_val_{k}": v for k, v in core.regression_metrics(lg("NC3")[va], nc_pred[va]).items()})
        rec.update({
            "fig3b_all_student_p": float(t_all.pvalue),
            "fig3b_all_welch_p": float(t_all_w.pvalue),
            "fig3b_val_welch_p": float(t_val_w.pvalue),
            "fig3b_mean_abs_ribo": float(ribo_abs.mean()),
            "fig3b_mean_abs_pred": float(pred_abs.mean()),
        })
        rows.append(rec)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)

        pred_df = df[["transcript_id", sp_["pid"], "rKD1", "rKD2", "NC1", "NC2", "NC3",
                      "rNC1", "rNC2", "KD1", "KD2", "KD3"]].copy()
        for c in ("NC1", "NC2", "NC3", "KD1", "KD2", "KD3"):
            pred_df[c] = lg(c)  # downstream notebook cell 22 normalizes MS columns in place
        for k, v in preds.items():
            pred_df[k] = v
        split = np.full(len(df), "train", dtype=object)
        split[va], split[te] = "val", "test"
        pred_df["split"] = split
        pred_df.to_csv(out / f"pred_seed{seed}.csv", index=False)

    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
