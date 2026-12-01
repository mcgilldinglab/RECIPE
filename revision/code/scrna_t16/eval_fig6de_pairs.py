"""Figure 6d/e (nanoSPINS C10 / SVEC) evaluation of the T16 reruns, with the author's own functions
(codex_runs/plot_c10_svec_phase3_test_scatter_20260405.py: load_model_bundle, scatter style), seed by seed:
  C10 seed s -> C10 test (6d), SVEC seed s -> SVEC test (6d), C10 seed s -> SVEC test of SVEC seed s (6e), SVEC seed s -> C10 test.
For the cross-condition scenarios the target test proteins are split into those the source model saw in training/validation
(source targets_csv split train/val) and those it never saw ("unseen"); metrics are reported for all and for unseen.
The published Figure 6e paired two different seeds (C10 72, SVEC 19): 171/239 SVEC test proteins were C10 training proteins.
Usage: eval_fig6de_pairs.py KIT_DIR PHASE23_ROOT OUT_DIR SEED [SEED ...]
  KIT_DIR = from_A_scRNA_knn_20261030 (author's scripts and bundle)"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

KIT, ROOT, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]); SEEDS = [int(s) for s in sys.argv[4:]]
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(KIT)); sys.path.insert(0, str(KIT / "codex_runs"))
import plot_c10_svec_phase3_test_scatter_20260405 as A  # noqa: E402  (author's plotting module)
from train_phase3_ensmusp_nanospins_matched import build_pca_knn_edge_index, load_mapping_table, read_ordered_frame  # noqa: E402
A.BUNDLE_DIR = KIT / "data" / "ms_scbulk_bundle_8353_phase123_20260331" / "ENSMUSP"


def evaluate(src, tgt_summary_path, tgt_cond, genes_keep=None):
    """A.evaluate_on_target, optionally restricted to a set of target test protein indices"""
    ts = json.loads(Path(tgt_summary_path).read_text())
    truth_df = read_ordered_frame(Path(ts["truth_csv"]), src.order_ids); truth_cols = [c for c in truth_df.columns if c != "protein_id"]
    m = load_mapping_table(Path(ts["mapping_xlsx"]))
    m = m[m["Cell Barcode"].isin(src.cell_names) & m["Common with Proteomics samples"].isin(truth_cols)].copy()
    m = m.drop_duplicates(subset=["Cell Barcode"]).drop_duplicates(subset=["Common with Proteomics samples"])
    c2i = {n: i for i, n in enumerate(src.cell_names)}; m["cell_idx"] = m["Cell Barcode"].map(c2i); m = m.sort_values("cell_idx").reset_index(drop=True)
    tm = truth_df.loc[:, m["Common with Proteomics samples"].astype(str).tolist()].to_numpy(dtype=np.float32)
    pos = np.where(m["Cell type"].astype(str).to_numpy() == tgt_cond)[0]; full = m["cell_idx"].astype(int).to_numpy()[pos]
    ei = build_pca_knn_edge_index(src.expr_cell_by_gene_knn[full], n_neighbors=int(src.summary["phase3_k_neighbors"]),
                                  n_pcs=int(src.summary["phase3_n_pcs"]), seed=int(src.summary["seed"])).to(src.device)
    tg = pd.read_csv(ts["targets_csv"]); test_idx = np.where(tg["split"].astype(str).to_numpy() == "test")[0]
    if genes_keep is not None:
        test_idx = np.array([g for g in test_idx if g in genes_keep], dtype=np.int64)
    yp, yt = [], []
    with torch.no_grad():
        for g in test_idx.tolist():
            x = torch.from_numpy(np.asarray(src.hidden_all[full, g, :], dtype=np.float32)).to(src.device)
            p = src.model(x, ei).cpu().numpy(); t = tm[g, pos]; k = np.isfinite(t); yp.append(p[k]); yt.append(t[k])
    yt, yp = np.concatenate(yt).astype(float), np.concatenate(yp).astype(float)
    return yt, yp, {"n_proteins": int(len(test_idx)), **A.safe_metrics(yt, yp)}


rows = []
for s in SEEDS:
    sp = {c: ROOT / c / f"seed{s}" / "phase3/reports/phase3_nanospins_summary.json" for c in ("C10", "SVEC")}
    b = {c: A.load_model_bundle(sp[c]) for c in sp}
    for c in b:  # sanity: the source run must hold non-zero hidden states for the cells of BOTH conditions
        H = np.asarray(b[c].hidden_all[:, :200, :], dtype=np.float32); rows_nz = (np.abs(H).sum((1, 2)) > 0).mean()
        print(f"seed {s} {c} run: fraction of cells with non-zero phase-2 hidden states = {rows_nz:.3f}", flush=True)
    split = {c: pd.read_csv(json.loads(sp[c].read_text())["targets_csv"]).split.astype(str).to_numpy() for c in sp}
    for name, src, tgt in (("c10_on_c10_test", "C10", "C10"), ("svec_on_svec_test", "SVEC", "SVEC"),
                           ("c10_model_on_svec_test", "C10", "SVEC"), ("svec_model_on_c10_test", "SVEC", "C10")):
        subsets = {"all": None}
        if src != tgt:
            seen = set(np.where(np.isin(split[src], ["train", "val"]))[0]); test = set(np.where(split[tgt] == "test")[0])
            subsets["unseen_by_source"] = test - seen
        for sub, keep in subsets.items():
            yt, yp, met = evaluate(b[src], sp[tgt], tgt, keep)
            rows.append({"seed": s, "scenario": name, "proteins": sub, **met}); print(rows[-1], flush=True)
            if (sub == "all" or src != tgt) and np.std(yp) > 0:  # constant prediction (collapsed run): table only
                pd.DataFrame({"real": yt, "pred": yp}).to_csv(OUT / f"seed{s}_{name}_{sub}.csv", index=False)
                A.plot_scatter_with_marginals(yt, yp, A.safe_metrics(yt, yp), f"Real protein expression of {tgt}",
                                              f"Predicted protein expression\nby {src} model", OUT / f"seed{s}_{name}_{sub}.pdf")
D = pd.DataFrame(rows); D.to_csv(OUT / "fig6de_pairs_metrics.csv", index=False)
print(D.groupby(["scenario", "proteins"])[["n_proteins", "pearson_r", "r2"]].agg(["mean", "std"]).round(3).to_string())
