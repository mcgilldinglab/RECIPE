#!/usr/bin/env python3
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib.gridspec import GridSpec
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score
from sklearn.metrics.pairwise import cosine_similarity

import sys


PROJECT = Path("/mnt/md0/luying/ribo/dnabert/DNABERT/examples/my_project")
sys.path.insert(0, str(PROJECT))

from train_phase3_ensmusp_nanospins_matched import (  # noqa: E402
    Phase3CellGraph,
    build_pca_knn_edge_index,
    load_mapping_table,
    normalize_total_rows,
    read_ordered_frame,
)


PHASE23_ROOT = PROJECT / "phase23_ensmusp_8353_rnapca20_k7_seedgrid_20260405"
BUNDLE_DIR = PROJECT / "data" / "ms_scbulk_bundle_8353_phase123_20260331" / "ENSMUSP"
OUT_DIR = PROJECT / "codex_runs" / "phase3_c10_svec_scatter_20260405"

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "Arial"

SCATTER_COLOR = "#C7B0C4"
TOP_HIST_COLOR = "#C1CFBE"
SIDE_HIST_COLOR = "#BFD2DE"


@dataclass
class ModelBundle:
    condition: str
    seed: int
    summary_path: Path
    summary: dict
    hidden_all: np.ndarray
    cell_names: list[str]
    order_ids: pd.Index
    expr_cell_by_gene_knn: np.ndarray
    model: Phase3CellGraph
    device: torch.device


def safe_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    pearson_r, pearson_p = pearsonr(y_true, y_pred)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_r": float(spearmanr(y_true, y_pred)[0]),
        "cosine_similarity": float(
            cosine_similarity(y_pred.reshape(1, -1), y_true.reshape(1, -1))[0, 0]
        ),
    }


def format_p_value(p_value: float) -> str:
    if p_value < 1e-300:
        return r"$P < 1 \times 10^{-300}$"
    base, exp = f"{p_value:.2e}".split("e")
    return rf"$P = {float(base):.2f} \times 10^{{{int(exp)}}}$"


def select_best_phase3_summary(condition: str) -> Path:
    candidates: list[tuple[float, int, Path]] = []
    for path in PHASE23_ROOT.glob(f"{condition}/seed*/phase3/reports/phase3_nanospins_summary.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        candidates.append((float(data["test_metrics"]["r2"]), int(data["seed"]), path))
    if not candidates:
        raise FileNotFoundError(f"No phase3 summaries found for {condition}")
    candidates.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    return candidates[0][2]


def load_model_bundle(summary_path: Path) -> ModelBundle:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    hidden_cache_root = Path(summary["hidden_cache_root"])
    hidden_all = np.load(hidden_cache_root / "phase2_hidden_all.npy", mmap_mode="r")
    cell_names = pd.read_csv(hidden_cache_root / "phase2_hidden_cell_names.csv")["cell_name"].astype(str).tolist()
    order_ids = pd.Index(
        pd.read_csv(hidden_cache_root / "phase2_hidden_gene_names.csv")["protein_id"].astype(str).tolist(),
        name="protein_id",
    )
    sc_rna_all = read_ordered_frame(
        BUNDLE_DIR / "scRNA_qc_cells_by_ENSMUSP_all.bulk_intersection.zero_filled.csv",
        order_ids,
    )
    expr_gene_by_cell = sc_rna_all.drop(columns=["protein_id"]).to_numpy(dtype=np.float32, copy=False)
    expr_cell_by_gene_knn = normalize_total_rows(expr_gene_by_cell.T.copy(), target_sum=1e4)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = Phase3CellGraph(input_dim=int(hidden_all.shape[2]), hidden_dim=64, dropout=0.1).to(device)
    model.load_state_dict(torch.load(summary["saved_model_path"], map_location=device))
    model.eval()
    return ModelBundle(
        condition=str(summary["condition"]),
        seed=int(summary["seed"]),
        summary_path=summary_path,
        summary=summary,
        hidden_all=hidden_all,
        cell_names=cell_names,
        order_ids=order_ids,
        expr_cell_by_gene_knn=expr_cell_by_gene_knn,
        model=model,
        device=device,
    )


def evaluate_on_target(source_bundle: ModelBundle, target_summary_path: Path, target_condition: str) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    target_summary = json.loads(target_summary_path.read_text(encoding="utf-8"))
    target_hidden_gene_names = pd.read_csv(
        Path(target_summary["hidden_cache_root"]) / "phase2_hidden_gene_names.csv"
    )["protein_id"].astype(str).tolist()
    if target_hidden_gene_names != source_bundle.order_ids.astype(str).tolist():
        raise ValueError("Source and target gene order do not match.")

    truth_df = read_ordered_frame(Path(target_summary["truth_csv"]), source_bundle.order_ids)
    truth_cols = [c for c in truth_df.columns if c != "protein_id"]

    mapping_df = load_mapping_table(Path(target_summary["mapping_xlsx"]))
    mapping_df = mapping_df[
        mapping_df["Cell Barcode"].isin(source_bundle.cell_names)
        & mapping_df["Common with Proteomics samples"].isin(truth_cols)
    ].copy()
    mapping_df = mapping_df.drop_duplicates(subset=["Cell Barcode"])
    mapping_df = mapping_df.drop_duplicates(subset=["Common with Proteomics samples"])
    cell_to_idx = {name: idx for idx, name in enumerate(source_bundle.cell_names)}
    mapping_df["cell_idx"] = mapping_df["Cell Barcode"].map(cell_to_idx)
    mapping_df = mapping_df.sort_values("cell_idx").reset_index(drop=True)

    matched_truth_cols = mapping_df["Common with Proteomics samples"].astype(str).tolist()
    matched_cell_idx = mapping_df["cell_idx"].astype(int).to_numpy()
    matched_cell_type = mapping_df["Cell type"].astype(str).to_numpy()
    truth_matrix = truth_df.loc[:, matched_truth_cols].to_numpy(dtype=np.float32, copy=False)

    target_pos = np.where(matched_cell_type == target_condition)[0].astype(np.int64)
    target_full_idx = matched_cell_idx[target_pos]
    edge_index = build_pca_knn_edge_index(
        source_bundle.expr_cell_by_gene_knn[target_full_idx],
        n_neighbors=int(source_bundle.summary["phase3_k_neighbors"]),
        n_pcs=int(source_bundle.summary["phase3_n_pcs"]),
        seed=int(source_bundle.summary["seed"]),
    ).to(source_bundle.device)

    targets_df = pd.read_csv(target_summary["targets_csv"])
    test_gene_idx = np.where(targets_df["split"].astype(str).to_numpy() == "test")[0].astype(np.int64)

    pred_all: list[np.ndarray] = []
    truth_all: list[np.ndarray] = []
    with torch.no_grad():
        for gene_idx in test_gene_idx.tolist():
            x = torch.from_numpy(
                np.asarray(source_bundle.hidden_all[target_full_idx, gene_idx, :], dtype=np.float32)
            ).to(source_bundle.device)
            pred = source_bundle.model(x, edge_index).detach().cpu().numpy().astype(np.float32, copy=False)
            truth = truth_matrix[gene_idx, target_pos].astype(np.float32, copy=False)
            mask = np.isfinite(truth)
            pred_all.append(pred[mask])
            truth_all.append(truth[mask])

    y_pred = np.concatenate(pred_all).astype(np.float64, copy=False)
    y_true = np.concatenate(truth_all).astype(np.float64, copy=False)
    return y_true, y_pred, safe_metrics(y_true, y_pred)


def style_axes(ax) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(2.0)
    ax.tick_params(axis="both", labelsize=12, width=2.0, length=4, pad=1)


def plot_scatter_with_marginals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: dict[str, float],
    x_label: str,
    y_label: str,
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(6, 6))
    gs = GridSpec(4, 4)
    ax_scatter = fig.add_subplot(gs[1:4, 0:3])
    ax_histx = fig.add_subplot(gs[0, 0:3], sharex=ax_scatter)
    ax_histy = fig.add_subplot(gs[1:4, 3], sharey=ax_scatter)

    ax_scatter.scatter(y_true, y_pred, alpha=0.6, color=SCATTER_COLOR, s=55, edgecolors="none")
    min_val = float(min(y_true.min(), y_pred.min()))
    max_val = float(max(y_true.max(), y_pred.max()))
    ax_scatter.plot([min_val, max_val], [min_val, max_val], ls="--", color="black", linewidth=2.6)
    sns.regplot(
        x=y_true,
        y=y_pred,
        scatter=False,
        color="black",
        line_kws={"linewidth": 2.6},
        ax=ax_scatter,
    )

    ax_scatter.set_xlabel(x_label, fontsize=16)
    ax_scatter.set_ylabel(y_label, fontsize=16)
    ax_scatter.text(0.05, 0.91, f"Correlation:  {metrics['pearson_r']:.4f}", transform=ax_scatter.transAxes, fontsize=18)
    ax_scatter.text(
        0.05,
        0.83,
        format_p_value(metrics["pearson_p"]),
        transform=ax_scatter.transAxes,
        fontsize=18,
        style="italic",
    )

    ax_histx.hist(y_true, bins=40, color=TOP_HIST_COLOR, alpha=0.8, edgecolor="#B7C7B4", linewidth=0.4)
    ax_histy.hist(y_pred, bins=40, orientation="horizontal", color=SIDE_HIST_COLOR, alpha=0.8, edgecolor="#AFC3CF", linewidth=0.4)
    ax_histy.yaxis.set_visible(False)
    ax_histx.set_ylabel("Count", fontsize=12)
    ax_histx.xaxis.set_visible(False)

    style_axes(ax_scatter)
    style_axes(ax_histx)
    style_axes(ax_histy)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    best_c10_summary = select_best_phase3_summary("C10")
    best_svec_summary = select_best_phase3_summary("SVEC")
    c10_bundle = load_model_bundle(best_c10_summary)
    svec_bundle = load_model_bundle(best_svec_summary)

    scenarios = [
        (
            "c10_best_on_c10_test",
            c10_bundle,
            best_c10_summary,
            "C10",
            "Real protein expression of C10",
            "Predicted protein expression\nof C10 best model",
        ),
        (
            "svec_best_on_svec_test",
            svec_bundle,
            best_svec_summary,
            "SVEC",
            "Real protein expression of SVEC",
            "Predicted protein expression\nof SVEC best model",
        ),
        (
            "c10_model_on_svec_test",
            c10_bundle,
            best_svec_summary,
            "SVEC",
            "Real protein expression of SVEC",
            "Predicted protein expression\nby C10 model",
        ),
        (
            "svec_model_on_c10_test",
            svec_bundle,
            best_c10_summary,
            "C10",
            "Real protein expression of C10",
            "Predicted protein expression\nby SVEC model",
        ),
    ]

    rows: list[dict[str, object]] = []
    for slug, source_bundle, target_summary_path, target_condition, x_label, y_label in scenarios:
        y_true, y_pred, metrics = evaluate_on_target(source_bundle, target_summary_path, target_condition)
        out_pdf = OUT_DIR / f"{slug}.pdf"
        out_csv = OUT_DIR / f"{slug}.csv"
        plot_scatter_with_marginals(y_true, y_pred, metrics, x_label, y_label, out_pdf)
        pd.DataFrame({"real": y_true, "pred": y_pred}).to_csv(out_csv, index=False)
        rows.append(
            {
                "scenario": slug,
                "x_label": x_label,
                "y_label": y_label,
                "source_condition": source_bundle.condition,
                "source_seed": source_bundle.seed,
                "source_summary_path": str(source_bundle.summary_path),
                "target_condition": target_condition,
                "target_summary_path": str(target_summary_path),
                "pair_count": int(y_true.size),
                **metrics,
                "pdf": str(out_pdf),
                "csv": str(out_csv),
            }
        )

    pd.DataFrame(rows).to_csv(OUT_DIR / "phase3_cross_condition_scatter_metrics.csv", index=False)
    (OUT_DIR / "phase3_cross_condition_scatter_metrics.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
