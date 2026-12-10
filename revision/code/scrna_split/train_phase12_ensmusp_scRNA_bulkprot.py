#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import sparse as sp
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv, global_mean_pool
from torch_geometric.utils import add_self_loops, from_scipy_sparse_matrix


BASE_DIR = Path(__file__).resolve().parent
PHASE0_SCRIPT = BASE_DIR / "train_phase0_ensmusp_pseudobulk_raw_bulkprot.py"
DEFAULT_BUNDLE_DIR = Path("/mnt/md0/luying/c10_svec_training_bundle_20260329/ENSMUSP")
DEFAULT_PHASE0_DIR = BASE_DIR / "phase0_ensmusp_seed_grid_20260329" / "seed42"
DEFAULT_PPI_PATH = BASE_DIR / "data" / "msppic10SVEC.csv"
DEFAULT_OUTPUT_ROOT = BASE_DIR / "phase12_ensmusp_scRNA_bulkprot_from_seed42_20260329"


def load_protein_split(path, order_ids):
    """Shared protein split (4 Dec 2026): CSV protein_id,split (train/val/test), one split for phases 0, 1/2, 3 and both conditions."""
    df = pd.read_csv(path)
    lab = pd.Series(df["split"].astype(str).str.lower().to_numpy(), index=df["protein_id"].astype(str)).reindex(pd.Index(order_ids).astype(str))
    if lab.isna().any():
        raise ValueError(f"{int(lab.isna().sum())} proteins of the bundle order are missing from {path}")
    return lab.to_numpy()


def set_seed(seed: int = 0) -> None:
    print(f"seed = {seed}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class CellGraphSAGE(torch.nn.Module):
    def __init__(self, input_dim: int = 32, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv1 = SAGEConv(input_dim, hidden_dim, aggr="mean")
        self.bn1 = torch.nn.BatchNorm1d(hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim, aggr="mean")
        self.bn2 = torch.nn.BatchNorm1d(hidden_dim)
        self.dropout = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.gelu(x)
        x = self.dropout(x)
        return self.head(x).view(-1)


def load_phase0_module():
    spec = importlib.util.spec_from_file_location("phase0_ensmusp_module", PHASE0_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {PHASE0_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run ENSMUSP phase1 export (all-cell all-gene z from the selected phase0 bulk backbone) "
            "and phase2 bulk-supervised cell-graph training."
        )
    )
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--phase0-summary", type=Path, default=DEFAULT_PHASE0_DIR / "summary.json")
    parser.add_argument("--phase0-model", type=Path, default=DEFAULT_PHASE0_DIR / "best_model.pth")
    parser.add_argument("--ppi-path", type=Path, default=DEFAULT_PPI_PATH)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--protein-split-csv", default=None, help="shared protein split (protein_id,split); overrides the random split")
    parser.add_argument("--sc-normalize-target-sum", type=float, default=1e4)
    parser.add_argument("--phase1-batch-size", type=int, default=1)
    parser.add_argument("--phase1-progress-every", type=int, default=25)
    parser.add_argument("--phase2-k-neighbors", type=int, default=7)
    parser.add_argument("--phase2-n-pcs", type=int, default=20)
    parser.add_argument("--phase2-hidden-dim", type=int, default=64)
    parser.add_argument("--phase2-dropout", type=float, default=0.1)
    parser.add_argument("--phase2-batch-size", type=int, default=16)
    parser.add_argument("--phase2-epochs", type=int, default=3000)
    parser.add_argument("--phase2-patience", type=int, default=200)
    parser.add_argument("--phase2-lr", type=float, default=1e-3)
    parser.add_argument("--phase2-weight-decay", type=float, default=1e-4)
    parser.add_argument("--bulk-target-transform", choices=["none", "log2_median_nonzero"], default="none")
    parser.add_argument("--benchmark-truth-csv", type=Path, default=None)
    parser.add_argument("--benchmark-mapping-xlsx", type=Path, default=None)
    parser.add_argument("--condition", choices=["both", "C10", "SVEC"], default="both")
    return parser.parse_args()


def read_ordered_frame(path: Path, order_ids: pd.Index) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["protein_id"] = df["protein_id"].astype(str)
    return df.drop_duplicates("protein_id").set_index("protein_id").reindex(order_ids).reset_index()


def normalize_total_rows(matrix: np.ndarray, target_sum: float) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    row_sums = arr.sum(axis=1, keepdims=True)
    scales = np.zeros_like(row_sums, dtype=np.float32)
    nz = row_sums > 0
    scales[nz] = float(target_sum) / row_sums[nz]
    return arr * scales


def build_pca_knn_edge_index(cell_by_gene: np.ndarray, n_neighbors: int, n_pcs: int, seed: int) -> torch.Tensor:
    if cell_by_gene.shape[0] < 2:
        raise ValueError("Need at least 2 cells to build KNN graph.")
    values = np.nan_to_num(np.asarray(cell_by_gene, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    values = np.log1p(normalize_total_rows(values, target_sum=1e4))
    n_pcs = max(1, min(int(n_pcs), values.shape[0], values.shape[1]))
    reduced = PCA(n_components=n_pcs, random_state=seed).fit_transform(values)
    effective_neighbors = min(int(n_neighbors) + 1, reduced.shape[0])
    knn = NearestNeighbors(n_neighbors=effective_neighbors, metric="euclidean")
    knn.fit(reduced)
    _, indices = knn.kneighbors(reduced)
    rows: list[int] = []
    cols: list[int] = []
    for src in range(indices.shape[0]):
        for dst in indices[src, 1:]:
            rows.append(src)
            cols.append(int(dst))
            rows.append(int(dst))
            cols.append(src)
    edge_index = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)
    return edge_index


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2:
        return float("nan")
    if np.allclose(y_true, y_true[0]):
        return float("nan")
    return float(r2_score(y_true, y_pred))


def safe_corr_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return float("nan")
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    return float(pearsonr(x, y)[0])


def safe_corr_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return float("nan")
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    return float(spearmanr(x, y)[0])


def load_mapping_table(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Supplmentary file 3", header=None)
    header = raw.iloc[1].fillna("").astype(str).tolist()
    df = raw.iloc[2:].copy()
    df.columns = header
    keep_cols = ["Cell Barcode", "Annotation", "Common with Proteomics samples", "Cell type", "Condition"]
    df = df[keep_cols].copy()
    for col in keep_cols:
        df[col] = df[col].astype(str)
    df = df[(df["Cell Barcode"] != "nan") & (df["Common with Proteomics samples"] != "nan")].copy()
    return df.drop_duplicates(subset=["Cell Barcode", "Common with Proteomics samples"])


def transform_bulk_targets(values: np.ndarray, mode: str) -> tuple[np.ndarray, float | None]:
    arr = np.asarray(values, dtype=np.float32)
    if mode == "none":
        return arr.copy(), None
    if mode != "log2_median_nonzero":
        raise ValueError(f"Unsupported bulk target transform: {mode}")
    positive = np.isfinite(arr) & (arr > 0)
    if not np.any(positive):
        return np.full_like(arr, np.nan, dtype=np.float32), None
    median = float(np.median(arr[positive]))
    out = np.full_like(arr, np.nan, dtype=np.float32)
    finite = np.isfinite(arr)
    out[finite] = np.log2((np.maximum(arr[finite], 0.0) / max(median, 1e-6)) + 1.0).astype(np.float32)
    return out, median


def evaluate_graph_regression(
    model: CellGraphSAGE,
    graphs: list[Data],
    device: torch.device,
) -> tuple[dict[str, float], pd.DataFrame]:
    if not graphs:
        return {"loss": float("nan"), "r2": float("nan"), "count": 0}, pd.DataFrame()
    loader = DataLoader(graphs, batch_size=64, shuffle=False)
    preds: list[float] = []
    truths: list[float] = []
    rows: list[dict] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred_nodes = model(batch.x, batch.edge_index)
            pred_graph = global_mean_pool(pred_nodes.view(-1, 1), batch.batch).view(-1)
            y_true = batch.y.view(-1)
            preds.extend(pred_graph.detach().cpu().numpy().astype(np.float32).tolist())
            truths.extend(y_true.detach().cpu().numpy().astype(np.float32).tolist())
            graph_target_idx = batch.target_idx.detach().cpu().numpy().astype(int)
            graph_condition = batch.condition_idx.detach().cpu().numpy().astype(int)
            for idx, cond, pred_val, true_val in zip(graph_target_idx, graph_condition, pred_graph.detach().cpu().numpy(), y_true.detach().cpu().numpy()):
                rows.append(
                    {
                        "target_idx": int(idx),
                        "condition_idx": int(cond),
                        "pred": float(pred_val),
                        "truth": float(true_val),
                    }
                )
    pred_arr = np.asarray(preds, dtype=np.float32)
    true_arr = np.asarray(truths, dtype=np.float32)
    metrics = {
        "loss": float(np.mean((pred_arr - true_arr) ** 2)),
        "r2": safe_r2(true_arr, pred_arr),
        "count": int(true_arr.size),
    }
    return metrics, pd.DataFrame(rows)


def evaluate_scprotein_benchmark(
    model: CellGraphSAGE,
    z_all: np.ndarray,
    order_ids: pd.Index,
    cell_names: list[str],
    c10_cell_idx: np.ndarray,
    svec_cell_idx: np.ndarray,
    c10_edge_index: torch.Tensor,
    svec_edge_index: torch.Tensor,
    truth_csv: Path,
    mapping_xlsx: Path,
    condition: str,
    device: torch.device,
    output_dir: Path,
) -> dict[str, object]:
    truth_df = read_ordered_frame(truth_csv, order_ids)
    truth_cols = [c for c in truth_df.columns if c != "protein_id"]

    mapping_df = load_mapping_table(mapping_xlsx)
    mapping_df = mapping_df[
        mapping_df["Cell Barcode"].isin(cell_names) & mapping_df["Common with Proteomics samples"].isin(truth_cols)
    ].copy()
    mapping_df = mapping_df.drop_duplicates(subset=["Cell Barcode"])
    mapping_df = mapping_df.drop_duplicates(subset=["Common with Proteomics samples"])
    cell_to_idx = {name: idx for idx, name in enumerate(cell_names)}
    mapping_df["cell_idx"] = mapping_df["Cell Barcode"].map(cell_to_idx)
    mapping_df = mapping_df.sort_values("cell_idx").reset_index(drop=True)
    if mapping_df.empty:
        raise ValueError("No matched cells found for scProtein benchmark.")

    matched_truth_cols = mapping_df["Common with Proteomics samples"].astype(str).tolist()
    matched_cell_idx = mapping_df["cell_idx"].astype(int).to_numpy()
    matched_cell_type = mapping_df["Cell type"].astype(str).to_numpy()
    truth_matrix = truth_df.loc[:, matched_truth_cols].to_numpy(dtype=np.float32, copy=False)

    c10_local_lookup = {int(idx): pos for pos, idx in enumerate(c10_cell_idx.tolist())}
    svec_local_lookup = {int(idx): pos for pos, idx in enumerate(svec_cell_idx.tolist())}
    c10_eval_pos = np.where(np.isin(matched_cell_idx, c10_cell_idx))[0].astype(np.int64)
    svec_eval_pos = np.where(np.isin(matched_cell_idx, svec_cell_idx))[0].astype(np.int64)

    pred_matrix = np.full((len(order_ids), len(matched_truth_cols)), np.nan, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for gene_idx in range(len(order_ids)):
            if condition in {"both", "C10"} and c10_eval_pos.size:
                pred_c10_full = model(
                    torch.from_numpy(z_all[c10_cell_idx, gene_idx, :]).float().to(device),
                    c10_edge_index.to(device),
                ).detach().cpu().numpy().astype(np.float32, copy=False)
                c10_global_idx = matched_cell_idx[c10_eval_pos]
                c10_local_idx = np.asarray([c10_local_lookup[int(idx)] for idx in c10_global_idx], dtype=np.int64)
                pred_matrix[gene_idx, c10_eval_pos] = pred_c10_full[c10_local_idx]

            if condition in {"both", "SVEC"} and svec_eval_pos.size:
                pred_svec_full = model(
                    torch.from_numpy(z_all[svec_cell_idx, gene_idx, :]).float().to(device),
                    svec_edge_index.to(device),
                ).detach().cpu().numpy().astype(np.float32, copy=False)
                svec_global_idx = matched_cell_idx[svec_eval_pos]
                svec_local_idx = np.asarray([svec_local_lookup[int(idx)] for idx in svec_global_idx], dtype=np.int64)
                pred_matrix[gene_idx, svec_eval_pos] = pred_svec_full[svec_local_idx]

    rows: list[dict[str, object]] = []
    pearsons: list[float] = []
    spearmans: list[float] = []
    for col_idx, truth_col in enumerate(matched_truth_cols):
        truth_vec = truth_matrix[:, col_idx]
        pred_vec = pred_matrix[:, col_idx]
        valid = np.isfinite(truth_vec) & np.isfinite(pred_vec)
        pearson = safe_corr_pearson(pred_vec[valid], truth_vec[valid])
        spearman = safe_corr_spearman(pred_vec[valid], truth_vec[valid])
        pearsons.append(pearson)
        spearmans.append(spearman)
        rows.append(
            {
                "truth_sample": truth_col,
                "cell_barcode": str(mapping_df.iloc[col_idx]["Cell Barcode"]),
                "cell_type": str(mapping_df.iloc[col_idx]["Cell type"]),
                "pearson": pearson,
                "spearman": spearman,
                "n_labeled_proteins": int(valid.sum()),
            }
        )

    pred_df = pd.DataFrame(pred_matrix, columns=matched_truth_cols)
    pred_df.insert(0, "protein_id", order_ids.astype(str))
    pred_csv = output_dir / "phase2_pred_scprotein_benchmark.csv"
    pred_df.to_csv(pred_csv, index=False)

    truth_out = pd.DataFrame(truth_matrix, columns=matched_truth_cols)
    truth_out.insert(0, "protein_id", order_ids.astype(str))
    truth_csv_out = output_dir / "phase2_truth_scprotein_benchmark.csv"
    truth_out.to_csv(truth_csv_out, index=False)

    corr_df = pd.DataFrame(rows)
    corr_csv = output_dir / "phase2_scprotein_benchmark_cellwise_correlations.csv"
    corr_df.to_csv(corr_csv, index=False)
    mapping_csv = output_dir / "phase2_scprotein_benchmark_matched_cells.csv"
    mapping_df.to_csv(mapping_csv, index=False)

    return {
        "matched_cell_count": int(len(matched_cell_idx)),
        "matched_c10_count": int(c10_eval_pos.size),
        "matched_svec_count": int(svec_eval_pos.size),
        "mean_cell_pearson": float(np.nanmean(np.asarray(pearsons, dtype=np.float64))),
        "mean_cell_spearman": float(np.nanmean(np.asarray(spearmans, dtype=np.float64))),
        "pred_matrix_csv": str(pred_csv),
        "truth_matrix_csv": str(truth_csv_out),
        "cellwise_correlations_csv": str(corr_csv),
        "matched_cells_csv": str(mapping_csv),
    }


def export_phase1_all_gene_z(
    phase0_model,
    edge_index: torch.Tensor,
    seq_tensor: torch.Tensor,
    expr_log2_cells: np.ndarray,
    cell_names: list[str],
    gene_names: list[str],
    device: torch.device,
    progress_every: int,
) -> np.ndarray:
    z_all = np.zeros((expr_log2_cells.shape[0], expr_log2_cells.shape[1], 32), dtype=np.float32)
    phase0_model.eval()
    with torch.no_grad():
        for cell_idx in range(expr_log2_cells.shape[0]):
            data = Data(
                x=torch.from_numpy(expr_log2_cells[cell_idx]).float().view(-1, 1),
                edge_index=edge_index,
            )
            data.seq = seq_tensor
            data = data.to(device)
            _, z = phase0_model(data)
            z_all[cell_idx] = z.detach().cpu().numpy().astype(np.float32, copy=False)
            if (cell_idx + 1) % progress_every == 0 or (cell_idx + 1) == expr_log2_cells.shape[0]:
                print(f"Phase1 export z: {cell_idx + 1}/{expr_log2_cells.shape[0]} cells")
    return z_all


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    phase1_dir = output_root / "phase1"
    phase2_dir = output_root / "phase2"
    phase1_dir.mkdir(parents=True, exist_ok=True)
    phase2_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    phase0_module = load_phase0_module()
    phase0_summary = json.loads(args.phase0_summary.read_text(encoding="utf-8"))
    c10_scale = float(phase0_summary["c10_scale_median"])
    svec_scale = float(phase0_summary["svec_scale_median"])

    bundle_dir = Path(args.bundle_dir)
    order_df = pd.read_csv(bundle_dir / "bulk_pseudobulk_intersection_order_by_ENSMUSP.csv")
    order_ids = pd.Index(order_df["protein_id"].astype(str), name="protein_id")
    seq = np.load(bundle_dir / "all_sequence_outputs_by_bulk_pseudobulk_intersection_order_ENSMUSP.npy").astype(np.float32)
    if seq.shape[0] != len(order_ids):
        raise ValueError("Sequence embedding rows do not match ordered protein rows.")

    sc_rna_all = read_ordered_frame(bundle_dir / "scRNA_qc_cells_by_ENSMUSP_all.bulk_intersection.zero_filled.csv", order_ids)
    meta_all = pd.read_csv(bundle_dir / "scRNA_cell_metadata_all.for_training.csv")
    meta_all["cell_names"] = meta_all["cell_names"].astype(str)
    cell_names = [col for col in sc_rna_all.columns if col != "protein_id"]
    meta_all = meta_all.drop_duplicates("cell_names").set_index("cell_names").reindex(cell_names).reset_index()
    if meta_all["predicted_cell_type"].isna().any():
        raise ValueError("Some scRNA cells are missing metadata after alignment.")

    expr_gene_by_cell = sc_rna_all.drop(columns=["protein_id"]).to_numpy(dtype=np.float32)
    expr_cell_by_gene_raw = expr_gene_by_cell.T.copy()

    cell_type = meta_all["predicted_cell_type"].astype(str).to_numpy()
    cell_scale = np.where(cell_type == "SVEC", svec_scale, c10_scale).astype(np.float32)
    expr_cell_by_gene_phase1 = np.log2((expr_cell_by_gene_raw / np.maximum(cell_scale[:, None], 1e-6)) + 1.0).astype(np.float32)

    ppi_matrix = sp.coo_matrix(pd.read_csv(args.ppi_path)).astype(np.float32)
    edge_index, edge_weight = from_scipy_sparse_matrix(ppi_matrix)
    edge_index, edge_weight = add_self_loops(edge_index, edge_weight)
    edge_index = edge_index.to(device)

    phase0_model = phase0_module.NeuralGraphLinear().to(device)
    phase0_model.load_state_dict(torch.load(args.phase0_model, map_location=device))
    seq_tensor = torch.from_numpy(seq).float().to(device)

    print(f"Selected phase0 model: {args.phase0_model}")
    print(f"Phase0 summary: {args.phase0_summary}")
    print(f"Cells: {len(cell_names)} | Genes: {len(order_ids)} | Device: {device}")
    print(f"Phase1 scales: C10={c10_scale:.4f}, SVEC={svec_scale:.4f}")

    z_all = export_phase1_all_gene_z(
        phase0_model=phase0_model,
        edge_index=edge_index,
        seq_tensor=seq_tensor,
        expr_log2_cells=expr_cell_by_gene_phase1,
        cell_names=cell_names,
        gene_names=order_ids.astype(str).tolist(),
        device=device,
        progress_every=args.phase1_progress_every,
    )
    np.save(phase1_dir / "arrays_phase1_all_gene_z.npy", z_all)
    pd.DataFrame({"cell_name": cell_names, "cell_type": cell_type}).to_csv(phase1_dir / "phase1_cell_names.csv", index=False)
    pd.DataFrame({"protein_id": order_ids.astype(str)}).to_csv(phase1_dir / "phase1_all_gene_names.csv", index=False)
    phase1_summary = {
        "selected_phase0_summary": str(args.phase0_summary),
        "selected_phase0_model": str(args.phase0_model),
        "cell_count": int(len(cell_names)),
        "gene_count": int(len(order_ids)),
        "z_shape": list(z_all.shape),
        "c10_scale": float(c10_scale),
        "svec_scale": float(svec_scale),
        "phase2_cell_graph_source": "normalized_scRNA_log1p_PCA_KNN",
        "phase2_cell_graph_n_pcs": int(args.phase2_n_pcs),
        "phase2_cell_graph_k_neighbors": int(args.phase2_k_neighbors),
        "phase1_all_gene_z_npy": str(phase1_dir / "arrays_phase1_all_gene_z.npy"),
        "phase1_cell_names_csv": str(phase1_dir / "phase1_cell_names.csv"),
        "phase1_gene_names_csv": str(phase1_dir / "phase1_all_gene_names.csv"),
    }
    (phase1_dir / "phase1_export_summary.json").write_text(json.dumps(phase1_summary, indent=2), encoding="utf-8")

    c10_cell_idx = np.where(cell_type == "C10")[0].astype(np.int64)
    svec_cell_idx = np.where(cell_type == "SVEC")[0].astype(np.int64)
    c10_edge_index = build_pca_knn_edge_index(
        expr_cell_by_gene_raw[c10_cell_idx],
        n_neighbors=args.phase2_k_neighbors,
        n_pcs=args.phase2_n_pcs,
        seed=args.seed,
    )
    svec_edge_index = build_pca_knn_edge_index(
        expr_cell_by_gene_raw[svec_cell_idx],
        n_neighbors=args.phase2_k_neighbors,
        n_pcs=args.phase2_n_pcs,
        seed=args.seed,
    )

    bulk_ref = pd.read_csv(bundle_dir / "bulk_training_reference_by_ENSMUSP.csv")
    bulk_ref["protein_id"] = bulk_ref["protein_id"].astype(str)
    bulk_ref = bulk_ref.drop_duplicates("protein_id").set_index("protein_id").reindex(order_ids).reset_index()
    bulk_c10_raw = pd.to_numeric(bulk_ref["bulk_protein_mean_C10"], errors="coerce").to_numpy(dtype=np.float32)
    bulk_svec_raw = pd.to_numeric(bulk_ref["bulk_protein_mean_SVEC"], errors="coerce").to_numpy(dtype=np.float32)
    bulk_c10, bulk_c10_median = transform_bulk_targets(bulk_c10_raw, args.bulk_target_transform)
    bulk_svec, bulk_svec_median = transform_bulk_targets(bulk_svec_raw, args.bulk_target_transform)
    if args.condition == "C10":
        supervised_union = np.where(np.isfinite(bulk_c10))[0].astype(np.int64)
    elif args.condition == "SVEC":
        supervised_union = np.where(np.isfinite(bulk_svec))[0].astype(np.int64)
    else:
        supervised_union = np.where(np.isfinite(bulk_c10) | np.isfinite(bulk_svec))[0].astype(np.int64)
    if args.protein_split_csv:
        lab = load_protein_split(args.protein_split_csv, order_ids)
        train_gene_idx, val_gene_idx, test_gene_idx = (supervised_union[lab[supervised_union] == k] for k in ("train", "val", "test"))
    else:
        train_gene_idx, temp_gene_idx = train_test_split(supervised_union, test_size=0.25, random_state=args.seed)
        val_gene_idx, test_gene_idx = train_test_split(temp_gene_idx, test_size=1.0 / 3.0, random_state=args.seed)

    split_map = np.full((len(order_ids),), "unused", dtype=object)
    split_map[train_gene_idx] = "train"
    split_map[val_gene_idx] = "val"
    split_map[test_gene_idx] = "test"

    def build_graphs_for_split(split_indices: np.ndarray) -> list[Data]:
        graphs: list[Data] = []
        for gene_idx in split_indices.tolist():
            if args.condition in {"both", "C10"} and np.isfinite(bulk_c10[gene_idx]):
                graph = Data(
                    x=torch.from_numpy(z_all[c10_cell_idx, gene_idx, :]).float(),
                    edge_index=c10_edge_index.clone(),
                    y=torch.tensor([float(bulk_c10[gene_idx])], dtype=torch.float32),
                )
                graph.target_idx = torch.tensor([gene_idx], dtype=torch.long)
                graph.condition_idx = torch.tensor([0], dtype=torch.long)
                graphs.append(graph)
            if args.condition in {"both", "SVEC"} and np.isfinite(bulk_svec[gene_idx]):
                graph = Data(
                    x=torch.from_numpy(z_all[svec_cell_idx, gene_idx, :]).float(),
                    edge_index=svec_edge_index.clone(),
                    y=torch.tensor([float(bulk_svec[gene_idx])], dtype=torch.float32),
                )
                graph.target_idx = torch.tensor([gene_idx], dtype=torch.long)
                graph.condition_idx = torch.tensor([1], dtype=torch.long)
                graphs.append(graph)
        return graphs

    train_graphs = build_graphs_for_split(train_gene_idx)
    val_graphs = build_graphs_for_split(val_gene_idx)
    test_graphs = build_graphs_for_split(test_gene_idx)
    if not train_graphs:
        raise ValueError("Phase2 requires at least one training graph.")

    train_loader = DataLoader(train_graphs, batch_size=args.phase2_batch_size, shuffle=True)
    model = CellGraphSAGE(input_dim=z_all.shape[2], hidden_dim=args.phase2_hidden_dim, dropout=args.phase2_dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.phase2_lr, weight_decay=args.phase2_weight_decay)

    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_val_r2 = float("-inf")
    patience_counter = 0
    history: list[dict] = []

    for epoch in range(1, args.phase2_epochs + 1):
        model.train()
        total_loss = 0.0
        total_graphs = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred_nodes = model(batch.x, batch.edge_index)
            pred_graph = global_mean_pool(pred_nodes.view(-1, 1), batch.batch).view(-1)
            loss = F.mse_loss(pred_graph, batch.y.view(-1))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * int(batch.num_graphs)
            total_graphs += int(batch.num_graphs)

        train_metrics, _ = evaluate_graph_regression(model, train_graphs, device=device)
        val_metrics, _ = evaluate_graph_regression(model, val_graphs, device=device)
        test_metrics, _ = evaluate_graph_regression(model, test_graphs, device=device)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss_loader": total_loss / float(max(total_graphs, 1)),
                "train_loss_eval": float(train_metrics["loss"]),
                "train_r2": float(train_metrics["r2"]),
                "val_loss": float(val_metrics["loss"]),
                "val_r2": float(val_metrics["r2"]),
                "test_loss": float(test_metrics["loss"]),
                "test_r2": float(test_metrics["r2"]),
            }
        )
        print(
            f"Phase2 Epoch {epoch:03d} | "
            f"Train Loss {train_metrics['loss']:.4f} R2 {train_metrics['r2']:.4f} | "
            f"Val Loss {val_metrics['loss']:.4f} R2 {val_metrics['r2']:.4f} | "
            f"Test Loss {test_metrics['loss']:.4f} R2 {test_metrics['r2']:.4f}"
        )
        if val_metrics["r2"] > best_val_r2:
            best_val_r2 = float(val_metrics["r2"])
            best_epoch = int(epoch)
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= args.phase2_patience:
            print(f"Phase2 early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), phase2_dir / "phase2_cell_graph_best.pth")
    history_df = pd.DataFrame(history)
    history_df.to_csv(phase2_dir / "phase2_history.csv", index=False)

    train_metrics, train_pred_df = evaluate_graph_regression(model, train_graphs, device=device)
    val_metrics, val_pred_df = evaluate_graph_regression(model, val_graphs, device=device)
    test_metrics, test_pred_df = evaluate_graph_regression(model, test_graphs, device=device)
    pred_df = pd.concat(
        [
            train_pred_df.assign(split="train"),
            val_pred_df.assign(split="val"),
            test_pred_df.assign(split="test"),
        ],
        ignore_index=True,
    )
    pred_df["protein_id"] = pred_df["target_idx"].map(lambda idx: str(order_ids[int(idx)]))
    pred_df["condition"] = pred_df["condition_idx"].map({0: "C10", 1: "SVEC"})
    pred_df.to_csv(phase2_dir / "phase2_bulk_predictions.csv", index=False)

    target_df = pd.DataFrame(
        {
            "protein_id": order_ids.astype(str),
            "bulk_mean_C10_raw": bulk_c10_raw,
            "bulk_mean_SVEC_raw": bulk_svec_raw,
            "bulk_mean_C10": bulk_c10,
            "bulk_mean_SVEC": bulk_svec,
            "split": split_map,
            "is_supervised": np.isin(np.arange(len(order_ids)), supervised_union).astype(np.int8),
        }
    )
    target_df.to_csv(phase2_dir / "phase2_supervision_targets.csv", index=False)

    phase2_summary = {
        "selected_phase0_model": str(args.phase0_model),
        "selected_phase0_summary": str(args.phase0_summary),
        "condition": str(args.condition),
        "device": str(device),
        "seed": int(args.seed),
        "cell_count_total": int(len(cell_names)),
        "cell_count_c10": int(len(c10_cell_idx)),
        "cell_count_svec": int(len(svec_cell_idx)),
        "gene_count_total": int(len(order_ids)),
        "supervised_gene_union_count": int(len(supervised_union)),
        "train_gene_count": int(len(train_gene_idx)),
        "val_gene_count": int(len(val_gene_idx)),
        "test_gene_count": int(len(test_gene_idx)),
        "train_graph_count": int(len(train_graphs)),
        "val_graph_count": int(len(val_graphs)),
        "test_graph_count": int(len(test_graphs)),
        "phase2_k_neighbors": int(args.phase2_k_neighbors),
        "phase2_n_pcs": int(args.phase2_n_pcs),
        "phase2_cell_graph_source": "normalized_scRNA_log1p_PCA_KNN",
        "bulk_target_transform": str(args.bulk_target_transform),
        "bulk_target_median_c10": None if bulk_c10_median is None else float(bulk_c10_median),
        "bulk_target_median_svec": None if bulk_svec_median is None else float(bulk_svec_median),
        "phase2_best_epoch": int(best_epoch),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "phase1_all_gene_z_npy": str(phase1_dir / "arrays_phase1_all_gene_z.npy"),
        "phase2_model_path": str(phase2_dir / "phase2_cell_graph_best.pth"),
        "phase2_history_csv": str(phase2_dir / "phase2_history.csv"),
        "phase2_predictions_csv": str(phase2_dir / "phase2_bulk_predictions.csv"),
        "phase2_supervision_targets_csv": str(phase2_dir / "phase2_supervision_targets.csv"),
    }

    if args.benchmark_truth_csv and args.benchmark_mapping_xlsx:
        benchmark_dir = phase2_dir / "benchmark_scprotein"
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        benchmark_summary = evaluate_scprotein_benchmark(
            model=model,
            z_all=z_all,
            order_ids=order_ids,
            cell_names=cell_names,
            c10_cell_idx=c10_cell_idx,
            svec_cell_idx=svec_cell_idx,
            c10_edge_index=c10_edge_index,
            svec_edge_index=svec_edge_index,
            truth_csv=Path(args.benchmark_truth_csv),
            mapping_xlsx=Path(args.benchmark_mapping_xlsx),
            condition=str(args.condition),
            device=device,
            output_dir=benchmark_dir,
        )
        phase2_summary["benchmark_truth_csv"] = str(args.benchmark_truth_csv)
        phase2_summary["benchmark_mapping_xlsx"] = str(args.benchmark_mapping_xlsx)
        phase2_summary["benchmark_scprotein"] = benchmark_summary

    (phase2_dir / "phase2_summary.json").write_text(json.dumps(phase2_summary, indent=2), encoding="utf-8")

    print("Phase1 export finished.")
    print(f"Phase1 z: {phase1_dir / 'arrays_phase1_all_gene_z.npy'}")
    print("Phase2 training finished.")
    print(f"Phase2 summary: {phase2_dir / 'phase2_summary.json'}")


if __name__ == "__main__":
    main()
