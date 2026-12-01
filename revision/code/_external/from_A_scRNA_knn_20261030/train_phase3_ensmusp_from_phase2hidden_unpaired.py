#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_BUNDLE_DIR = Path("/mnt/md0/luying/c10_svec_training_bundle_20260329/ENSMUSP")
DEFAULT_PHASE2_SUMMARY = BASE_DIR / "phase2_ensmusp_seed_grid_from_phase1z_20260329" / "seed12" / "phase2_summary.json"
DEFAULT_PHASE2_MODEL = BASE_DIR / "phase2_ensmusp_seed_grid_from_phase1z_20260329" / "seed12" / "phase2_cell_graph_best.pth"
DEFAULT_PHASE1_Z = BASE_DIR / "phase12_ensmusp_scRNA_bulkprot_from_seed42_20260329" / "phase1" / "arrays_phase1_all_gene_z.npy"
DEFAULT_PHASE1_CELL_NAMES = BASE_DIR / "phase12_ensmusp_scRNA_bulkprot_from_seed42_20260329" / "phase1" / "phase1_cell_names.csv"
DEFAULT_PHASE1_GENE_NAMES = BASE_DIR / "phase12_ensmusp_scRNA_bulkprot_from_seed42_20260329" / "phase1" / "phase1_all_gene_names.csv"
DEFAULT_HIDDEN_CACHE_ROOT = BASE_DIR / "phase3_ensmusp_phase2hidden_cache_seed12_20260329"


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


class Phase2CellGraph(torch.nn.Module):
    def __init__(self, input_dim: int = 32, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv1 = SAGEConv(input_dim, hidden_dim, aggr="mean")
        self.bn1 = torch.nn.BatchNorm1d(hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim, aggr="mean")
        self.bn2 = torch.nn.BatchNorm1d(hidden_dim)
        self.dropout = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(hidden_dim, 1)

    def encode_hidden(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.gelu(x)
        x = self.dropout(x)
        return x

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        hidden = self.encode_hidden(x, edge_index)
        return self.head(hidden).view(-1)


class Phase3CellGraph(torch.nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 64, dropout: float = 0.1) -> None:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "ENSMUSP phase3 trainer using phase2 hidden z and the trained cell graph. "
            "Because scRNA and scProtein cells are unpaired, supervision uses per-fraction "
            "single-cell distribution matching across proteins."
        )
    )
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--phase2-summary", type=Path, default=DEFAULT_PHASE2_SUMMARY)
    parser.add_argument("--phase2-model", type=Path, default=DEFAULT_PHASE2_MODEL)
    parser.add_argument("--phase1-z", type=Path, default=DEFAULT_PHASE1_Z)
    parser.add_argument("--phase1-cell-names", type=Path, default=DEFAULT_PHASE1_CELL_NAMES)
    parser.add_argument("--phase1-gene-names", type=Path, default=DEFAULT_PHASE1_GENE_NAMES)
    parser.add_argument("--hidden-cache-root", type=Path, default=DEFAULT_HIDDEN_CACHE_ROOT)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--phase3-hidden-dim", type=int, default=64)
    parser.add_argument("--phase3-dropout", type=float, default=0.1)
    parser.add_argument("--phase3-batch-size", type=int, default=16)
    parser.add_argument("--phase3-epochs", type=int, default=1000)
    parser.add_argument("--phase3-patience", type=int, default=100)
    parser.add_argument("--phase3-lr", type=float, default=1e-3)
    parser.add_argument("--phase3-weight-decay", type=float, default=1e-4)
    parser.add_argument("--phase2-k-neighbors", type=int, default=None)
    parser.add_argument(
        "--eligible-mode",
        choices=["all", "nonzero_scprotein"],
        default="nonzero_scprotein",
        help="How to choose eligible proteins for the phase3 split. "
        "Use 'all' to avoid label-based filtering (no leakage).",
    )
    parser.add_argument("--dist-weight", type=float, default=1.0)
    parser.add_argument("--mean-weight", type=float, default=0.25)
    parser.add_argument("--std-weight", type=float, default=0.10)
    parser.add_argument("--export-progress-every", type=int, default=250)
    parser.add_argument("--cache-dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--only-export-hidden", action="store_true")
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
    return torch.tensor(np.vstack([rows, cols]), dtype=torch.long)


def build_shared_inputs(
    bundle_dir: Path,
    phase1_z_path: Path,
    phase1_cell_names_path: Path,
    phase1_gene_names_path: Path,
    k_neighbors: int,
    n_pcs: int,
    seed: int,
) -> dict[str, object]:
    z_all = np.load(phase1_z_path, mmap_mode="r")
    phase1_cell_df = pd.read_csv(phase1_cell_names_path)
    phase1_gene_df = pd.read_csv(phase1_gene_names_path)
    cell_names = phase1_cell_df["cell_name"].astype(str).tolist()
    order_ids = pd.Index(phase1_gene_df["protein_id"].astype(str), name="protein_id")

    sc_rna_all = read_ordered_frame(bundle_dir / "scRNA_qc_cells_by_ENSMUSP_all.bulk_intersection.zero_filled.csv", order_ids)
    if [col for col in sc_rna_all.columns if col != "protein_id"] != cell_names:
        raise ValueError("Phase1 cell names do not match scRNA matrix order.")

    meta_all = pd.read_csv(bundle_dir / "scRNA_cell_metadata_all.for_training.csv")
    meta_all["cell_names"] = meta_all["cell_names"].astype(str)
    meta_all = meta_all.drop_duplicates("cell_names").set_index("cell_names").reindex(cell_names).reset_index()
    if meta_all["predicted_cell_type"].isna().any():
        raise ValueError("Some scRNA cells are missing metadata.")
    cell_type = meta_all["predicted_cell_type"].astype(str).to_numpy()

    expr_gene_by_cell = sc_rna_all.drop(columns=["protein_id"]).to_numpy(dtype=np.float32)
    expr_cell_by_gene = expr_gene_by_cell.T.copy()

    c10_cell_idx = np.where(cell_type == "C10")[0].astype(np.int64)
    svec_cell_idx = np.where(cell_type == "SVEC")[0].astype(np.int64)
    c10_edge_index = build_pca_knn_edge_index(expr_cell_by_gene[c10_cell_idx], n_neighbors=k_neighbors, n_pcs=n_pcs, seed=seed)
    svec_edge_index = build_pca_knn_edge_index(expr_cell_by_gene[svec_cell_idx], n_neighbors=k_neighbors, n_pcs=n_pcs, seed=seed)

    return {
        "z_all": z_all,
        "cell_names": cell_names,
        "order_ids": order_ids,
        "cell_type": cell_type,
        "c10_cell_idx": c10_cell_idx,
        "svec_cell_idx": svec_cell_idx,
        "c10_edge_index": c10_edge_index,
        "svec_edge_index": svec_edge_index,
    }


def export_hidden_cache_if_needed(
    args: argparse.Namespace,
    device: torch.device,
    k_neighbors: int,
) -> dict[str, Path]:
    cache_root = Path(args.hidden_cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    hidden_npy = cache_root / "phase2_hidden_all.npy"
    cell_csv = cache_root / "phase2_hidden_cell_names.csv"
    gene_csv = cache_root / "phase2_hidden_gene_names.csv"
    summary_json = cache_root / "phase2_hidden_export_summary.json"

    if hidden_npy.exists() and cell_csv.exists() and gene_csv.exists() and summary_json.exists():
        return {
            "hidden_npy": hidden_npy,
            "cell_csv": cell_csv,
            "gene_csv": gene_csv,
            "summary_json": summary_json,
        }

    shared = build_shared_inputs(
        bundle_dir=Path(args.bundle_dir),
        phase1_z_path=Path(args.phase1_z),
        phase1_cell_names_path=Path(args.phase1_cell_names),
        phase1_gene_names_path=Path(args.phase1_gene_names),
        k_neighbors=k_neighbors,
        n_pcs=20,
        seed=int(args.seed),
    )
    z_all = shared["z_all"]
    order_ids = shared["order_ids"]
    cell_names = shared["cell_names"]
    c10_cell_idx = shared["c10_cell_idx"]
    svec_cell_idx = shared["svec_cell_idx"]
    c10_edge_index = shared["c10_edge_index"].to(device)
    svec_edge_index = shared["svec_edge_index"].to(device)

    phase2_model = Phase2CellGraph(input_dim=int(z_all.shape[2]), hidden_dim=64, dropout=0.1).to(device)
    phase2_state = torch.load(args.phase2_model, map_location=device)
    if isinstance(phase2_state, dict) and "model_state" in phase2_state:
        phase2_model.load_state_dict(phase2_state["model_state"])
    elif isinstance(phase2_state, dict) and "best_state" in phase2_state:
        phase2_model.load_state_dict(phase2_state["best_state"])
    else:
        phase2_model.load_state_dict(phase2_state)
    phase2_model.eval()

    out_dtype = np.float16 if args.cache_dtype == "float16" else np.float32
    hidden_all = np.zeros((len(cell_names), len(order_ids), 64), dtype=out_dtype)
    with torch.no_grad():
        for gene_idx in range(len(order_ids)):
            x_c10 = torch.from_numpy(np.asarray(z_all[c10_cell_idx, gene_idx, :], dtype=np.float32)).to(device)
            x_svec = torch.from_numpy(np.asarray(z_all[svec_cell_idx, gene_idx, :], dtype=np.float32)).to(device)
            h_c10 = phase2_model.encode_hidden(x_c10, c10_edge_index).detach().cpu().numpy().astype(out_dtype, copy=False)
            h_svec = phase2_model.encode_hidden(x_svec, svec_edge_index).detach().cpu().numpy().astype(out_dtype, copy=False)
            hidden_all[c10_cell_idx, gene_idx, :] = h_c10
            hidden_all[svec_cell_idx, gene_idx, :] = h_svec
            if (gene_idx + 1) % int(args.export_progress_every) == 0 or (gene_idx + 1) == len(order_ids):
                print(f"Export phase2 hidden z: {gene_idx + 1}/{len(order_ids)} genes")

    np.save(hidden_npy, hidden_all)
    pd.DataFrame({"cell_name": cell_names}).to_csv(cell_csv, index=False)
    pd.DataFrame({"protein_id": order_ids.astype(str)}).to_csv(gene_csv, index=False)
    summary = {
        "phase2_model": str(args.phase2_model),
        "phase1_z": str(args.phase1_z),
        "shape": [int(hidden_all.shape[0]), int(hidden_all.shape[1]), int(hidden_all.shape[2])],
        "dtype": str(args.cache_dtype),
        "k_neighbors": int(k_neighbors),
        "cell_graph_source": "normalized_scRNA_log1p_PCA_KNN",
        "hidden_npy": str(hidden_npy),
        "cell_csv": str(cell_csv),
        "gene_csv": str(gene_csv),
    }
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "hidden_npy": hidden_npy,
        "cell_csv": cell_csv,
        "gene_csv": gene_csv,
        "summary_json": summary_json,
    }


def interpolate_sorted_truth(truth_sorted: torch.Tensor, target_len: int) -> torch.Tensor:
    truth_sorted = truth_sorted.view(1, 1, -1)
    if truth_sorted.shape[-1] == target_len:
        return truth_sorted.view(-1)
    resized = F.interpolate(truth_sorted, size=target_len, mode="linear", align_corners=True)
    return resized.view(-1)


def batch_distribution_loss(
    pred_nodes: torch.Tensor,
    batch,
    dist_weight: float,
    mean_weight: float,
    std_weight: float,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    ptr = batch.ptr
    y_dist = batch.y_dist
    y_mean = batch.y_mean.view(-1)
    y_std = batch.y_std.view(-1)
    for i in range(len(ptr) - 1):
        start = int(ptr[i].item())
        end = int(ptr[i + 1].item())
        pred_i = pred_nodes[start:end]
        pred_sorted = torch.sort(pred_i)[0]
        truth_sorted = torch.sort(y_dist[i].view(-1))[0]
        truth_interp = interpolate_sorted_truth(truth_sorted, pred_sorted.numel())
        dist_loss = F.mse_loss(pred_sorted, truth_interp)
        mean_loss = F.mse_loss(pred_i.mean().view(1), y_mean[i].view(1))
        pred_std = pred_i.std(unbiased=False)
        std_loss = F.mse_loss(pred_std.view(1), y_std[i].view(1))
        losses.append((dist_weight * dist_loss) + (mean_weight * mean_loss) + (std_weight * std_loss))
    return torch.stack(losses).mean()


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2:
        return float("nan")
    if np.allclose(y_true, y_true[0]):
        return float("nan")
    return float(r2_score(y_true, y_pred))


def evaluate_split(model: Phase3CellGraph, graphs: list[Data], device: torch.device) -> tuple[dict[str, float], pd.DataFrame]:
    if not graphs:
        return {"loss": float("nan"), "mean_r2": float("nan"), "mean_pearson": float("nan"), "count": 0}, pd.DataFrame()
    loader = DataLoader(graphs, batch_size=32, shuffle=False)
    rows: list[dict] = []
    losses: list[float] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred_nodes = model(batch.x, batch.edge_index)
            loss = batch_distribution_loss(
                pred_nodes=pred_nodes,
                batch=batch,
                dist_weight=1.0,
                mean_weight=0.25,
                std_weight=0.10,
            )
            losses.append(float(loss.item()))
            ptr = batch.ptr
            for i in range(len(ptr) - 1):
                start = int(ptr[i].item())
                end = int(ptr[i + 1].item())
                pred_i = pred_nodes[start:end].detach().cpu().numpy().astype(np.float32)
                truth_i = batch.y_dist[i].detach().cpu().numpy().astype(np.float32)
                pred_mean = float(np.mean(pred_i))
                truth_mean = float(np.mean(truth_i))
                pred_sorted = np.sort(pred_i)
                truth_sorted = np.sort(truth_i)
                truth_interp = np.interp(
                    np.linspace(0.0, 1.0, num=pred_sorted.size, dtype=np.float64),
                    np.linspace(0.0, 1.0, num=truth_sorted.size, dtype=np.float64),
                    truth_sorted.astype(np.float64),
                ).astype(np.float32)
                pearson = float(np.corrcoef(pred_sorted, truth_interp)[0, 1]) if pred_sorted.size > 1 else float("nan")
                rows.append(
                    {
                        "target_idx": int(batch.target_idx[i].item()),
                        "condition_idx": int(batch.condition_idx[i].item()),
                        "pred_mean": pred_mean,
                        "truth_mean": truth_mean,
                        "pred_std": float(np.std(pred_i)),
                        "truth_std": float(np.std(truth_i)),
                        "dist_pearson": pearson,
                    }
                )
    df = pd.DataFrame(rows)
    mean_r2 = safe_r2(df["truth_mean"].to_numpy(dtype=np.float32), df["pred_mean"].to_numpy(dtype=np.float32))
    mean_pearson = float(df["dist_pearson"].mean()) if not df.empty else float("nan")
    metrics = {
        "loss": float(np.mean(losses)),
        "mean_r2": mean_r2,
        "mean_pearson": mean_pearson,
        "count": int(len(df)),
    }
    return metrics, df


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    for subdir in ("models", "tables", "reports", "arrays"):
        (output_root / subdir).mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.phase2_k_neighbors is not None:
        k_neighbors = int(args.phase2_k_neighbors)
    else:
        phase2_summary = json.loads(Path(args.phase2_summary).read_text(encoding="utf-8"))
        k_neighbors = int(phase2_summary.get("phase2_k_neighbors", 7))
        phase2_n_pcs = int(phase2_summary.get("phase2_n_pcs", 20))
    if args.phase2_k_neighbors is not None:
        phase2_n_pcs = 20

    cache_paths = export_hidden_cache_if_needed(args=args, device=device, k_neighbors=k_neighbors)
    if args.only_export_hidden:
        print(f"phase2 hidden cache ready: {cache_paths['hidden_npy']}")
        return

    shared = build_shared_inputs(
        bundle_dir=Path(args.bundle_dir),
        phase1_z_path=Path(args.phase1_z),
        phase1_cell_names_path=Path(args.phase1_cell_names),
        phase1_gene_names_path=Path(args.phase1_gene_names),
        k_neighbors=k_neighbors,
        n_pcs=phase2_n_pcs,
        seed=int(args.seed),
    )
    hidden_all = np.load(cache_paths["hidden_npy"], mmap_mode="r")
    cell_names = shared["cell_names"]
    order_ids = shared["order_ids"]
    c10_cell_idx = shared["c10_cell_idx"]
    svec_cell_idx = shared["svec_cell_idx"]
    c10_edge_index = shared["c10_edge_index"]
    svec_edge_index = shared["svec_edge_index"]

    sc_pro_all = read_ordered_frame(Path(args.bundle_dir) / "scProtein_by_ENSMUSP_all.bulk_intersection.zero_filled.csv", order_ids)
    sc_pro_meta = pd.read_csv(Path(args.bundle_dir) / "scProtein_cell_metadata_all.for_training.csv")
    sc_pro_cells = [col for col in sc_pro_all.columns if col != "protein_id"]
    sc_pro_meta["cell_names"] = sc_pro_meta["cell_names"].astype(str)
    sc_pro_meta = sc_pro_meta.drop_duplicates("cell_names").set_index("cell_names").reindex(sc_pro_cells).reset_index()
    sc_pro_frac = sc_pro_meta["fraction"].astype(str).to_numpy()
    truth_all = sc_pro_all.drop(columns=["protein_id"]).to_numpy(dtype=np.float32).T.copy()  # cells x genes
    truth_c10 = truth_all[sc_pro_frac == "C10", :]
    truth_svec = truth_all[sc_pro_frac == "SVEC", :]

    if args.eligible_mode == "all":
        eligible_idx = np.arange(len(order_ids), dtype=np.int64)
    else:
        eligible_mask = np.any(truth_all != 0.0, axis=0)
        eligible_idx = np.flatnonzero(eligible_mask).astype(np.int64)
    if eligible_idx.size < 20:
        raise ValueError(f"Too few eligible proteins for phase3: {eligible_idx.size}")

    train_frac = float(args.train_frac)
    val_frac = float(args.val_frac)
    test_frac = 1.0 - train_frac - val_frac
    if test_frac <= 0:
        raise ValueError("train_frac + val_frac must be < 1.")
    train_idx, temp_idx = train_test_split(eligible_idx, test_size=(1.0 - train_frac), random_state=args.seed)
    val_relative = val_frac / (val_frac + test_frac)
    val_idx, test_idx = train_test_split(temp_idx, train_size=val_relative, random_state=args.seed)

    split_map = np.full((len(order_ids),), "unused", dtype=object)
    split_map[train_idx] = "train"
    split_map[val_idx] = "val"
    split_map[test_idx] = "test"

    def build_graphs(split_indices: np.ndarray) -> list[Data]:
        graphs: list[Data] = []
        for gene_idx in split_indices.tolist():
            truth_c10_vec = truth_c10[:, gene_idx].astype(np.float32)
            truth_svec_vec = truth_svec[:, gene_idx].astype(np.float32)
            graph_c10 = Data(
                x=torch.from_numpy(np.asarray(hidden_all[c10_cell_idx, gene_idx, :], dtype=np.float32)),
                edge_index=c10_edge_index.clone(),
            )
            graph_c10.y_dist = torch.from_numpy(truth_c10_vec).view(1, -1)
            graph_c10.y_mean = torch.tensor([float(np.mean(truth_c10_vec))], dtype=torch.float32)
            graph_c10.y_std = torch.tensor([float(np.std(truth_c10_vec))], dtype=torch.float32)
            graph_c10.target_idx = torch.tensor([gene_idx], dtype=torch.long)
            graph_c10.condition_idx = torch.tensor([0], dtype=torch.long)
            graphs.append(graph_c10)

            graph_svec = Data(
                x=torch.from_numpy(np.asarray(hidden_all[svec_cell_idx, gene_idx, :], dtype=np.float32)),
                edge_index=svec_edge_index.clone(),
            )
            graph_svec.y_dist = torch.from_numpy(truth_svec_vec).view(1, -1)
            graph_svec.y_mean = torch.tensor([float(np.mean(truth_svec_vec))], dtype=torch.float32)
            graph_svec.y_std = torch.tensor([float(np.std(truth_svec_vec))], dtype=torch.float32)
            graph_svec.target_idx = torch.tensor([gene_idx], dtype=torch.long)
            graph_svec.condition_idx = torch.tensor([1], dtype=torch.long)
            graphs.append(graph_svec)
        return graphs

    train_graphs = build_graphs(train_idx)
    val_graphs = build_graphs(val_idx)
    test_graphs = build_graphs(test_idx)

    train_loader = DataLoader(train_graphs, batch_size=int(args.phase3_batch_size), shuffle=True)
    model = Phase3CellGraph(input_dim=int(hidden_all.shape[2]), hidden_dim=int(args.phase3_hidden_dim), dropout=float(args.phase3_dropout)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(args.phase3_lr), weight_decay=float(args.phase3_weight_decay))

    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_val_r2 = float("-inf")
    patience_counter = 0
    history: list[dict] = []

    for epoch in range(1, int(args.phase3_epochs) + 1):
        model.train()
        train_loss_loader = 0.0
        train_graph_count = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred_nodes = model(batch.x, batch.edge_index)
            loss = batch_distribution_loss(
                pred_nodes=pred_nodes,
                batch=batch,
                dist_weight=float(args.dist_weight),
                mean_weight=float(args.mean_weight),
                std_weight=float(args.std_weight),
            )
            loss.backward()
            optimizer.step()
            train_loss_loader += float(loss.item()) * int(batch.num_graphs)
            train_graph_count += int(batch.num_graphs)

        train_metrics, _ = evaluate_split(model, train_graphs, device=device)
        val_metrics, _ = evaluate_split(model, val_graphs, device=device)
        test_metrics, _ = evaluate_split(model, test_graphs, device=device)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss_loader": train_loss_loader / float(max(train_graph_count, 1)),
                "train_loss_eval": float(train_metrics["loss"]),
                "train_mean_r2": float(train_metrics["mean_r2"]),
                "train_mean_pearson": float(train_metrics["mean_pearson"]),
                "val_loss": float(val_metrics["loss"]),
                "val_mean_r2": float(val_metrics["mean_r2"]),
                "val_mean_pearson": float(val_metrics["mean_pearson"]),
                "test_loss": float(test_metrics["loss"]),
                "test_mean_r2": float(test_metrics["mean_r2"]),
                "test_mean_pearson": float(test_metrics["mean_pearson"]),
            }
        )
        print(
            f"Phase3 Epoch {epoch:03d} | "
            f"Train Loss {train_metrics['loss']:.4f} MeanR2 {train_metrics['mean_r2']:.4f} | "
            f"Val Loss {val_metrics['loss']:.4f} MeanR2 {val_metrics['mean_r2']:.4f} | "
            f"Test Loss {test_metrics['loss']:.4f} MeanR2 {test_metrics['mean_r2']:.4f}"
        )
        if val_metrics["mean_r2"] > best_val_r2:
            best_val_r2 = float(val_metrics["mean_r2"])
            best_epoch = int(epoch)
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= int(args.phase3_patience):
            print(f"Phase3 early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), output_root / "models" / "phase3_cell_graph_best.pth")
    pd.DataFrame(history).to_csv(output_root / "tables" / "phase3_history.csv", index=False)

    train_metrics, train_df = evaluate_split(model, train_graphs, device=device)
    val_metrics, val_df = evaluate_split(model, val_graphs, device=device)
    test_metrics, test_df = evaluate_split(model, test_graphs, device=device)
    pred_df = pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="val"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )
    pred_df["protein_id"] = pred_df["target_idx"].map(lambda idx: str(order_ids[int(idx)]))
    pred_df["condition"] = pred_df["condition_idx"].map({0: "C10", 1: "SVEC"})
    pred_df.to_csv(output_root / "tables" / "phase3_distribution_predictions.csv", index=False)

    pred_matrix = np.zeros((len(cell_names), len(order_ids)), dtype=np.float32)
    c10_edge_device = c10_edge_index.to(device)
    svec_edge_device = svec_edge_index.to(device)
    model.eval()
    with torch.no_grad():
        for gene_idx in range(len(order_ids)):
            x_c10 = torch.from_numpy(np.asarray(hidden_all[c10_cell_idx, gene_idx, :], dtype=np.float32)).to(device)
            x_svec = torch.from_numpy(np.asarray(hidden_all[svec_cell_idx, gene_idx, :], dtype=np.float32)).to(device)
            pred_matrix[c10_cell_idx, gene_idx] = model(x_c10, c10_edge_device).detach().cpu().numpy().astype(np.float32, copy=False)
            pred_matrix[svec_cell_idx, gene_idx] = model(x_svec, svec_edge_device).detach().cpu().numpy().astype(np.float32, copy=False)

    np.save(output_root / "arrays" / "phase3_predicted_scprotein_raw.npy", pred_matrix)
    pd.DataFrame({"cell_name": cell_names}).to_csv(output_root / "tables" / "phase3_predicted_cell_names.csv", index=False)
    pd.DataFrame({"protein_id": order_ids.astype(str)}).to_csv(output_root / "tables" / "phase3_predicted_gene_names.csv", index=False)

    split_table = pd.DataFrame(
        {
            "protein_id": order_ids.astype(str),
            "split": split_map,
            "eligible_scprotein": np.isin(np.arange(len(order_ids)), eligible_idx).astype(np.int8),
        }
    )
    split_table.to_csv(output_root / "tables" / "phase3_target_split.csv", index=False)

    summary = {
        "phase2_summary": str(args.phase2_summary),
        "phase2_model": str(args.phase2_model),
        "phase1_z": str(args.phase1_z),
        "phase2_hidden_cache": str(cache_paths["hidden_npy"]),
        "device": str(device),
        "seed": int(args.seed),
        "cell_count_scRNA": int(len(cell_names)),
        "cell_count_scProtein": int(truth_all.shape[0]),
        "gene_count_total": int(len(order_ids)),
        "eligible_gene_count": int(len(eligible_idx)),
        "train_gene_count": int(len(train_idx)),
        "val_gene_count": int(len(val_idx)),
        "test_gene_count": int(len(test_idx)),
        "train_graph_count": int(len(train_graphs)),
        "val_graph_count": int(len(val_graphs)),
        "test_graph_count": int(len(test_graphs)),
        "phase2_k_neighbors": int(k_neighbors),
        "phase2_n_pcs": int(phase2_n_pcs),
        "cell_graph_source": "normalized_scRNA_log1p_PCA_KNN",
        "phase3_best_epoch": int(best_epoch),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "phase3_model_path": str(output_root / "models" / "phase3_cell_graph_best.pth"),
        "phase3_history_csv": str(output_root / "tables" / "phase3_history.csv"),
        "phase3_predictions_csv": str(output_root / "tables" / "phase3_distribution_predictions.csv"),
        "phase3_target_split_csv": str(output_root / "tables" / "phase3_target_split.csv"),
        "phase3_predicted_matrix_npy": str(output_root / "arrays" / "phase3_predicted_scprotein_raw.npy"),
        "note": (
            "scRNA and scProtein cells are unpaired in ENSMUSP, so phase3 uses per-fraction "
            "single-cell distribution matching loss rather than paired node-wise supervision."
        ),
    }
    (output_root / "reports" / "phase3_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("Phase3 training finished.")
    print(f"Phase3 summary: {output_root / 'reports' / 'phase3_summary.json'}")


if __name__ == "__main__":
    main()
