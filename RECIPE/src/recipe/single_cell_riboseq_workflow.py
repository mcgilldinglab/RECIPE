from __future__ import annotations

import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data

from .bulk_data import (
    strip_version,
    build_masks_from_target_values,
    load_fraction_average_expression,
    load_bulk_reference_table,
    load_ordered_cds_table,
    load_ppi_graph,
    merge_single_pause_file,
)
from .bulk_regression import (
    build_bulk_graph_from_dataframe,
    predict_bulk_outputs,
    rescale_target_with_train_median,
    train_single_graph_bulk,
)
from .bulk_regression import BulkConditionSpec
from .config import SINGLE_CELL_TRANSFER_CONFIG, SingleCellTransferConfig, with_single_cell_input_paths
from .models import RBULK, RSCHead
from .self_learning import run_self_learning
from .single_cell import (
    export_bulk_embeddings_for_cells,
    load_expression_matrix,
    load_metadata,
    load_pause_matrix,
)
from .utils import load_torch_checkpoint, remap_legacy_rbulk_state_dict, resolve_device, safe_r2, save_json, set_seed


# Default random state of the first-release phase-1 and phase-2 gene splits (bundled checkpoints were trained with it).
LEGACY_SPLIT_SEED = 42


def _load_model_state(
    model: torch.nn.Module, checkpoint_path: Path, device: torch.device, allow_full_pickle: bool = False
) -> torch.nn.Module:
    payload = load_torch_checkpoint(checkpoint_path, map_location=device, allow_full_pickle=allow_full_pickle)
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    if hasattr(payload, "state_dict"):
        payload = payload.state_dict()
    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported checkpoint payload type: {type(payload)!r}")
    cleaned = {key[7:] if key.startswith("module.") else key: value for key, value in payload.items()}
    cleaned, remapped_keys = remap_legacy_rbulk_state_dict(cleaned)
    incompatible = model.load_state_dict(cleaned, strict=False)
    load_report = {
        "path": str(checkpoint_path),
        "loaded_key_count": int(len(cleaned)),
        "remapped_legacy_key_count": int(len(remapped_keys)),
        "remapped_legacy_keys": remapped_keys,
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }
    setattr(model, "_recipe_load_report", load_report)
    if load_report["missing_keys"] or load_report["unexpected_keys"]:
        warnings.warn(
            f"Checkpoint loaded with key mismatch for {checkpoint_path}: "
            f"{len(load_report['missing_keys'])} missing, {len(load_report['unexpected_keys'])} unexpected.",
            RuntimeWarning,
            stacklevel=2,
        )
    return model


def _phase0_ordered_table(config: SingleCellTransferConfig) -> pd.DataFrame:
    ordered_df = load_ordered_cds_table(config.cds_csv, config.transcript_order_csv)
    ordered_df = merge_single_pause_file(
        ordered_df,
        config.phase0_pause_csv,
        config.phase0_pause_col,
        merge_on="transcript_id",
    )
    return ordered_df


def _phase1_ordered_table(config: SingleCellTransferConfig) -> pd.DataFrame:
    ordered_df = load_ordered_cds_table(config.cds_csv, config.transcript_order_csv)
    ordered_df = merge_single_pause_file(
        ordered_df,
        config.phase1_pause_csv,
        "phase1_pause",
        merge_on="transcript_id",
    )
    return ordered_df


def _build_notebook_phase0_data(
    seed: int,
    config: SingleCellTransferConfig,
) -> tuple[Data, dict[str, Any], pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw_cds_csv = config.cds_csv
    raw_order_csv = config.transcript_order_csv
    raw_bulk_reference_csv = config.bulk_reference_csv
    raw_pause_nc1_csv = config.phase0_pause_csv
    raw_sequence_npy = config.sequence_npy
    raw_ppi_csv = config.ppi_csv

    cds_df = pd.read_csv(raw_cds_csv).iloc[:, 1:9].copy()
    cds_df["transcript_id"] = strip_version(cds_df["transcript_id_x"])
    order_df = pd.read_csv(raw_order_csv)
    merged_df = cds_df.set_index("transcript_id").reindex(order_df["Unnamed: 0"]).reset_index(drop=True)
    merged_df.insert(0, "Unnamed: 0", order_df["Unnamed: 0"].astype(str).to_numpy())
    merged_df.fillna(0, inplace=True)
    merged_df["transcript_id"] = strip_version(merged_df["transcript_id_x"])

    merged_df3 = load_bulk_reference_table(raw_bulk_reference_csv)
    merged_df3["transcript_id"] = strip_version(merged_df3["transcript_id"])

    pausing = pd.read_csv(raw_pause_nc1_csv).copy()
    pausing.columns = ["protein_id", "High_Pause_Countsnc1", "transcript_id_x"]
    merged_df2 = pd.merge(merged_df, pausing, on="transcript_id_x", how="left")
    merged_df2["High_Pause_Countsnc1"] = merged_df2["High_Pause_Countsnc1"].fillna(0.0)
    merged_df2["transcript_id"] = strip_version(merged_df2["transcript_id"])

    set1 = set(merged_df2["Unnamed: 0"].astype(str))
    set2 = set(merged_df3["transcript_id"].astype(str))
    intersection = set1 & set2
    id_to_idx = {tid: idx for idx, tid in enumerate(merged_df2["Unnamed: 0"].astype(str))}
    # sorted(): iterating a set of strings depends on PYTHONHASHSEED, so the split would change between interpreter runs
    labeled_idx = np.asarray([id_to_idx[tid] for tid in sorted(intersection)], dtype=np.int64)

    train_idx, temp_idx = train_test_split(labeled_idx, test_size=0.25, random_state=seed)
    test_idx, val_idx = train_test_split(temp_idx, test_size=0.5, random_state=seed)

    x_values = np.log2((merged_df2[["rNC2"]].values / np.median(merged_df3[["rNC2"]].values)) + 1.0)
    y_values = np.log2((merged_df2[["NC3"]].values / np.median(merged_df3[["NC3"]].values)) + 1.0)
    sequence_embedding = np.load(raw_sequence_npy)
    edge_index, edge_weight = load_ppi_graph(raw_ppi_csv, add_loops=False)

    data = Data(
        x=torch.tensor(x_values, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_weight,
        y=torch.tensor(y_values, dtype=torch.float32),
    )
    data.pause = torch.tensor(
        np.asarray(merged_df2["High_Pause_Countsnc1"], dtype=np.float32).reshape(-1, 1),
        dtype=torch.float32,
    )
    data.seq = torch.tensor(sequence_embedding, dtype=torch.float32)

    is_labeled = torch.zeros(data.y.size(0), dtype=torch.bool)
    is_labeled[torch.tensor(labeled_idx, dtype=torch.long)] = True
    pool_idx = torch.where(~is_labeled)[0].cpu().numpy()

    summary = {
        "style": "notebook_phase0",
        "bulk_reference_csv": str(raw_bulk_reference_csv),
        "cds_csv": str(raw_cds_csv),
        "order_csv": str(raw_order_csv),
        "pause_csv": str(raw_pause_nc1_csv),
        "sequence_npy": str(raw_sequence_npy),
        "ppi_csv": str(raw_ppi_csv),
        "intersection_count": int(len(intersection)),
        "labeled_gene_count": int(len(labeled_idx)),
        "unlabeled_gene_count": int(len(pool_idx)),
        "x_reference_median": float(np.median(merged_df3[["rNC2"]].values)),
        "y_reference_median": float(np.median(merged_df3[["NC3"]].values)),
    }
    return data, summary, merged_df2, merged_df3, train_idx, val_idx, test_idx, pool_idx


def _notebook_seed_everything(seed: int) -> None:
    random_state = int(seed)
    import random

    random.seed(random_state)
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(random_state)
        torch.cuda.manual_seed_all(random_state)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class _NotebookEarlyStopping:
    def __init__(self, patience: int = 50):
        self.patience = patience
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def step(self, loss: float) -> None:
        if loss < self.best_loss:
            self.best_loss = loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


def _notebook_train_model(
    model: RBULK,
    data: Data,
    train_idx: torch.Tensor,
    y_true: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    patience: int = 50,
    max_epochs: int = 10000,
) -> dict[str, float]:
    early_stopping = _NotebookEarlyStopping(patience=patience)
    final_loss = float("nan")
    stop_epoch = max_epochs

    model.train()
    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        out, _ = model(data)
        loss = criterion(out[train_idx], y_true[train_idx])
        loss.backward()
        optimizer.step()

        final_loss = float(loss.item())
        early_stopping.step(final_loss)
        if early_stopping.early_stop:
            stop_epoch = epoch
            print(f"Early Stopping at Epoch {epoch} with Loss {final_loss:.4f}")
            break

    return {"loss": final_loss, "stop_epoch": float(stop_epoch)}


def _notebook_evaluate_model(
    model: RBULK,
    data: Data,
    idx: torch.Tensor,
    y_true: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        out, _ = model(data)
        pred = out[idx]
        target = y_true[idx]
        loss = float(nn.MSELoss()(pred, target).item())
        r2 = safe_r2(target.detach().cpu().numpy(), pred.detach().cpu().numpy())
    return {"loss": loss, "r2": r2}


def _run_notebook_self_learning(
    data: Data,
    y: torch.Tensor,
    model: RBULK,
    device: torch.device,
    seed: int,
    initial_labeled_idx: torch.Tensor,
    val_idx: torch.Tensor,
    pool_idx: torch.Tensor,
    batch_size: int = 300,
    max_rounds: int = 100,
    learning_rate: float = 7e-2,
    train_patience: int = 50,
    train_max_epochs: int = 10000,
) -> tuple[RBULK, torch.Tensor, dict[str, Any]]:
    criterion = nn.MSELoss()
    working_target = y.clone()
    train_idx = initial_labeled_idx.clone()
    current_pool = pool_idx.clone()

    print(f"Initial training set size: {len(train_idx)}")
    _notebook_seed_everything(seed)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    initial_fit = _notebook_train_model(
        model=model,
        data=data,
        train_idx=train_idx,
        y_true=working_target,
        optimizer=optimizer,
        criterion=criterion,
        patience=train_patience,
        max_epochs=train_max_epochs,
    )

    rounds: list[dict[str, float]] = [
        {
            "round": 0.0,
            "train_size": float(len(train_idx)),
            "loss": initial_fit["loss"],
            "stop_epoch": initial_fit["stop_epoch"],
        }
    ]

    for round_num in range(max_rounds):
        if len(current_pool) == 0:
            print("No unlabeled samples remain; self-training is complete.")
            break

        model.eval()
        with torch.no_grad():
            outputs, _ = model(data)

        select_size = min(batch_size, len(current_pool))
        selected_idx = current_pool[:select_size]
        pseudo_labels = outputs[selected_idx].detach()
        working_target[selected_idx] = pseudo_labels
        train_idx = torch.cat([train_idx, selected_idx], dim=0)
        current_pool = current_pool[select_size:]

        print(
            f"Self-training round {round_num + 1}: added {select_size} pseudo-labeled samples; "
            f"training set size is now {len(train_idx)}"
        )
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        fit_result = _notebook_train_model(
            model=model,
            data=data,
            train_idx=train_idx,
            y_true=working_target,
            optimizer=optimizer,
            criterion=criterion,
            patience=train_patience,
            max_epochs=train_max_epochs,
        )
        rounds.append(
            {
                "round": float(round_num + 1),
                "new_pseudo_labels": float(select_size),
                "train_size": float(len(train_idx)),
                "loss": fit_result["loss"],
                "stop_epoch": fit_result["stop_epoch"],
            }
        )

    val_metrics = _notebook_evaluate_model(model, data, val_idx, working_target)
    print(f"Final validation loss: {val_metrics['loss']:.4f}, validation R2: {val_metrics['r2']:.4f}")
    return model, working_target, {
        "style": "notebook_self_learning_process",
        "val_metrics": val_metrics,
        "train_size": int(len(train_idx)),
        "remaining_pool_size": int(len(current_pool)),
        "rounds": rounds,
    }


def _notebook_style_phase1_masks(
    target_values: np.ndarray, split_seed: int = LEGACY_SPLIT_SEED
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raw_target = torch.tensor(np.asarray(target_values), dtype=torch.float32).view(-1)
    valid_mask = (~torch.isnan(raw_target)) & (raw_target != 0)
    valid_indices = valid_mask.nonzero(as_tuple=True)[0].cpu().numpy()

    train_val_idx, test_idx = train_test_split(valid_indices, test_size=0.2, random_state=split_seed)
    train_idx, val_idx = train_test_split(train_val_idx, test_size=0.25, random_state=split_seed)

    train_mask = torch.zeros(raw_target.numel(), dtype=torch.bool)
    val_mask = torch.zeros(raw_target.numel(), dtype=torch.bool)
    test_mask = torch.zeros(raw_target.numel(), dtype=torch.bool)
    train_mask[torch.tensor(train_idx, dtype=torch.long)] = True
    val_mask[torch.tensor(val_idx, dtype=torch.long)] = True
    test_mask[torch.tensor(test_idx, dtype=torch.long)] = True
    return train_mask, val_mask, test_mask


def _build_notebook_phase1_data(
    config: SingleCellTransferConfig, split_seed: int = LEGACY_SPLIT_SEED
) -> tuple[Data, dict[str, Any], int, pd.DataFrame]:
    raw_expression_csv = config.expression_csv
    raw_meta_csv = config.metadata_csv
    raw_pause_base_csv = config.pause_matrix_csv
    raw_pause_rich_csv = config.phase1_pause_csv
    raw_cds_csv = config.cds_csv
    raw_order_csv = config.transcript_order_csv
    raw_bulk_reference_csv = config.bulk_reference_csv
    raw_sequence_npy = config.sequence_npy
    raw_ppi_csv = config.ppi_csv

    ordered_df = load_ordered_cds_table(raw_cds_csv, raw_order_csv)
    reference_df = load_bulk_reference_table(raw_bulk_reference_csv)

    fraction_avg_df, selected_cells = load_fraction_average_expression(
        expression_csv_path=raw_expression_csv,
        meta_csv_path=raw_meta_csv,
        fraction="Rich",
        feature_name="scribo",
    )
    fraction_avg_df = fraction_avg_df.rename(columns={fraction_avg_df.columns[0]: "transcript_id"})
    fraction_avg_df["transcript_id"] = strip_version(fraction_avg_df["transcript_id"])
    ordered_df["scribo"] = (
        fraction_avg_df.set_index("transcript_id")
        .reindex(ordered_df["ordered_transcript_id"])["scribo"]
        .to_numpy()
    )

    pause_base_df = pd.read_csv(raw_pause_base_csv)
    pause_base_df["transcript_id"] = strip_version(pause_base_df["transcript_id"])
    pause_rich_df = pd.read_csv(raw_pause_rich_csv)
    pause_rich_df.columns = ["protein_id", "High_Pause_Countsscrich", "transcript_id"]
    pause_rich_df["transcript_id"] = strip_version(pause_rich_df["transcript_id"])
    pause_lookup = (
        pause_base_df[["transcript_id"]]
        .merge(pause_rich_df[["transcript_id", "High_Pause_Countsscrich"]], on="transcript_id", how="left")
        .drop_duplicates(subset=["transcript_id"])
        .set_index("transcript_id")
    )
    ordered_df["phase1_pause"] = (
        pause_lookup.reindex(ordered_df["ordered_transcript_id"])["High_Pause_Countsscrich"]
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )

    phase1_condition = BulkConditionSpec(
        name="RichPseudoBulkNotebook",
        expression_col="scribo",
        target_col=config.phase0_target_col,
        pause_col="phase1_pause",
    )
    phase1_reference_df = pd.DataFrame(
        {
            "scribo": ordered_df["scribo"].to_numpy(dtype=np.float32),
            config.phase0_target_col: np.full(
                len(ordered_df),
                float(np.median(reference_df[[config.phase0_target_col]].values)),
                dtype=np.float32,
            ),
        }
    )

    data, scaling_summary = build_bulk_graph_from_dataframe(
        bulk_df=ordered_df,
        condition=phase1_condition,
        sequence_npy_path=raw_sequence_npy,
        ppi_csv_path=raw_ppi_csv,
        scale_method="log_median",
        reference_df=phase1_reference_df,
        add_loops=True,
    )
    train_mask, val_mask, test_mask = _notebook_style_phase1_masks(
        ordered_df[config.phase0_target_col].to_numpy(), split_seed=split_seed
    )
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    return data, scaling_summary, len(selected_cells), ordered_df


def _valid_gene_splits(label_values: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid_gene_ids = np.where(np.isfinite(label_values) & (~np.isclose(label_values, 0.0)))[0]
    if valid_gene_ids.size < 3:
        raise ValueError("At least three genes with non-zero labels are required.")
    train_ids, temp_ids = train_test_split(valid_gene_ids, test_size=0.25, random_state=seed)
    val_ids, test_ids = train_test_split(temp_ids, test_size=0.5, random_state=seed)
    return np.asarray(train_ids), np.asarray(val_ids), np.asarray(test_ids)


def _split_arrays_from_csv(
    split_csv: str | Path,
    node_count: int,
    transcript_ids: list[str] | np.ndarray | pd.Series | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read a gene split CSV (``split`` column; optional ``node_index`` and ``transcript_id``). Checks: one row per
    node, node_index in range and not duplicated, ``transcript_id`` (version suffix ignored) equal to
    ``transcript_ids[node_index]`` when both are available, and non-empty train / val / test sets."""
    split_df = pd.read_csv(split_csv)
    if "split" not in split_df.columns:
        raise ValueError(f"Split CSV must include a 'split' column: {split_csv}")

    if "node_index" in split_df.columns:
        node_indices = split_df["node_index"].to_numpy(dtype=np.int64)
    else:
        node_indices = np.arange(len(split_df), dtype=np.int64)

    if len(node_indices) != node_count:
        raise ValueError(
            f"Split CSV row count ({len(node_indices)}) does not match gene count ({node_count})."
        )
    if node_indices.min(initial=0) < 0 or node_indices.max(initial=-1) >= node_count:
        raise ValueError(f"Split CSV has node_index values outside 0..{node_count - 1}: {split_csv}")
    unique_nodes, node_counts = np.unique(node_indices, return_counts=True)
    if unique_nodes.size != node_indices.size:
        duplicated = unique_nodes[node_counts > 1]
        raise ValueError(
            f"Split CSV {split_csv} has {duplicated.size} duplicated node_index value(s) (first: {int(duplicated[0])})."
        )

    if transcript_ids is not None and "transcript_id" in split_df.columns:
        expected = strip_version(pd.Series(np.asarray(transcript_ids, dtype=object)[node_indices])).to_numpy()
        observed = strip_version(split_df["transcript_id"]).to_numpy()
        mismatch = np.flatnonzero(expected != observed)
        if mismatch.size:
            first = int(mismatch[0])
            raise ValueError(
                f"Split CSV {split_csv} does not match the transcript order of the input: {mismatch.size} row(s) differ "
                f"(first: row {first}, split {observed[first]!r} vs input {expected[first]!r})."
            )

    split_labels = split_df["split"].astype(str).str.lower().to_numpy()
    assigned_mask = np.isin(split_labels, ["train", "val", "test"])
    parts = {label: node_indices[split_labels == label] for label in ("train", "val", "test")}
    empty = [label for label, idx in parts.items() if idx.size == 0]
    if empty:
        raise ValueError(f"Split CSV {split_csv} has no {'/'.join(empty)} genes.")
    return (
        parts["train"],
        parts["val"],
        parts["test"],
        node_indices[~assigned_mask],
    )


def _split_masks_from_csv(
    split_csv: str | Path,
    node_count: int,
    transcript_ids: list[str] | np.ndarray | pd.Series | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    train_idx, val_idx, test_idx, _ = _split_arrays_from_csv(split_csv, node_count=node_count, transcript_ids=transcript_ids)
    train_mask = torch.zeros(node_count, dtype=torch.bool)
    val_mask = torch.zeros(node_count, dtype=torch.bool)
    test_mask = torch.zeros(node_count, dtype=torch.bool)
    train_mask[torch.tensor(train_idx, dtype=torch.long)] = True
    val_mask[torch.tensor(val_idx, dtype=torch.long)] = True
    test_mask[torch.tensor(test_idx, dtype=torch.long)] = True
    return train_mask, val_mask, test_mask


def _iterate_gene_batches(gene_ids: np.ndarray, batch_size: int, shuffle: bool) -> list[np.ndarray]:
    ids = np.array(gene_ids, copy=True)
    if shuffle:
        np.random.shuffle(ids)
    return [ids[start : start + batch_size] for start in range(0, len(ids), batch_size)]


def build_cell_graph_edge_index(cell_by_gene: pd.DataFrame, n_neighbors: int, n_pcs: int, seed: int) -> tuple[torch.Tensor, dict[str, Any]]:
    values = np.nan_to_num(cell_by_gene.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n_pcs = max(1, min(n_pcs, values.shape[0], values.shape[1]))
    reduced = PCA(n_components=n_pcs, random_state=seed).fit_transform(values)

    knn = NearestNeighbors(n_neighbors=min(n_neighbors + 1, len(cell_by_gene)), metric="euclidean")
    knn.fit(reduced)
    _, indices = knn.kneighbors(reduced)

    rows: list[int] = []
    cols: list[int] = []
    for cell_idx in range(len(cell_by_gene)):
        for neighbor_idx in indices[cell_idx, 1:]:
            rows.append(cell_idx)
            cols.append(int(neighbor_idx))
            rows.append(int(neighbor_idx))
            cols.append(cell_idx)

    edge_index = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)
    return edge_index, {
        "num_cells": int(len(cell_by_gene)),
        "n_neighbors": int(n_neighbors),
        "n_pcs": int(n_pcs),
        "num_directed_edges": int(edge_index.shape[1]),
        "mean_degree": float(edge_index.shape[1] / max(len(cell_by_gene), 1)),
    }


def _evaluate_rsc(
    model: RSCHead,
    z_array: np.ndarray,
    edge_index: torch.Tensor,
    label_tensor: torch.Tensor,
    rich_mask: torch.Tensor,
    gene_ids: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> tuple[float, float]:
    model.eval()
    predictions = []
    labels = []
    total_loss = 0.0
    total_genes = 0

    with torch.no_grad():
        for batch_gene_ids in _iterate_gene_batches(gene_ids, batch_size=batch_size, shuffle=False):
            batch_tensor = torch.from_numpy(np.transpose(z_array[:, batch_gene_ids, :], (1, 0, 2))).to(device)
            batch_labels = label_tensor[batch_gene_ids]
            batch_predictions = model(batch_tensor, edge_index)
            batch_mean_predictions = batch_predictions[:, rich_mask].mean(dim=1)
            finite_mask = torch.isfinite(batch_mean_predictions) & torch.isfinite(batch_labels)
            if int(finite_mask.sum().item()) == 0:
                continue

            filtered_predictions = batch_mean_predictions[finite_mask]
            filtered_labels = batch_labels[finite_mask]
            loss = F.mse_loss(filtered_predictions, filtered_labels, reduction="sum")

            total_loss += float(loss.item())
            total_genes += int(finite_mask.sum().item())
            predictions.append(filtered_predictions.detach().cpu().numpy())
            labels.append(filtered_labels.detach().cpu().numpy())

    if not predictions:
        return 0.0, float("nan")
    prediction_vector = np.concatenate(predictions)
    label_vector = np.concatenate(labels)
    return total_loss / max(total_genes, 1), safe_r2(label_vector, prediction_vector)


def _train_rsc_epoch(
    model: RSCHead,
    optimizer: torch.optim.Optimizer,
    z_array: np.ndarray,
    edge_index: torch.Tensor,
    label_tensor: torch.Tensor,
    rich_mask: torch.Tensor,
    gene_ids: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> tuple[float, float]:
    model.train()
    predictions = []
    labels = []
    total_loss = 0.0
    total_genes = 0

    for batch_gene_ids in _iterate_gene_batches(gene_ids, batch_size=batch_size, shuffle=True):
        batch_tensor = torch.from_numpy(np.transpose(z_array[:, batch_gene_ids, :], (1, 0, 2))).to(device)
        batch_labels = label_tensor[batch_gene_ids]

        optimizer.zero_grad(set_to_none=True)
        batch_predictions = model(batch_tensor, edge_index)
        batch_mean_predictions = batch_predictions[:, rich_mask].mean(dim=1)
        finite_mask = torch.isfinite(batch_mean_predictions) & torch.isfinite(batch_labels)
        if int(finite_mask.sum().item()) == 0:
            continue

        filtered_predictions = batch_mean_predictions[finite_mask]
        filtered_labels = batch_labels[finite_mask]
        loss = F.mse_loss(filtered_predictions, filtered_labels)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * int(finite_mask.sum().item())
        total_genes += int(finite_mask.sum().item())
        predictions.append(filtered_predictions.detach().cpu().numpy())
        labels.append(filtered_labels.detach().cpu().numpy())

    if not predictions:
        return 0.0, float("nan")
    prediction_vector = np.concatenate(predictions)
    label_vector = np.concatenate(labels)
    return total_loss / max(total_genes, 1), safe_r2(label_vector, prediction_vector)


def _predict_all_cell_gene_values(
    model: RSCHead,
    z_array: np.ndarray,
    edge_index: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    num_cells, num_genes, _ = z_array.shape
    prediction_matrix = np.zeros((num_cells, num_genes), dtype=np.float32)

    with torch.no_grad():
        all_gene_ids = np.arange(num_genes, dtype=np.int64)
        for batch_gene_ids in _iterate_gene_batches(all_gene_ids, batch_size=batch_size, shuffle=False):
            batch_tensor = torch.from_numpy(np.transpose(z_array[:, batch_gene_ids, :], (1, 0, 2))).to(device)
            batch_predictions = model(batch_tensor, edge_index)
            prediction_matrix[:, batch_gene_ids] = batch_predictions.detach().cpu().numpy().T
    return np.nan_to_num(prediction_matrix, nan=0.0, posinf=0.0, neginf=0.0)


def _is_loss_metric(metric_name: str) -> bool:
    return metric_name.endswith("_loss")


def _metric_improved(candidate: float, best: float, metric_name: str) -> bool:
    if not np.isfinite(candidate):
        return False
    if _is_loss_metric(metric_name):
        return candidate < best
    return candidate > best


def _phase2_performance_table(
    prediction_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    ordered_df: pd.DataFrame,
    label_values: np.ndarray,
    gene_indices: np.ndarray,
    split_name: str,
    rich_fraction_label: str,
) -> pd.DataFrame:
    rich_cells = [
        cell
        for cell in prediction_df.index.astype(str)
        if cell in metadata_df.index and metadata_df.loc[cell, "fraction"] == rich_fraction_label
    ]
    if not rich_cells:
        raise ValueError(f"No cells with fraction == {rich_fraction_label!r} were found for phase2 evaluation.")

    gene_ids = ordered_df["ordered_transcript_id"].astype(str).to_numpy()
    pred_bulk = prediction_df.loc[rich_cells].mean(axis=0)
    table = pd.DataFrame(
        {
            "Gene": gene_ids[gene_indices],
            "real_expression": label_values[gene_indices],
            "predicted_expression": pred_bulk.reindex(gene_ids[gene_indices]).to_numpy(dtype=float),
            "split": split_name,
        }
    )
    return table.replace([np.inf, -np.inf], np.nan).dropna()


def _format_p_value(p_value: float) -> str:
    if p_value < 1e-300:
        return "P<1e-300"
    return f"P={p_value:.2e}"


def _plot_phase2_performance(df: pd.DataFrame, outdir: Path, stem: str) -> dict[str, float]:
    import matplotlib as mpl

    mpl.use("Agg", force=True)
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    mpl.rcParams["text.usetex"] = False

    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.gridspec import GridSpec
    from scipy.stats import pearsonr

    x = df["real_expression"].to_numpy(dtype=float)
    y = df["predicted_expression"].to_numpy(dtype=float)
    corr, p_value = pearsonr(x, y)

    fig = plt.figure(figsize=(6, 6))
    gs = GridSpec(4, 4, figure=fig)
    ax_scatter = fig.add_subplot(gs[1:4, 0:3])
    ax_histx = fig.add_subplot(gs[0, 0:3], sharex=ax_scatter)
    ax_histy = fig.add_subplot(gs[1:4, 3], sharey=ax_scatter)

    ax_scatter.scatter(x, y, alpha=0.65, s=70, color="#CBB9CF", edgecolors="none")
    min_val = float(min(x.min(), y.min(), 0.0))
    max_val = float(max(x.max(), y.max()))
    ax_scatter.plot([min_val, max_val], [min_val, max_val], ls="-", color="black", linewidth=2.2)
    sns.regplot(
        x=x,
        y=y,
        scatter=False,
        color="black",
        ax=ax_scatter,
        line_kws={"linestyle": "--", "linewidth": 2.6},
    )

    ax_scatter.set_xlim(min_val - 0.05, max_val + 0.1)
    ax_scatter.set_ylim(min_val - 0.05, max_val + 0.1)
    ax_scatter.set_xlabel("Real protein expression", fontsize=14)
    ax_scatter.set_ylabel("Predicted protein expression", fontsize=14)
    ax_scatter.text(0.05, 0.90, f"Correlation: {corr:.4f}", transform=ax_scatter.transAxes, fontsize=18)
    ax_scatter.text(0.05, 0.83, _format_p_value(float(p_value)), transform=ax_scatter.transAxes, fontsize=16, style="italic")

    ax_histx.hist(x, bins=35, color="#C1CFBE", alpha=0.85, edgecolor="#B9C7B5", linewidth=0.5)
    ax_histy.hist(y, bins=35, orientation="horizontal", color="#BFD2DE", alpha=0.85, edgecolor="#AFC5D3", linewidth=0.5)
    ax_histy.yaxis.set_visible(False)
    ax_histx.set_ylabel("")
    ax_histx.xaxis.set_visible(False)
    ax_histy.set_xlabel("")

    for ax in (ax_scatter, ax_histx, ax_histy):
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_linewidth(2.2)
            spine.set_color("black")

    ax_scatter.tick_params(labelsize=12, width=2, pad=2)
    ax_histx.tick_params(labelsize=12, width=2, pad=2)
    ax_histy.tick_params(labelsize=12, width=2, pad=2)

    fig.tight_layout()
    pdf_path = outdir / f"{stem}.pdf"
    png_path = outdir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "plot": stem,
        "n": int(len(df)),
        "pearson_r": float(corr),
        "pearson_p": float(p_value),
    }


def _write_phase2_performance_outputs(
    prediction_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    ordered_df: pd.DataFrame,
    label_values: np.ndarray,
    test_ids: np.ndarray,
    output_dir: Path,
    prefix: str,
    rich_fraction_label: str,
) -> dict[str, Any]:
    valid_gene_ids = np.where(np.isfinite(label_values) & (~np.isclose(label_values, 0.0)))[0]
    all_df = _phase2_performance_table(
        prediction_df=prediction_df,
        metadata_df=metadata_df,
        ordered_df=ordered_df,
        label_values=label_values,
        gene_indices=valid_gene_ids,
        split_name="all_labeled",
        rich_fraction_label=rich_fraction_label,
    )
    test_df = _phase2_performance_table(
        prediction_df=prediction_df,
        metadata_df=metadata_df,
        ordered_df=ordered_df,
        label_values=label_values,
        gene_indices=test_ids,
        split_name="test_only",
        rich_fraction_label=rich_fraction_label,
    )

    all_csv = output_dir / f"{prefix}_all_labeled_predictions_vs_real.csv"
    test_csv = output_dir / f"{prefix}_test_predictions_vs_real.csv"
    summary_csv = output_dir / f"{prefix}_phase2_performance_summary.csv"
    all_df.to_csv(all_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    summary_rows = [
        _plot_phase2_performance(all_df, output_dir, f"{prefix}_all_labeled_performance"),
        _plot_phase2_performance(test_df, output_dir, f"{prefix}_test_performance"),
    ]
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    return {
        "all_labeled_predictions": str(all_csv),
        "test_predictions": str(test_csv),
        "summary": str(summary_csv),
        "all_labeled_performance_pdf": str(output_dir / f"{prefix}_all_labeled_performance.pdf"),
        "all_labeled_performance_png": str(output_dir / f"{prefix}_all_labeled_performance.png"),
        "test_performance_pdf": str(output_dir / f"{prefix}_test_performance.pdf"),
        "test_performance_png": str(output_dir / f"{prefix}_test_performance.png"),
        "plots": summary_rows,
    }


def run_single_cell_phase0(
    output_dir: str | Path,
    seed: int = 12,
    device_name: str | None = None,
    train: bool = False,
    warm_start: bool = False,
    checkpoint_path: str | Path | None = None,
    learning_rate: float = 7e-2,
    max_epochs: int = 3000,
    patience: int = 200,
    self_learning_rounds: int = 12,
    pseudo_labels_per_round: int = 256,
    notebook_style_data: bool = False,
    notebook_exact_training: bool = False,
    config: SingleCellTransferConfig | None = None,
    split_csv: str | Path | None = None,
    target_median_from_train: bool = False,
    allow_full_pickle: bool = False,
) -> dict[str, Any]:
    config = config or SINGLE_CELL_TRANSFER_CONFIG
    set_seed(seed)
    device = resolve_device(device_name)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Phase0] seed={seed}, device={device}, output_dir={output_dir}")

    if notebook_style_data:
        data, scaling_summary, ordered_df, reference_df, train_idx, val_idx, test_idx, pool_idx = _build_notebook_phase0_data(seed, config)
        if split_csv:
            train_idx, val_idx, test_idx, pool_idx = _split_arrays_from_csv(
                split_csv, node_count=int(data.num_nodes), transcript_ids=ordered_df["Unnamed: 0"].astype(str).to_numpy()
            )
    else:
        ordered_df = _phase0_ordered_table(config)
        reference_df = load_bulk_reference_table(config.bulk_reference_csv)
        phase0_condition = BulkConditionSpec(
            name="NC",
            expression_col=config.phase0_expression_col,
            target_col=config.phase0_target_col,
            pause_col=config.phase0_pause_col,
        )

        data, scaling_summary = build_bulk_graph_from_dataframe(
            bulk_df=ordered_df,
            condition=phase0_condition,
            sequence_npy_path=config.sequence_npy,
            ppi_csv_path=config.ppi_csv,
            scale_method="log_median",
            reference_df=reference_df,
            add_loops=True,
        )

        target_values = ordered_df[config.phase0_target_col].to_numpy(dtype=np.float32)
        if split_csv:
            train_idx, val_idx, test_idx, pool_idx = _split_arrays_from_csv(
                split_csv,
                node_count=int(data.num_nodes),
                transcript_ids=ordered_df["ordered_transcript_id"].astype(str).to_numpy(),
            )
        else:
            train_idx, val_idx, test_idx = _valid_gene_splits(target_values, seed=seed)
            pool_idx = np.where(np.isclose(target_values, 0.0))[0]

    if target_median_from_train:  # L3 opt-in: scaling median of the target over training genes only
        data.y, y_scaling = rescale_target_with_train_median(
            ordered_df[config.phase0_target_col].to_numpy(dtype=np.float64), train_idx
        )
        scaling_summary = {**scaling_summary, "y": y_scaling}

    model = RBULK(sequence_dim=int(data.seq.shape[1])).to(device)
    data = data.to(device)
    target_values = data.y.view(-1).detach().cpu().numpy()

    checkpoint = Path(checkpoint_path) if checkpoint_path else config.phase0_init_checkpoint
    training_summary: dict[str, Any]
    self_learning_summary: dict[str, Any] | None = None
    checkpoint_load_report: dict[str, Any] | None = None

    if train or checkpoint is None or not checkpoint.exists():
        print("[Phase0] training bulk self-learning model")
        if (not notebook_style_data) and warm_start and config.phase0_init_checkpoint and config.phase0_init_checkpoint.exists():
            model = _load_model_state(
                model, config.phase0_init_checkpoint, device=device, allow_full_pickle=allow_full_pickle
            )
            checkpoint_load_report = getattr(model, "_recipe_load_report", None)

        if notebook_style_data:
            training_summary = {
                "style": "notebook_phase0",
                "pretrain": "skipped",
                "initial_train_size": int(len(train_idx)),
                "val_size": int(len(val_idx)),
                "test_size": int(len(test_idx)),
            }
        else:
            model, training_summary = train_single_graph_bulk(
                model=model,
                data=data,
                train_idx=torch.tensor(train_idx, dtype=torch.long, device=device),
                val_idx=torch.tensor(val_idx, dtype=torch.long, device=device),
                test_idx=torch.tensor(test_idx, dtype=torch.long, device=device),
                lr=learning_rate,
                max_epochs=max_epochs,
                patience=patience,
                log_every=50,
            )
        if notebook_style_data and notebook_exact_training:
            model, working_target, self_learning_summary = _run_notebook_self_learning(
                data=data,
                y=data.y.clone(),
                model=model,
                device=device,
                seed=seed,
                initial_labeled_idx=torch.tensor(train_idx, dtype=torch.long, device=device),
                val_idx=torch.tensor(val_idx, dtype=torch.long, device=device),
                pool_idx=torch.tensor(pool_idx, dtype=torch.long, device=device),
                batch_size=pseudo_labels_per_round,
                max_rounds=self_learning_rounds,
                learning_rate=learning_rate,
                train_patience=50,
                train_max_epochs=10000,
            )
        else:
            model, working_target, self_learning_summary = run_self_learning(
                model=model,
                data=data,
                target=data.y.view(-1).clone(),
                initial_labeled_idx=torch.tensor(train_idx, dtype=torch.long, device=device),
                val_idx=torch.tensor(val_idx, dtype=torch.long, device=device),
                pool_idx=torch.tensor(pool_idx, dtype=torch.long, device=device),
                test_idx=torch.tensor(test_idx, dtype=torch.long, device=device),
                batch_size=pseudo_labels_per_round,
                max_rounds=self_learning_rounds,
                lr=learning_rate,
                patience=patience,
                max_epochs=max_epochs,
                selection_strategy="sequential" if notebook_style_data else "magnitude",  # former name "confidence"
            )
        checkpoint = output_dir / "phase0_bulk_self_learning_model.pth"
        torch.save(model.state_dict(), checkpoint)
        final_target = working_target.detach().cpu().numpy()
    else:
        print(f"[Phase0] loading checkpoint: {checkpoint}")
        model = _load_model_state(model, checkpoint, device=device, allow_full_pickle=allow_full_pickle)
        checkpoint_load_report = getattr(model, "_recipe_load_report", None)
        training_summary = {"loaded_checkpoint": str(checkpoint)}
        final_target = data.y.view(-1).detach().cpu().numpy()

    if checkpoint_load_report is not None:
        training_summary["checkpoint_load"] = checkpoint_load_report

    predictions, _ = predict_bulk_outputs(model, data)
    prediction_vector = predictions.view(-1).numpy()

    if notebook_style_data:
        transcript_ids = ordered_df["Unnamed: 0"].astype(str).tolist()
    else:
        transcript_ids = ordered_df["ordered_transcript_id"].astype(str).tolist()
    prediction_df = pd.DataFrame(
        {
            "transcript_id": transcript_ids,
            "prediction": prediction_vector,
            "observed_target": target_values,
            "final_target": final_target,
        }
    )
    prediction_csv = output_dir / "phase0_gene_predictions.csv"
    prediction_df.to_csv(prediction_csv, index=False)

    outputs: dict[str, str] = {
        "model": str(checkpoint),
        "gene_predictions": str(prediction_csv),
    }

    if not notebook_style_data:
        expression_df = load_expression_matrix(str(config.expression_normalized_csv))
        expression_df = expression_df.reindex(transcript_ids).fillna(0.0)
        metadata_df = load_metadata(str(config.metadata_csv)).reindex(expression_df.columns)
        if metadata_df.isnull().any().any():
            missing_cells = metadata_df.index[metadata_df["fraction"].isna()].tolist()
            raise KeyError(f"Missing metadata for cells: {missing_cells[:5]}")

        pause_matrix_df = load_pause_matrix(str(config.pause_matrix_csv))
        pause_matrix_df = pause_matrix_df.reindex(expression_df.index).fillna(0.0)

        edge_index, edge_attr = load_ppi_graph(config.ppi_csv, add_loops=True)
        sequence_embeddings = np.load(config.sequence_npy)
        all_z_array, all_y_array, cell_names = export_bulk_embeddings_for_cells(
            model=model,
            expression=expression_df,
            meta=metadata_df,
            sequence_embeddings=sequence_embeddings,
            edge_index=edge_index,
            edge_attr=edge_attr,
            device=device,
            pause_matrix=pause_matrix_df,
        )

        z_array_npy = output_dir / "phase0_cell_embeddings.npy"
        y_array_npy = output_dir / "phase0_cell_outputs.npy"
        cell_names_txt = output_dir / "phase0_cell_names.txt"
        np.save(z_array_npy, all_z_array)
        np.save(y_array_npy, all_y_array)
        cell_names_txt.write_text("\n".join(cell_names), encoding="utf-8")
        outputs["cell_embeddings"] = str(z_array_npy)
        outputs["cell_outputs"] = str(y_array_npy)
        outputs["cell_names"] = str(cell_names_txt)
        print(f"[Phase0] saved outputs to {output_dir}")
    else:
        print(f"[Phase0] saved outputs to {output_dir}")

    summary = {
        "seed": seed,
        "device": str(device),
        "phase0_condition": "NC",
        "data_style": "notebook_phase0" if notebook_style_data else "configured_phase0",
        "node_count": int(data.num_nodes),
        "labeled_gene_count": int(len(train_idx) + len(val_idx) + len(test_idx)),
        "unlabeled_gene_count": int(len(pool_idx)),
        "training": training_summary,
        "self_learning": self_learning_summary,
        "scaling": scaling_summary,
        "inputs": {
            "bulk_reference_csv": str(config.bulk_reference_csv),
            "transcript_order_csv": str(config.transcript_order_csv),
            "sequence_npy": str(config.sequence_npy),
            "ppi_csv": str(config.ppi_csv),
            "cds_csv": str(config.cds_csv),
            "phase0_pause_csv": str(config.phase0_pause_csv),
            "expression_normalized_csv": str(config.expression_normalized_csv),
            "metadata_csv": str(config.metadata_csv),
            "pause_matrix_csv": str(config.pause_matrix_csv),
            "split_csv": str(Path(split_csv).expanduser().resolve()) if split_csv else None,
        },
        "target_median_from_train": bool(target_median_from_train),
        "outputs": outputs,
    }
    save_json(output_dir / "phase0_summary.json", summary)
    return summary


def run_single_cell_phase1(
    output_dir: str | Path,
    phase0_checkpoint_path: str | Path,
    seed: int = 12,
    device_name: str | None = None,
    train: bool = True,
    checkpoint_path: str | Path | None = None,
    learning_rate: float = 1e-3,
    max_epochs: int = 1000,
    patience: int = 100,
    rich_fraction_label: str = "Rich",
    config: SingleCellTransferConfig | None = None,
    split_csv: str | Path | None = None,
    legacy_split_seed: int = LEGACY_SPLIT_SEED,
    target_median_from_train: bool = False,
    allow_full_pickle: bool = False,
) -> dict[str, Any]:
    """Legacy phase 1. Without ``split_csv`` the gene split is drawn with ``legacy_split_seed`` (default 42, the split
    of the bundled checkpoints) independently of phase 0, so phase-1 test genes can be phase-0 training genes and the
    phase-1 ``test_metrics`` are not a held-out estimate. Use one split CSV for every phase (or the v2 workflow)."""
    config = config or SINGLE_CELL_TRANSFER_CONFIG
    set_seed(seed)
    device = resolve_device(device_name)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Phase1] seed={seed}, device={device}, output_dir={output_dir}")
    data, scaling_summary, selected_cell_count, ordered_df = _build_notebook_phase1_data(config, split_seed=legacy_split_seed)
    if split_csv:
        data.train_mask, data.val_mask, data.test_mask = _split_masks_from_csv(
            split_csv,
            node_count=int(data.num_nodes),
            transcript_ids=ordered_df["ordered_transcript_id"].astype(str).to_numpy(),
        )
    if target_median_from_train:  # L3 opt-in
        data.y, y_scaling = rescale_target_with_train_median(
            ordered_df[config.phase0_target_col].to_numpy(dtype=np.float64),
            data.train_mask.nonzero(as_tuple=True)[0].cpu().numpy(),
        )
        scaling_summary = {**scaling_summary, "y": y_scaling}
    data = data.to(device)

    model = RBULK(sequence_dim=int(data.seq.shape[1])).to(device)
    phase0_checkpoint = Path(phase0_checkpoint_path)
    print(f"[Phase1] loading phase0 checkpoint: {phase0_checkpoint}")
    model = _load_model_state(model, phase0_checkpoint, device=device, allow_full_pickle=allow_full_pickle)
    phase0_checkpoint_load = getattr(model, "_recipe_load_report", None)

    checkpoint = Path(checkpoint_path) if checkpoint_path else output_dir / "phase1_pseudobulk_model.pth"
    history: list[dict[str, float]] = []
    checkpoint_load_report: dict[str, Any] | None = None

    if (not train) and checkpoint_path and not checkpoint.exists():
        raise FileNotFoundError(f"Phase1 checkpoint not found: {checkpoint}")

    if train or not checkpoint.exists():
        print("[Phase1] training pseudobulk fine-tuning")
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        best_state = deepcopy(model.state_dict())
        best_epoch = 0
        best_val_r2 = float("-inf")
        best_val_loss = float("inf")
        bad_epochs = 0

        for epoch in range(1, max_epochs + 1):
            model.train()
            optimizer.zero_grad()
            out, _ = model(data)
            train_loss_tensor = F.mse_loss(out[data.train_mask], data.y[data.train_mask])
            train_loss_tensor.backward()
            optimizer.step()

            train_loss = float(train_loss_tensor.item())
            train_r2 = safe_r2(
                data.y[data.train_mask].detach().cpu().numpy(),
                out[data.train_mask].detach().cpu().numpy(),
            )

            model.eval()
            with torch.no_grad():
                out_eval, _ = model(data)
                val_loss = float(F.mse_loss(out_eval[data.val_mask], data.y[data.val_mask]).item())
                val_r2 = safe_r2(
                    data.y[data.val_mask].detach().cpu().numpy(),
                    out_eval[data.val_mask].detach().cpu().numpy(),
                )
                test_loss = float(F.mse_loss(out_eval[data.test_mask], data.y[data.test_mask]).item())
                test_r2 = safe_r2(
                    data.y[data.test_mask].detach().cpu().numpy(),
                    out_eval[data.test_mask].detach().cpu().numpy(),
                )

            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": train_loss,
                    "train_r2": train_r2,
                    "val_loss": val_loss,
                    "val_r2": val_r2,
                    "test_loss": test_loss,
                    "test_r2": test_r2,
                }
            )
            if epoch == 1 or epoch % 10 == 0:
                print(
                    f"[Phase1] Epoch {epoch:03d} | Train Loss: {train_loss:.3f}, Train R²: {train_r2:.3f} | "
                    f"Val Loss: {val_loss:.3f}, Val R²: {val_r2:.3f} | "
                    f"Test Loss: {test_loss:.3f}, Test R²: {test_r2:.3f}"
                )
            if (val_r2 > best_val_r2) or (np.isclose(val_r2, best_val_r2) and val_loss < best_val_loss):
                best_state = deepcopy(model.state_dict())
                best_epoch = epoch
                best_val_r2 = val_r2
                best_val_loss = val_loss
                bad_epochs = 0
                print(f"[Phase1] New best model at epoch {epoch}: val_r2={val_r2:.3f}, val_loss={val_loss:.3f}")
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print(f"[Phase1] Early stopping at epoch {epoch}")
                    break

        model.load_state_dict(best_state)
        torch.save(model.state_dict(), checkpoint)
    else:
        print(f"[Phase1] loading existing checkpoint: {checkpoint}")
        model = _load_model_state(model, checkpoint, device=device, allow_full_pickle=allow_full_pickle)
        checkpoint_load_report = getattr(model, "_recipe_load_report", None)

    model.eval()
    with torch.no_grad():
        final_out, _ = model(data)
    train_loss = float(F.mse_loss(final_out[data.train_mask], data.y[data.train_mask]).item())
    train_r2 = safe_r2(data.y[data.train_mask].detach().cpu().numpy(), final_out[data.train_mask].detach().cpu().numpy())
    val_loss = float(F.mse_loss(final_out[data.val_mask], data.y[data.val_mask]).item())
    val_r2 = safe_r2(data.y[data.val_mask].detach().cpu().numpy(), final_out[data.val_mask].detach().cpu().numpy())
    test_loss = float(F.mse_loss(final_out[data.test_mask], data.y[data.test_mask]).item())
    test_r2 = safe_r2(data.y[data.test_mask].detach().cpu().numpy(), final_out[data.test_mask].detach().cpu().numpy())

    prediction_df = pd.DataFrame(
        {
            "transcript_id": ordered_df["ordered_transcript_id"].astype(str),
            "prediction": final_out.view(-1).detach().cpu().numpy(),
            "observed_target": data.y.view(-1).detach().cpu().numpy(),
        }
    )
    prediction_csv = output_dir / "phase1_pseudobulk_predictions.csv"
    prediction_df.to_csv(prediction_csv, index=False)
    if history:
        pd.DataFrame(history).to_csv(output_dir / "phase1_history.csv", index=False)
    print(
        f"[Phase1] finished: train_r2={train_r2:.3f}, val_r2={val_r2:.3f}, "
        f"test_r2={test_r2:.3f}"
    )

    summary = {
        "seed": seed,
        "device": str(device),
        "selected_fraction": rich_fraction_label,
        "selected_cell_count": int(selected_cell_count),
        "split_sizes": {
            "train": int(data.train_mask.sum().item()),
            "val": int(data.val_mask.sum().item()),
            "test": int(data.test_mask.sum().item()),
        },
        "train_metrics": {"loss": train_loss, "r2": train_r2},
        "val_metrics": {"loss": val_loss, "r2": val_r2},
        "test_metrics": {"loss": test_loss, "r2": test_r2},
        "phase0_checkpoint_load": phase0_checkpoint_load,
        "checkpoint_load": checkpoint_load_report,
        "scaling": scaling_summary,
        "inputs": {
            "expression_csv": str(config.expression_csv),
            "metadata_csv": str(config.metadata_csv),
            "pause_matrix_csv": str(config.pause_matrix_csv),
            "phase1_pause_csv": str(config.phase1_pause_csv),
            "cds_csv": str(config.cds_csv),
            "transcript_order_csv": str(config.transcript_order_csv),
            "bulk_reference_csv": str(config.bulk_reference_csv),
            "sequence_npy": str(config.sequence_npy),
            "ppi_csv": str(config.ppi_csv),
            "phase0_checkpoint": str(phase0_checkpoint_path),
            "split_csv": str(Path(split_csv).expanduser().resolve()) if split_csv else None,
            "legacy_split_seed": None if split_csv else int(legacy_split_seed),
            "target_median_from_train": bool(target_median_from_train),
        },
        "outputs": {
            "model": str(checkpoint),
            "predictions": str(prediction_csv),
        },
    }
    if history:
        summary["outputs"]["history"] = str(output_dir / "phase1_history.csv")
    save_json(output_dir / "phase1_summary.json", summary)
    return summary


def run_single_cell_phase0_seed_sweep(
    output_dir: str | Path,
    seeds: tuple[int, ...] = (0, 12, 48),
    device_name: str | None = None,
    train: bool = True,
    learning_rate: float = 7e-2,
    max_epochs: int = 3000,
    patience: int = 200,
    self_learning_rounds: int = 100,
    pseudo_labels_per_round: int = 300,
    notebook_style_data: bool = True,
    config: SingleCellTransferConfig | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries: dict[str, Any] = {}
    for seed in seeds:
        seed_dir = output_dir / f"seed_{seed}"
        summaries[str(seed)] = run_single_cell_phase0(
            output_dir=seed_dir,
            seed=seed,
            device_name=device_name,
            train=train,
            learning_rate=learning_rate,
            max_epochs=max_epochs,
            patience=patience,
            self_learning_rounds=self_learning_rounds,
            pseudo_labels_per_round=pseudo_labels_per_round,
            notebook_style_data=notebook_style_data,
            config=config,
        )

    summary = {
        "seeds": list(seeds),
        "device": device_name,
        "notebook_style_data": notebook_style_data,
        "runs": summaries,
    }
    save_json(output_dir / "phase0_seed_sweep_summary.json", summary)
    return summary


def run_single_cell_phase2(
    output_dir: str | Path,
    phase1_checkpoint_path: str | Path,
    seed: int = 12,
    device_name: str | None = None,
    train: bool = True,
    checkpoint_path: str | Path | None = None,
    hidden_dim: int = 16,
    dropout: float = 0.0,
    learning_rate: float = 1e-2,
    weight_decay: float = 0.0,
    batch_size: int = 64,
    max_epochs: int = 391,
    patience: int = 50,
    n_neighbors: int = 3,
    n_pcs: int = 50,
    selection_metric: str = "val_r2",
    rich_fraction_label: str = "Rich",
    config: SingleCellTransferConfig | None = None,
    split_csv: str | Path | None = None,
    use_bundled_cell_embeddings: bool = False,
    legacy_split_seed: int = LEGACY_SPLIT_SEED,
    target_median_from_train: bool = False,
    allow_full_pickle: bool = False,
) -> dict[str, Any]:
    """Legacy phase 2. Without ``split_csv`` the gene split is drawn with ``legacy_split_seed`` (default 42, the split
    of the bundled checkpoints), independently of phases 0 and 1, so ``test_metrics`` are not a held-out estimate."""
    allowed_selection_metrics = {"train_loss", "train_r2", "val_loss", "val_r2"}  # never select on test genes
    if selection_metric not in allowed_selection_metrics:
        raise ValueError(
            f"selection_metric must be one of {sorted(allowed_selection_metrics)}; got {selection_metric!r}."
        )

    config = config or SINGLE_CELL_TRANSFER_CONFIG
    set_seed(seed)
    device = resolve_device(device_name)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Phase2] seed={seed}, device={device}, output_dir={output_dir}")

    expression_df = load_expression_matrix(str(config.expression_normalized_csv)).fillna(0.0)
    metadata_df = load_metadata(str(config.metadata_csv)).reindex(expression_df.columns)
    if metadata_df.isnull().any().any():
        missing_cells = metadata_df.index[metadata_df["fraction"].isna()].tolist()
        raise KeyError(f"Missing metadata for cells: {missing_cells[:5]}")
    exp_values = expression_df.transpose()

    ordered_df = load_ordered_cds_table(config.cds_csv, config.transcript_order_csv)
    bulk_reference_df = load_bulk_reference_table(config.bulk_reference_csv)
    target_median = float(np.median(bulk_reference_df[[config.phase0_target_col]].values))
    label_values = np.log2((ordered_df[[config.phase0_target_col]].values / target_median) + 1.0).reshape(-1)

    if split_csv:
        train_ids, val_ids, test_ids, _ = _split_arrays_from_csv(
            split_csv,
            node_count=len(label_values),
            transcript_ids=ordered_df["ordered_transcript_id"].astype(str).to_numpy(),
        )
    else:
        valid_gene_ids = np.where(label_values != 0)[0]
        train_ids, temp_ids = train_test_split(valid_gene_ids, test_size=0.25, random_state=legacy_split_seed)
        test_ids, val_ids = train_test_split(temp_ids, test_size=0.5, random_state=legacy_split_seed)
    if target_median_from_train:  # L3 opt-in
        label_tensor_values, y_scaling = rescale_target_with_train_median(
            ordered_df[config.phase0_target_col].to_numpy(dtype=np.float64), train_ids
        )
        label_values = label_tensor_values.numpy().reshape(-1).astype(np.float64)
        target_median = float(y_scaling["reference_median"])
    label_tensor = torch.tensor(label_values, dtype=torch.float32, device=device)

    phase1_checkpoint_load = None
    cell_embedding_output = output_dir / "phase2_cell_embeddings.npy"
    cell_output_output = output_dir / "phase2_cell_outputs.npy"
    cell_names_output = output_dir / "phase2_cell_names.txt"
    if use_bundled_cell_embeddings:
        if not config.bundled_cell_embeddings_npy.exists():
            raise FileNotFoundError(f"Bundled cell embeddings not found: {config.bundled_cell_embeddings_npy}")
        if not config.bundled_cell_outputs_npy.exists():
            raise FileNotFoundError(f"Bundled cell outputs not found: {config.bundled_cell_outputs_npy}")
        all_z_array = np.load(config.bundled_cell_embeddings_npy, mmap_mode="r")
        all_y_array = np.load(config.bundled_cell_outputs_npy, mmap_mode="r")
        cell_names = list(exp_values.index.astype(str))
        cell_embedding_output = config.bundled_cell_embeddings_npy
        cell_output_output = config.bundled_cell_outputs_npy
        cell_names_output.write_text("\n".join(cell_names), encoding="utf-8")
        print(f"[Phase2] loaded bundled cell embeddings for {len(cell_names)} cells")
    else:
        phase1_bulk_model = RBULK(sequence_dim=int(np.load(config.sequence_npy).shape[1])).to(device)
        print(f"[Phase2] loading phase1 checkpoint: {phase1_checkpoint_path}")
        phase1_bulk_model = _load_model_state(
            phase1_bulk_model, Path(phase1_checkpoint_path), device=device, allow_full_pickle=allow_full_pickle
        )
        phase1_checkpoint_load = getattr(phase1_bulk_model, "_recipe_load_report", None)
        pause_matrix_df = load_pause_matrix(str(config.pause_matrix_csv)).reindex(expression_df.index).fillna(0.0)
        ppi_edge_index, ppi_edge_attr = load_ppi_graph(config.ppi_csv, add_loops=True)
        all_z_array, all_y_array, cell_names = export_bulk_embeddings_for_cells(
            model=phase1_bulk_model,
            expression=expression_df,
            meta=metadata_df,
            sequence_embeddings=np.load(config.sequence_npy),
            edge_index=ppi_edge_index,
            edge_attr=ppi_edge_attr,
            device=device,
            pause_matrix=pause_matrix_df,
        )
        np.save(cell_embedding_output, all_z_array)
        np.save(cell_output_output, all_y_array)
        cell_names_output.write_text("\n".join(cell_names), encoding="utf-8")
        print(f"[Phase2] exported cell embeddings for {len(cell_names)} cells")

    edge_index, edge_stats = build_cell_graph_edge_index(
        exp_values,
        n_neighbors=n_neighbors,
        n_pcs=n_pcs,
        seed=seed,
    )
    edge_index = edge_index.to(device)
    rich_mask = torch.tensor(
        (metadata_df["fraction"].to_numpy() == rich_fraction_label),
        dtype=torch.bool,
        device=device,
    )
    print(
        f"[Phase2] built shared cell graph: n_neighbors={n_neighbors}, "
        f"n_pcs={n_pcs}, edges={edge_stats['num_directed_edges']}"
    )

    model = RSCHead(input_dim=int(all_z_array.shape[2]), hidden_dim=hidden_dim, dropout=dropout).to(device)
    checkpoint = Path(checkpoint_path) if checkpoint_path else output_dir / "phase2_rsc_model.pth"
    history: list[dict[str, float]] = []
    checkpoint_load_report: dict[str, Any] | None = None
    graph_stats = {
        "mode": "shared_global_cell_graph",
        "n_neighbors": int(n_neighbors),
        "n_pcs": int(n_pcs),
        **edge_stats,
    }

    best_epoch = -1
    if (not train) and checkpoint_path and not checkpoint.exists():
        raise FileNotFoundError(f"Phase2 checkpoint not found: {checkpoint}")

    if train or not checkpoint.exists():
        print("[Phase2] training shared global cell graph")
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        best_state = deepcopy(model.state_dict())
        best_score = float("inf") if _is_loss_metric(selection_metric) else float("-inf")
        patience_counter = 0

        for epoch in range(1, max_epochs + 1):
            train_loss, train_r2 = _train_rsc_epoch(
                model, optimizer, all_z_array, edge_index, label_tensor, rich_mask, train_ids, device, batch_size
            )
            val_loss, val_r2 = _evaluate_rsc(
                model, all_z_array, edge_index, label_tensor, rich_mask, val_ids, device, batch_size
            )
            test_loss, test_r2 = _evaluate_rsc(
                model, all_z_array, edge_index, label_tensor, rich_mask, test_ids, device, batch_size
            )
            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": train_loss,
                    "train_r2": train_r2,
                    "val_loss": val_loss,
                    "val_r2": val_r2,
                    "test_loss": test_loss,
                    "test_r2": test_r2,
                }
            )
            epoch_metrics = history[-1]
            if epoch == 1 or epoch % 10 == 0:
                print(
                    f"[Phase2] Epoch {epoch:03d} | Train Loss: {train_loss:.3f}, Train R²: {train_r2:.3f} | "
                    f"Val Loss: {val_loss:.3f}, Val R²: {val_r2:.3f} | "
                    f"Test Loss: {test_loss:.3f}, Test R²: {test_r2:.3f}"
                )
            score = float(epoch_metrics[selection_metric])
            if _metric_improved(score, best_score, selection_metric):
                best_state = deepcopy(model.state_dict())
                best_epoch = epoch
                best_score = score
                patience_counter = 0
                print(f"[Phase2] New best model at epoch {epoch}: {selection_metric}={score:.3f}")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"[Phase2] Early stopping at epoch {epoch}")
                    break

        model.load_state_dict(best_state)
        torch.save(model.state_dict(), checkpoint)
    else:
        print(f"[Phase2] loading existing checkpoint: {checkpoint}")
        model = _load_model_state(model, checkpoint, device=device, allow_full_pickle=allow_full_pickle)
        checkpoint_load_report = getattr(model, "_recipe_load_report", None)

    train_loss, train_r2 = _evaluate_rsc(
        model, all_z_array, edge_index, label_tensor, rich_mask, train_ids, device, batch_size
    )
    val_loss, val_r2 = _evaluate_rsc(
        model, all_z_array, edge_index, label_tensor, rich_mask, val_ids, device, batch_size
    )
    test_loss, test_r2 = _evaluate_rsc(
        model, all_z_array, edge_index, label_tensor, rich_mask, test_ids, device, batch_size
    )

    predicted_matrix = _predict_all_cell_gene_values(model, all_z_array, edge_index, device, batch_size=batch_size)
    prediction_df = pd.DataFrame(
        predicted_matrix,
        index=list(exp_values.index),
        columns=list(expression_df.index),
    )
    prediction_csv = output_dir / "phase2_predicted_cell_matrix.csv"
    prediction_df.to_csv(prediction_csv)
    performance_prediction_df = pd.read_csv(prediction_csv, index_col=0)
    performance_prediction_df.index = performance_prediction_df.index.astype(str)
    performance_prediction_df.columns = performance_prediction_df.columns.astype(str).str.split(".").str[0]
    performance_prefix = f"seed{seed}_npcs{n_pcs}_k{n_neighbors}"
    performance_outputs = _write_phase2_performance_outputs(
        prediction_df=performance_prediction_df,
        metadata_df=metadata_df,
        ordered_df=ordered_df,
        label_values=label_values,
        test_ids=test_ids,
        output_dir=output_dir,
        prefix=performance_prefix,
        rich_fraction_label=rich_fraction_label,
    )

    metadata_output = metadata_df.copy()
    metadata_output["predicted_mean"] = predicted_matrix.mean(axis=1)
    metadata_csv = output_dir / "phase2_cell_metadata_with_predictions.csv"
    metadata_output.to_csv(metadata_csv)
    if history:
        pd.DataFrame(history).to_csv(output_dir / "phase2_history.csv", index=False)
    print(
        f"[Phase2] finished: train_r2={train_r2:.3f}, val_r2={val_r2:.3f}, "
        f"test_r2={test_r2:.3f}"
    )

    summary = {
        "seed": seed,
        "device": str(device),
        "graph": graph_stats,
        "split_sizes": {
            "train": int(len(train_ids)),
            "val": int(len(val_ids)),
            "test": int(len(test_ids)),
        },
        "selection_metric": selection_metric,
        "train_metrics": {"loss": train_loss, "r2": train_r2},
        "val_metrics": {"loss": val_loss, "r2": val_r2},
        "test_metrics": {"loss": test_loss, "r2": test_r2},
        "cell_count": int(predicted_matrix.shape[0]),
        "gene_count": int(predicted_matrix.shape[1]),
        "best_epoch": int(best_epoch),
        "phase1_checkpoint_load": phase1_checkpoint_load,
        "checkpoint_load": checkpoint_load_report,
        "inputs": {
            "expression_normalized_csv": str(config.expression_normalized_csv),
            "metadata_csv": str(config.metadata_csv),
            "cds_csv": str(config.cds_csv),
            "transcript_order_csv": str(config.transcript_order_csv),
            "bulk_reference_csv": str(config.bulk_reference_csv),
            "sequence_npy": str(config.sequence_npy),
            "ppi_csv": str(config.ppi_csv),
            "pause_matrix_csv": str(config.pause_matrix_csv),
            "phase1_checkpoint": str(phase1_checkpoint_path),
            "bundled_cell_embeddings_npy": str(config.bundled_cell_embeddings_npy),
            "bundled_cell_outputs_npy": str(config.bundled_cell_outputs_npy),
            "use_bundled_cell_embeddings": bool(use_bundled_cell_embeddings),
            "split_csv": str(Path(split_csv).expanduser().resolve()) if split_csv else None,
            "legacy_split_seed": None if split_csv else int(legacy_split_seed),
            "target_median_from_train": bool(target_median_from_train),
            "target_median": float(target_median),
            "selection_metric": selection_metric,
        },
        "outputs": {
            "model": str(checkpoint),
            "cell_embeddings": str(cell_embedding_output),
            "cell_outputs": str(cell_output_output),
            "cell_names": str(cell_names_output),
            "cell_predictions": str(prediction_csv),
            "predicted_cell_matrix": str(prediction_csv),
            "cell_metadata": str(metadata_csv),
            "performance": performance_outputs,
        },
    }
    if history:
        summary["outputs"]["history"] = str(output_dir / "phase2_history.csv")
    save_json(output_dir / "phase2_summary.json", summary)
    return summary


def _phase_chain_warnings(
    steps: tuple[str, ...],
    train_phase0: bool,
    train_phase1: bool,
    train_phase2: bool,
    use_bundled_cell_embeddings: bool,
    config: SingleCellTransferConfig,
) -> list[str]:
    """Messages for phase combinations where a retrained upstream phase is silently bypassed downstream (M3)."""
    messages: list[str] = []
    phase0_retrained = "phase0" in steps and train_phase0
    phase1_retrained = "phase1" in steps and train_phase1
    if phase0_retrained and "phase1" in steps and not train_phase1:
        checkpoint = config.phase1_checkpoint
        if checkpoint is not None and Path(checkpoint).exists():
            messages.append(
                f"Phase 0 is retrained but phase 1 is not (--train-phase1 not set): phase 1 loads the existing checkpoint "
                f"{checkpoint}, which was fine-tuned from a different phase-0 model, so the new phase 0 is not used "
                "downstream. Pass --train-phase1 (and --train-phase2) to propagate it."
            )
    if (phase0_retrained or phase1_retrained) and "phase2" in steps and use_bundled_cell_embeddings:
        messages.append(
            f"An upstream phase is retrained but phase 2 uses the bundled cell embeddings "
            f"({config.bundled_cell_embeddings_npy}), which come from the bundled phase-1 model; the retrained model is "
            "not used by phase 2. Drop --use-bundled-cell-embeddings to recompute the embeddings."
        )
    if (phase0_retrained or phase1_retrained) and "phase2" in steps and not train_phase2:
        checkpoint = config.phase2_checkpoint or config.bundled_phase2_checkpoint
        if checkpoint is not None and Path(checkpoint).exists():
            messages.append(
                f"An upstream phase is retrained but phase 2 is not (--train-phase2 not set): the existing phase-2 head "
                f"{checkpoint} was trained on embeddings of a different phase-1 model and is applied to the new ones. "
                "Pass --train-phase2 to retrain it."
            )
    return messages


def run_single_cell_transfer(
    output_dir: str | Path,
    steps: tuple[str, ...] = ("phase0", "phase1", "phase2"),
    seed: int = 12,
    device_name: str | None = None,
    train_phase0: bool = False,
    train_phase1: bool = False,
    train_phase2: bool = False,
    data_root: str | Path | None = None,
    model_root: str | Path | None = None,
    bulk_reference_csv: str | Path | None = None,
    transcript_order_csv: str | Path | None = None,
    sequence_npy: str | Path | None = None,
    ppi_csv: str | Path | None = None,
    cds_csv: str | Path | None = None,
    phase0_pause_csv: str | Path | None = None,
    phase1_pause_csv: str | Path | None = None,
    expression_csv: str | Path | None = None,
    expression_normalized_csv: str | Path | None = None,
    metadata_csv: str | Path | None = None,
    pause_matrix_csv: str | Path | None = None,
    phase0_init_checkpoint: str | Path | None = None,
    phase1_checkpoint: str | Path | None = None,
    phase2_checkpoint: str | Path | None = None,
    phase0_split_csv: str | Path | None = None,
    phase1_split_csv: str | Path | None = None,
    phase2_split_csv: str | Path | None = None,
    use_bundled_cell_embeddings: bool = False,
    phase2_n_neighbors: int = 3,
    phase2_n_pcs: int = 50,
    phase2_selection_metric: str = "val_r2",
    legacy_split_seed: int = LEGACY_SPLIT_SEED,
    target_median_from_train: bool = False,
    allow_full_pickle: bool = False,
    strict_phase_chain: bool = False,
) -> dict[str, Any]:
    """First-release (legacy) single-cell Module D: phase 0 -> phase 1 -> phase 2.

    The phase-1 and phase-2 gene splits are drawn independently of phase 0 unless split CSVs are given, so their
    ``test_metrics`` are not held-out estimates; use the v2 workflow (``run_module_d.py`` default) for held-out results.
    When an upstream phase is retrained but a downstream phase would reuse a bundled checkpoint or bundled cell
    embeddings, a ``RuntimeWarning`` is emitted and recorded under ``phase_chain_warnings`` in the summary
    (``strict_phase_chain=True`` raises a ``ValueError`` instead)."""
    config = with_single_cell_input_paths(
        SINGLE_CELL_TRANSFER_CONFIG,
        data_root=data_root,
        model_root=model_root,
        bulk_reference_csv=bulk_reference_csv,
        transcript_order_csv=transcript_order_csv,
        sequence_npy=sequence_npy,
        ppi_csv=ppi_csv,
        cds_csv=cds_csv,
        phase0_pause_csv=phase0_pause_csv,
        phase1_pause_csv=phase1_pause_csv,
        expression_csv=expression_csv,
        expression_normalized_csv=expression_normalized_csv,
        metadata_csv=metadata_csv,
        pause_matrix_csv=pause_matrix_csv,
        phase0_init_checkpoint=phase0_init_checkpoint,
        phase1_checkpoint=phase1_checkpoint,
        phase2_checkpoint=phase2_checkpoint,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Transfer] steps={steps}, seed={seed}, output_dir={output_dir}")

    steps = tuple(step.lower() for step in steps)
    phase_chain_warnings = _phase_chain_warnings(
        steps=steps,
        train_phase0=train_phase0,
        train_phase1=train_phase1,
        train_phase2=train_phase2,
        use_bundled_cell_embeddings=use_bundled_cell_embeddings,
        config=config,
    )
    for message in phase_chain_warnings:
        if strict_phase_chain:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    phase0_summary = None
    phase1_summary = None
    phase2_summary = None

    phase0_dir = output_dir / "phase0"
    phase1_dir = output_dir / "phase1"
    phase2_dir = output_dir / "phase2"

    if "phase0" in steps:
        phase0_summary = run_single_cell_phase0(
            output_dir=phase0_dir,
            seed=seed,
            device_name=device_name,
            train=train_phase0,
            config=config,
            split_csv=phase0_split_csv,
            target_median_from_train=target_median_from_train,
            allow_full_pickle=allow_full_pickle,
        )
    if "phase1" in steps:
        phase0_checkpoint_path = (
            phase0_summary["outputs"]["model"]
            if phase0_summary is not None
            else str(config.phase0_init_checkpoint or phase0_dir / "phase0_bulk_self_learning_model.pth")
        )
        phase1_model_checkpoint = None if train_phase1 else config.phase1_checkpoint
        phase1_summary = run_single_cell_phase1(
            output_dir=phase1_dir,
            phase0_checkpoint_path=phase0_checkpoint_path,
            seed=seed,
            device_name=device_name,
            train=train_phase1,
            checkpoint_path=phase1_model_checkpoint,
            config=config,
            split_csv=phase1_split_csv,
            legacy_split_seed=legacy_split_seed,
            target_median_from_train=target_median_from_train,
            allow_full_pickle=allow_full_pickle,
        )
    if "phase2" in steps:
        phase1_checkpoint_path = (
            phase1_summary["outputs"]["model"]
            if phase1_summary is not None
            else str(config.phase1_checkpoint or phase1_dir / "phase1_pseudobulk_model.pth")
        )
        phase2_model_checkpoint = None if train_phase2 else (config.phase2_checkpoint or config.bundled_phase2_checkpoint)
        phase2_summary = run_single_cell_phase2(
            output_dir=phase2_dir,
            phase1_checkpoint_path=phase1_checkpoint_path,
            seed=seed,
            device_name=device_name,
            train=train_phase2,
            checkpoint_path=phase2_model_checkpoint,
            config=config,
            split_csv=phase2_split_csv,
            use_bundled_cell_embeddings=use_bundled_cell_embeddings,
            n_neighbors=phase2_n_neighbors,
            n_pcs=phase2_n_pcs,
            selection_metric=phase2_selection_metric,
            legacy_split_seed=legacy_split_seed,
            target_median_from_train=target_median_from_train,
            allow_full_pickle=allow_full_pickle,
        )

    summary = {
        "steps": list(steps),
        "inputs": {
            "bulk_reference_csv": str(config.bulk_reference_csv),
            "transcript_order_csv": str(config.transcript_order_csv),
            "sequence_npy": str(config.sequence_npy),
            "ppi_csv": str(config.ppi_csv),
            "cds_csv": str(config.cds_csv),
            "phase0_pause_csv": str(config.phase0_pause_csv),
            "phase1_pause_csv": str(config.phase1_pause_csv),
            "expression_csv": str(config.expression_csv),
            "expression_normalized_csv": str(config.expression_normalized_csv),
            "metadata_csv": str(config.metadata_csv),
            "pause_matrix_csv": str(config.pause_matrix_csv),
            "phase0_init_checkpoint": str(config.phase0_init_checkpoint) if config.phase0_init_checkpoint else None,
            "phase1_checkpoint": str(config.phase1_checkpoint) if config.phase1_checkpoint else None,
            "phase2_checkpoint": str(config.phase2_checkpoint) if config.phase2_checkpoint else None,
            "use_bundled_cell_embeddings": bool(use_bundled_cell_embeddings),
            "phase0_split_csv": str(Path(phase0_split_csv).expanduser().resolve()) if phase0_split_csv else None,
            "phase1_split_csv": str(Path(phase1_split_csv).expanduser().resolve()) if phase1_split_csv else None,
            "phase2_split_csv": str(Path(phase2_split_csv).expanduser().resolve()) if phase2_split_csv else None,
            "phase2_n_neighbors": int(phase2_n_neighbors),
            "phase2_n_pcs": int(phase2_n_pcs),
            "phase2_selection_metric": phase2_selection_metric,
            "legacy_split_seed": int(legacy_split_seed),
            "target_median_from_train": bool(target_median_from_train),
        },
        "phase_chain_warnings": phase_chain_warnings,
        "phase0": phase0_summary,
        "phase1": phase1_summary,
        "phase2": phase2_summary,
    }
    save_json(output_dir / "single_cell_transfer_summary.json", summary)
    return summary
