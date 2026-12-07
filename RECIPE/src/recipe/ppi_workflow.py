from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .assets import PPI_MODEL_DIR
from .bulk_regression import predict_bulk_outputs
from .bulk_workflow import (
    build_bulk_graph_for_task,
    custom_input_overrides,
    load_model_state,
    make_bulk_model,
    require_checkpoint_for_custom_inputs,
)
from .models import RBULK
from .ppi_inference import (
    DEFAULT_ADD_THRESHOLD,
    DEFAULT_PAIR_ENCODING,
    DEFAULT_REMOVE_THRESHOLD,
    infer_candidate_edges,
    load_edge_classifier_checkpoint,
    load_positive_ppi_edges,
    pair_codes,
    removed_edge_mask,
    save_edge_classifier,
    save_new_edges_csv,
    save_score_matrix,
    score_edge_index,
    train_edge_classifier as train_edge_classifier_model,
)
from .utils import resolve_device, save_json, set_seed


def _filter_new_edges(candidate_edges: torch.Tensor, candidate_scores: torch.Tensor, known_edges: torch.Tensor):
    """Drop candidate pairs that are already in the input network (either orientation)."""
    if candidate_edges.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long), torch.empty(0, dtype=torch.float32)
    num_nodes = int(max(candidate_edges.max().item(), known_edges.max().item() if known_edges.numel() else 0)) + 1
    known_codes = np.sort(pair_codes(known_edges, num_nodes))
    candidate_codes = pair_codes(candidate_edges, num_nodes)
    if known_codes.size:
        position = np.minimum(np.searchsorted(known_codes, candidate_codes), known_codes.size - 1)
        keep = known_codes[position] != candidate_codes
    else:
        keep = np.ones(candidate_codes.shape, dtype=bool)
    keep_tensor = torch.as_tensor(np.flatnonzero(keep), dtype=torch.long)
    return candidate_edges[:, keep_tensor], candidate_scores[keep_tensor]


def _coexpression_summary(matrix: np.ndarray | None, edge_index: torch.Tensor) -> dict[str, float]:
    if matrix is None or edge_index.numel() == 0:
        return {"mean": float("nan"), "median": float("nan"), "median_abs": float("nan")}

    src = edge_index[0].cpu().numpy().astype(int)
    dst = edge_index[1].cpu().numpy().astype(int)
    values = matrix[src, dst]
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "median_abs": float(np.median(np.abs(values))),
    }


def _default_edge_checkpoint(species: str, model_root: str | Path | None = None) -> Path:
    checkpoint = PPI_MODEL_DIR / f"{species.lower()}_edge_classifier.pth"
    if model_root is None:
        return checkpoint
    return Path(model_root).expanduser().resolve() / "ppi" / checkpoint.name


def _read_candidate_edges_csv(path: str | Path) -> tuple[torch.Tensor, torch.Tensor | None]:
    df = pd.read_csv(path)
    if {"node1", "node2"}.issubset(df.columns):
        src_col, dst_col = "node1", "node2"
    elif {"source", "target"}.issubset(df.columns):
        src_col, dst_col = "source", "target"
    else:
        raise ValueError("Candidate edge CSV must contain node1/node2 or source/target columns.")

    endpoints = df[[src_col, dst_col]].apply(pd.to_numeric, errors="coerce")
    if endpoints.isna().any().any():
        raise ValueError("Candidate edge endpoints must be integer node indices.")
    endpoint_values = endpoints.to_numpy(dtype=np.float64)
    if not np.equal(endpoint_values, np.floor(endpoint_values)).all():
        raise ValueError("Candidate edge endpoints must be integer node indices.")
    edge_index = torch.tensor(endpoint_values.astype(np.int64).T, dtype=torch.long)
    score_col = "probability" if "probability" in df.columns else "score" if "score" in df.columns else None
    if score_col is None:
        scores = None
    else:
        scores = torch.tensor(pd.to_numeric(df[score_col], errors="coerce").to_numpy(dtype=np.float32))
    return edge_index, scores


def _validate_candidate_edges(candidate_edges: torch.Tensor, node_count: int) -> None:
    if candidate_edges.ndim != 2 or candidate_edges.size(0) != 2:
        raise ValueError("Candidate edges must have shape [2, edge_count].")
    if candidate_edges.numel() and (candidate_edges.min().item() < 0 or candidate_edges.max().item() >= node_count):
        raise ValueError(f"Candidate edge endpoint is outside the valid node range [0, {node_count - 1}].")


def run_ppi_refinement(
    species: str,
    condition_name: str,
    output_dir: str | Path,
    seed: int = 12,
    device_name: str | None = None,
    bulk_checkpoint_path: str | Path | None = None,
    edge_learning_rate: float = 1e-3,
    edge_batch_size: int = 8192,
    edge_max_epochs: int = 30,
    edge_patience: int = 5,
    negative_ratio: float = 1.0,
    add_threshold: float = DEFAULT_ADD_THRESHOLD,
    remove_threshold: float = DEFAULT_REMOVE_THRESHOLD,
    pair_encoding: str = DEFAULT_PAIR_ENCODING,
    edge_val_fraction: float = 0.1,
    export_score_matrix: bool = False,
    train_edge_classifier: bool = False,
    edge_checkpoint_path: str | Path | None = None,
    candidate_edge_csv: str | Path | None = None,
    skip_candidate_inference: bool = False,
    log_every: int = 1,
    data_root: str | Path | None = None,
    model_root: str | Path | None = None,
    reference_csv: str | Path | None = None,
    sequence_npy: str | Path | None = None,
    ppi_csv: str | Path | None = None,
    coexpression_csv: str | Path | None = None,
    expression_col: str | None = None,
    target_col: str | None = None,
    pause_col: str | None = None,
    use_pause: bool = True,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Module C: score every protein pair with the edge classifier and refine the input network.

    The refined network keeps the input interactions with symmetric score >= ``remove_threshold``, removes those
    below it, and adds the pairs outside the input network with score > ``add_threshold``. ``threshold`` is the
    former name of ``add_threshold``.
    """
    if threshold is not None:
        add_threshold = float(threshold)
    if not 0.0 <= remove_threshold < add_threshold <= 1.0:
        raise ValueError("Thresholds must satisfy 0 <= remove_threshold < add_threshold <= 1.")
    set_seed(seed)
    device = resolve_device(device_name)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config, bulk_df, data, scaling_summary = build_bulk_graph_for_task(
        species=species,
        task="known",
        condition_name=condition_name,
        scale_method="log_median",
        data_root=data_root,
        model_root=model_root,
        reference_csv=reference_csv,
        sequence_npy=sequence_npy,
        ppi_csv=ppi_csv,
        expression_col=expression_col,
        target_col=target_col,
        pause_col=pause_col,
        use_pause=use_pause,
    )
    if bulk_checkpoint_path is None:
        require_checkpoint_for_custom_inputs(
            custom_input_overrides(species, "known", data_root, model_root, reference_csv, sequence_npy, ppi_csv),
            species,
            "known",
        )
    model: RBULK = make_bulk_model(data, device=device)
    checkpoint = Path(bulk_checkpoint_path) if bulk_checkpoint_path else config.default_checkpoint
    if checkpoint is None or not checkpoint.exists():
        raise FileNotFoundError("A trained bulk checkpoint is required before running module C.")

    model = load_model_state(model, checkpoint, device=device)
    bulk_checkpoint_load = {
        k: v for k, v in (getattr(model, "_recipe_load_report", None) or {}).items() if k != "recipe_metadata"
    }
    data = data.to(device)
    _, node_embeddings = predict_bulk_outputs(model, data)
    num_nodes = int(node_embeddings.size(0))
    positive_edges = load_positive_ppi_edges(config.ppi_csv)
    node_ids = bulk_df["transcript_id"].astype(str).tolist() if "transcript_id" in bulk_df.columns else None

    edge_checkpoint = Path(edge_checkpoint_path).expanduser().resolve() if edge_checkpoint_path else _default_edge_checkpoint(
        species=species,
        model_root=model_root,
    )
    val_pairs = np.empty((0, 2), dtype=np.int64)
    if (not train_edge_classifier) and edge_checkpoint.exists():
        edge_model, edge_summary = load_edge_classifier_checkpoint(
            checkpoint_path=edge_checkpoint,
            embedding_dim=int(node_embeddings.size(1)),
            device=device,
        )
        edge_summary["source"] = "checkpoint"
    else:
        if (not train_edge_classifier) and not edge_checkpoint.exists():
            print(f"[Module C] Edge checkpoint not found, training a new classifier: {edge_checkpoint}")
        edge_model, edge_summary = train_edge_classifier_model(
            node_embeddings=node_embeddings,
            positive_edge_index=positive_edges,
            device=device,
            lr=edge_learning_rate,
            batch_size=edge_batch_size,
            max_epochs=edge_max_epochs,
            patience=edge_patience,
            negative_ratio=negative_ratio,
            log_every=log_every,
            pair_encoding=pair_encoding,
            val_fraction=edge_val_fraction,
            seed=seed,
        )
        val_pairs = edge_summary.pop("_val_pairs")
        edge_summary["source"] = "trained"
        edge_summary["requested_checkpoint"] = str(edge_checkpoint)

    # every input pair, scored symmetrically; removal = score < remove_threshold
    positive_scores = score_edge_index(
        model=edge_model,
        node_embeddings=node_embeddings,
        edge_index=positive_edges,
        device=device,
    )
    removed_mask = removed_edge_mask(positive_scores, remove_threshold)
    removed_edges = positive_edges[:, removed_mask]
    removed_scores = positive_scores[removed_mask]
    retained_edges = positive_edges[:, ~removed_mask]

    score_matrix = None
    candidate_source = "inferred"
    if candidate_edge_csv:
        candidate_edges, candidate_scores = _read_candidate_edges_csv(candidate_edge_csv)
        _validate_candidate_edges(candidate_edges, num_nodes)
        model_scores = score_edge_index(
            model=edge_model,
            node_embeddings=node_embeddings,
            edge_index=candidate_edges,
            device=device,
        )
        if candidate_scores is None:
            candidate_scores = model_scores
        else:
            missing_scores = ~torch.isfinite(candidate_scores)
            candidate_scores[missing_scores] = model_scores[missing_scores]
        keep = candidate_scores > add_threshold
        candidate_edges, candidate_scores = candidate_edges[:, keep], candidate_scores[keep]
        candidate_source = "csv"
    elif skip_candidate_inference:
        candidate_edges = torch.empty((2, 0), dtype=torch.long)
        candidate_scores = torch.empty(0, dtype=torch.float32)
        candidate_source = "skipped"
    else:
        candidate_edges, candidate_scores, score_matrix = infer_candidate_edges(
            model=edge_model,
            node_embeddings=node_embeddings,
            device=device,
            threshold=add_threshold,
            export_score_matrix=export_score_matrix,
        )
    new_edges, new_scores = _filter_new_edges(candidate_edges, candidate_scores, positive_edges)

    edge_model_path = output_dir / "edge_classifier.pth"
    known_edge_score_csv = output_dir / "known_edge_scores.csv"
    new_edge_csv = output_dir / "candidate_edges.csv"
    removed_edge_csv = output_dir / "removed_edges.csv"
    refined_edge_csv = output_dir / "refined_ppi_edges.csv"
    summary_json = output_dir / "summary.json"
    embedding_npy = output_dir / "bulk_node_embeddings.npy"

    if edge_summary["source"] == "trained":
        save_edge_classifier(
            edge_model,
            edge_model_path,
            metadata={
                "species": species,
                "condition": condition_name.upper(),
                "seed": int(seed),
                "bulk_checkpoint": str(checkpoint),
                "ppi_csv": str(config.ppi_csv),
                "val_fraction": float(edge_val_fraction),
                "val_metrics": edge_summary.get("val_metrics"),
            },
        )
    elif isinstance(edge_model, torch.nn.Module) and hasattr(edge_model, "pair_encoding") and hasattr(edge_model, "embedding_dim"):
        save_edge_classifier(edge_model, edge_model_path, metadata={"copied_from": str(edge_checkpoint)})
    else:  # first-release full-model object: keep its weights as a state dict
        torch.save(edge_model.state_dict(), edge_model_path)

    val_codes = np.sort(pair_codes(val_pairs.T, num_nodes)) if len(val_pairs) else np.empty(0, dtype=np.int64)
    positive_codes = pair_codes(positive_edges, num_nodes)
    is_val = np.isin(positive_codes, val_codes)
    known_scores_df = pd.DataFrame(
        {
            "source": positive_edges[0].cpu().numpy(),
            "target": positive_edges[1].cpu().numpy(),
            "score": positive_scores.cpu().numpy(),
            "classifier_split": np.where(is_val, "val", "train" if edge_summary["source"] == "trained" else "unknown"),
            "removed": removed_mask.cpu().numpy(),
        }
    )
    if node_ids is not None:
        ids = np.asarray(node_ids, dtype=object)
        known_scores_df.insert(2, "source_id", ids[known_scores_df["source"].to_numpy()])
        known_scores_df.insert(3, "target_id", ids[known_scores_df["target"].to_numpy()])
    known_scores_df.to_csv(known_edge_score_csv, index=False)
    save_new_edges_csv(new_edge_csv, new_edges, new_scores, node_ids=node_ids)
    save_new_edges_csv(removed_edge_csv, removed_edges, removed_scores, node_ids=node_ids)
    refined = pd.DataFrame(
        {
            "node1": np.concatenate((retained_edges[0].numpy(), new_edges[0].numpy())),
            "node2": np.concatenate((retained_edges[1].numpy(), new_edges[1].numpy())),
            "status": ["input"] * int(retained_edges.size(1)) + ["added"] * int(new_edges.size(1)),
        }
    )
    refined.to_csv(refined_edge_csv, index=False)
    np.save(embedding_npy, node_embeddings.numpy())

    if score_matrix is not None:
        save_score_matrix(output_dir / "edge_score_matrix.npy", score_matrix)

    coexpression_path = (
        Path(coexpression_csv).expanduser().resolve()
        if coexpression_csv
        else config.ppi_csv.with_name(f"{species.lower()}_coexpression.csv")
    )
    coexpression = pd.read_csv(coexpression_path).to_numpy(dtype=np.float32) if coexpression_path.exists() else None
    if coexpression is not None and coexpression.shape != (num_nodes, num_nodes):
        coexpression = None
    summary = {
        "species": species,
        "condition": condition_name.upper(),
        "device": str(device),
        "bulk_checkpoint": str(checkpoint),
        "bulk_checkpoint_load": bulk_checkpoint_load,
        "edge_classifier": edge_summary,
        "scoring": "symmetric pair score s(i, j) = [C(h_i, h_j) + C(h_j, h_i)] / 2; unordered pairs i < j",
        "add_threshold": float(add_threshold),
        "remove_threshold": float(remove_threshold),
        "candidate_source": candidate_source,
        "node_count": num_nodes,
        "known_edge_count": int(positive_edges.size(1)),
        "added_edge_count": int(new_edges.size(1)),
        "removed_edge_count": int(removed_edges.size(1)),
        "removed_edge_fraction": float(removed_mask.float().mean().item()) if removed_mask.numel() else float("nan"),
        "refined_edge_count": int(len(refined)),
        "candidate_edge_count": int(new_edges.size(1)),
        "mean_positive_edge_score": float(positive_scores.mean().item()) if positive_scores.numel() else float("nan"),
        "mean_candidate_edge_score": float(new_scores.mean().item()) if new_scores.numel() else float("nan"),
        "coexpression_known": _coexpression_summary(coexpression, positive_edges),
        "coexpression_retained": _coexpression_summary(coexpression, retained_edges),
        "coexpression_removed": _coexpression_summary(coexpression, removed_edges),
        "coexpression_candidates": _coexpression_summary(coexpression, new_edges),
        "scaling": scaling_summary,
        "inputs": {
            "reference_csv": str(config.reference_csv),
            "sequence_npy": str(config.sequence_npy),
            "ppi_csv": str(config.ppi_csv),
            "bulk_checkpoint": str(checkpoint),
            "edge_checkpoint": str(edge_checkpoint),
            "candidate_edge_csv": str(Path(candidate_edge_csv).expanduser().resolve()) if candidate_edge_csv else None,
            "coexpression_csv": str(coexpression_path),
        },
        "outputs": {
            "edge_model": str(edge_model_path),
            "known_edge_scores": str(known_edge_score_csv),
            "candidate_edges": str(new_edge_csv),
            "removed_edges": str(removed_edge_csv),
            "refined_ppi_edges": str(refined_edge_csv),
            "bulk_node_embeddings": str(embedding_npy),
        },
    }
    if score_matrix is not None:
        summary["outputs"]["edge_score_matrix"] = str(output_dir / "edge_score_matrix.npy")
    save_json(summary_json, summary)
    return summary
