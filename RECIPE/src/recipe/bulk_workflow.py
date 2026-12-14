from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .bulk_data import split_index_tensor
from .bulk_regression import (
    BulkConditionSpec,
    evaluate_graph_regression,
    inverse_scale_values,
    load_bulk_dataframe,
    build_bulk_graph_from_dataframe,
    predict_bulk_outputs,
    train_single_graph_bulk,
    rescale_target_with_train_median,
)
from .config import BulkTaskConfig, get_bulk_task_config, with_bulk_input_paths
from .models import RBULK
from .utils import load_torch_checkpoint, remap_legacy_rbulk_state_dict, resolve_device, save_json, set_seed, state_fingerprint


@dataclass(frozen=True)
class BulkSplitBundle:
    train_idx: torch.Tensor
    val_idx: torch.Tensor
    test_idx: torch.Tensor
    pool_idx: torch.Tensor


def _check_bulk_input_files(config: BulkTaskConfig) -> None:
    required_paths = {
        "reference_csv": config.reference_csv,
        "sequence_npy": config.sequence_npy,
        "ppi_csv": config.ppi_csv,
    }
    if config.pause_csv is not None:
        required_paths["pause_csv"] = config.pause_csv

    missing = [(name, path) for name, path in required_paths.items() if not Path(path).exists()]
    if not missing:
        return

    details = "; ".join(f"{name}={path}" for name, path in missing)
    extra = ""
    if config.species.lower() == "human" and Path(config.ppi_csv).name == "human_ppi_unknown.csv":
        extra = (
            " The human bulk workflows (known and unknown proteins) require the external PPI graph "
            "`data/networks/human_ppi_unknown.csv` (about 97 MiB after extraction). "
            "Download instructions: https://github.com/mcgilldinglab/RECIPE/blob/main/RECIPE/docs/data.md"
        )
    raise FileNotFoundError(f"Missing RECIPE input file(s): {details}.{extra}")


def build_bulk_graph_for_task(
    species: str,
    task: str,
    condition_name: str,
    scale_method: str = "log_median",
    data_root: str | Path | None = None,
    model_root: str | Path | None = None,
    reference_csv: str | Path | None = None,
    sequence_npy: str | Path | None = None,
    ppi_csv: str | Path | None = None,
    pause_csv: str | Path | None = None,
    expression_col: str | None = None,
    target_col: str | None = None,
    pause_col: str | None = None,
    use_pause: bool = True,
) -> tuple[BulkTaskConfig, pd.DataFrame, Any, dict[str, Any]]:
    config = with_bulk_input_paths(
        get_bulk_task_config(task=task, species=species),
        data_root=data_root,
        model_root=model_root,
        reference_csv=reference_csv,
        sequence_npy=sequence_npy,
        ppi_csv=ppi_csv,
        pause_csv=pause_csv,
    )
    _check_bulk_input_files(config)
    condition = config.conditions[condition_name.upper()]
    condition = BulkConditionSpec(
        name=condition.name,
        expression_col=expression_col or condition.expression_col,
        target_col=target_col or condition.target_col,
        pause_col=(pause_col or condition.pause_col) if use_pause else None,
    )
    bulk_df = load_bulk_dataframe(
        reference_csv_path=config.reference_csv,
        pause_csv_path=config.pause_csv,
        pause_col_name=condition.pause_col if config.pause_csv else None,
    )
    data, scaling_summary = build_bulk_graph_from_dataframe(
        bulk_df=bulk_df,
        condition=condition,
        sequence_npy_path=config.sequence_npy,
        ppi_csv_path=config.ppi_csv,
        scale_method=scale_method,
        reference_df=bulk_df,
        add_loops=True,
    )
    return config, bulk_df, data, scaling_summary


def build_labeled_splits(target_tensor: torch.Tensor, seed: int) -> BulkSplitBundle:
    target_values = target_tensor.detach().cpu().view(-1).numpy()
    labeled_idx = np.where(np.isfinite(target_values) & (~np.isclose(target_values, 0.0)))[0]
    unlabeled_idx = np.where(np.isclose(target_values, 0.0))[0]

    if labeled_idx.size < 3:
        raise ValueError("At least three labeled nodes are required for train/val/test splits.")

    train_idx, val_idx, test_idx = split_index_tensor(torch.tensor(labeled_idx, dtype=torch.long), seed=seed)
    pool_idx = torch.tensor(unlabeled_idx, dtype=torch.long)
    return BulkSplitBundle(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx, pool_idx=pool_idx)


def _strip_version(values) -> np.ndarray:
    return np.asarray([str(value).split(".")[0] for value in values], dtype=object)


def load_labeled_splits_from_csv(
    split_csv: str | Path,
    node_count: int,
    transcript_ids: list[str] | None = None,
    target_values: np.ndarray | None = None,
) -> BulkSplitBundle:
    """Read a split CSV. When ``transcript_ids`` is given and the CSV has a ``transcript_id`` column, the rows must
    describe the same transcripts in the same node order (version suffixes ignored). When ``target_values`` is given,
    every train/val/test node must have a finite, non-zero target."""
    split_df = pd.read_csv(split_csv)
    if "split" not in split_df.columns:
        raise ValueError(f"Split CSV must include a 'split' column: {split_csv}")

    if "node_index" in split_df.columns:
        node_indices = split_df["node_index"].to_numpy(dtype=np.int64)
    else:
        node_indices = np.arange(len(split_df), dtype=np.int64)

    if len(node_indices) != node_count:
        raise ValueError(
            f"Split CSV row count ({len(node_indices)}) does not match graph node count ({node_count})."
        )
    if node_indices.min(initial=0) < 0 or node_indices.max(initial=-1) >= node_count:
        raise ValueError(f"Split CSV has node_index values outside 0..{node_count - 1}: {split_csv}")

    if len(np.unique(node_indices)) != len(node_indices):
        raise ValueError(f"Split CSV has duplicated node_index values: {split_csv}")

    if transcript_ids is not None and "transcript_id" in split_df.columns:
        expected = _strip_version(np.asarray(transcript_ids, dtype=object)[node_indices])
        observed = _strip_version(split_df["transcript_id"].to_numpy())
        mismatch = np.flatnonzero(expected != observed)
        if mismatch.size:
            first = int(mismatch[0])
            raise ValueError(
                f"Split CSV {split_csv} does not match the reference table: {mismatch.size} rows have a different "
                f"transcript_id (first: row {first}, split {observed[first]!r} vs reference {expected[first]!r})."
            )

    split_labels = split_df["split"].astype(str).str.lower().to_numpy()

    if target_values is not None:
        targets = np.asarray(target_values, dtype=np.float64).reshape(-1)[node_indices]
        assigned = np.isin(split_labels, ["train", "val", "test"])
        invalid = assigned & ~(np.isfinite(targets) & ~np.isclose(targets, 0.0))
        if invalid.any():
            raise ValueError(
                f"Split CSV {split_csv} assigns {int(invalid.sum())} node(s) with a missing or zero target to "
                "train/val/test for the selected target column; relabel them as 'unlabeled'."
            )

    def _indices_for(label: str) -> torch.Tensor:
        return torch.tensor(node_indices[split_labels == label], dtype=torch.long)

    assigned_mask = np.isin(split_labels, ["train", "val", "test"])
    pool_idx = torch.tensor(node_indices[~assigned_mask], dtype=torch.long)
    return BulkSplitBundle(
        train_idx=_indices_for("train"),
        val_idx=_indices_for("val"),
        test_idx=_indices_for("test"),
        pool_idx=pool_idx,
    )


def _torch_load_checkpoint(checkpoint_path: Path, device: torch.device, allow_full_pickle: bool = False):
    return load_torch_checkpoint(checkpoint_path, map_location=device, allow_full_pickle=allow_full_pickle)


def load_model_state(
    model: torch.nn.Module, checkpoint_path: Path, device: torch.device, allow_full_pickle: bool = False
) -> torch.nn.Module:
    payload = _torch_load_checkpoint(checkpoint_path, device, allow_full_pickle=allow_full_pickle)
    metadata = None
    if isinstance(payload, dict) and "state_dict" in payload:
        metadata = payload.get("recipe_metadata")
        payload = payload["state_dict"]
    if hasattr(payload, "state_dict"):
        payload = payload.state_dict()
    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported checkpoint payload type: {type(payload)!r}")
    clean_state = {}
    for key, value in payload.items():
        clean_key = key[7:] if key.startswith("module.") else key
        clean_state[clean_key] = value
    clean_state, remapped_keys = remap_legacy_rbulk_state_dict(clean_state)
    try:
        model.load_state_dict(clean_state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Checkpoint {checkpoint_path} does not fit the model built for these inputs (for example a different "
            "sequence-embedding width or another architecture). Train a new model with --train or pass a matching "
            f"--checkpoint-path.\n{exc}"
        ) from exc
    load_report = {
        "path": str(checkpoint_path),
        "loaded_key_count": int(len(clean_state)),
        "remapped_legacy_key_count": int(len(remapped_keys)),
        "remapped_legacy_keys": remapped_keys,
        "missing_keys": [],
        "unexpected_keys": [],
        "recipe_metadata": metadata,
        "state_fingerprint": state_fingerprint(model.state_dict()),
    }
    setattr(model, "_recipe_load_report", load_report)
    return model


def split_record(splits: BulkSplitBundle) -> dict[str, Any]:
    """Node indices of a split and a short hash, stored in checkpoints trained by RECIPE."""
    record: dict[str, Any] = {}
    digest = hashlib.sha256()
    for name in ("train", "val", "test"):
        indices = np.sort(getattr(splits, f"{name}_idx").cpu().numpy().astype(np.int64))
        record[f"{name}_idx"] = indices.tolist()
        digest.update(name.encode())
        digest.update(indices.tobytes())
    record["sha256"] = digest.hexdigest()[:16]
    return record


def _all_nodes_split_check(
    metadata: dict[str, Any], current: dict[str, Any], condition_name: str | None
) -> dict[str, Any]:
    """Checkpoint trained on every protein of one condition (no held-out proteins), e.g. the bundled known-protein models."""
    recorded = metadata["split"]
    train_condition = str(recorded.get("train_condition") or metadata.get("condition") or "").upper() or None
    evaluation_condition = condition_name.upper() if condition_name else None
    same_condition = train_condition is None or evaluation_condition is None or train_condition == evaluation_condition
    status = "in_sample" if same_condition else "condition_transfer"
    if same_condition:
        note = (
            f"the checkpoint was trained on every protein under {train_condition or 'this condition'}; the val/test "
            "metrics of this split are training-set fits, not held-out estimates. Use --train for held-out-protein metrics."
        )
    else:
        note = (
            f"the checkpoint was trained on every protein under {train_condition} and is evaluated under "
            f"{evaluation_condition}: the val/test proteins of this split were training proteins (under the other "
            "condition), so the metrics measure transfer to a new condition on seen proteins, not prediction for "
            "held-out proteins. Use --train for held-out-protein metrics."
        )
    warnings.warn(note, RuntimeWarning, stacklevel=3)
    return {
        "status": status,
        "scheme": "all_nodes",
        "train_condition": train_condition,
        "evaluation_condition": evaluation_condition,
        "evaluation_split_sha256": current["sha256"],
        "val_nodes_in_checkpoint_training": int(len(current["val_idx"])),
        "test_nodes_in_checkpoint_training": int(len(current["test_idx"])),
        "note": note,
    }


def check_checkpoint_split(
    metadata: dict[str, Any] | None, splits: BulkSplitBundle, condition_name: str | None = None
) -> dict[str, Any]:
    """Compare the split used for evaluation with the split recorded in a checkpoint (H3).

    Status: ``match`` (same split), ``different`` (no val/test node was a training node), ``overlap`` (some were),
    ``in_sample`` / ``condition_transfer`` (checkpoint trained on all proteins; same / other condition), ``unverified``
    (no split record)."""
    current = split_record(splits)
    if metadata and isinstance(metadata.get("split"), dict) and metadata["split"].get("scheme") == "all_nodes":
        return _all_nodes_split_check(metadata, current, condition_name)
    if not metadata or "split" not in metadata:
        return {
            "status": "unverified",
            "note": (
                "the checkpoint has no split record, so the code cannot verify that the val/test nodes of this split "
                "were held out when it was trained; the reported val/test metrics are held-out estimates only if the "
                "checkpoint was trained on this split."
            ),
            "evaluation_split_sha256": current["sha256"],
        }
    recorded = metadata["split"]
    trained_on = set(recorded.get("train_idx", []))
    leaked = {name: int(len(trained_on.intersection(current[f"{name}_idx"]))) for name in ("val", "test")}
    status = "match" if recorded.get("sha256") == current["sha256"] else ("overlap" if any(leaked.values()) else "different")
    report = {
        "status": status,
        "checkpoint_split_sha256": recorded.get("sha256"),
        "evaluation_split_sha256": current["sha256"],
        "val_nodes_in_checkpoint_training": leaked["val"],
        "test_nodes_in_checkpoint_training": leaked["test"],
    }
    if status == "overlap":
        warnings.warn(
            f"{leaked['test']} test and {leaked['val']} validation nodes of this split were training nodes of the "
            "checkpoint; their metrics are not held-out estimates.",
            RuntimeWarning,
            stacklevel=2,
        )
    return report


def custom_input_overrides(
    species: str,
    task: str,
    data_root: str | Path | None = None,
    model_root: str | Path | None = None,
    reference_csv: str | Path | None = None,
    sequence_npy: str | Path | None = None,
    ppi_csv: str | Path | None = None,
    pause_csv: str | Path | None = None,
) -> list[str]:
    """Names of the input files that differ from the species defaults (after ``data_root`` relocation)."""
    base = with_bulk_input_paths(get_bulk_task_config(task=task, species=species), data_root=data_root, model_root=model_root)
    custom: list[str] = []
    for name, value, default in (
        ("reference_csv", reference_csv, base.reference_csv),
        ("sequence_npy", sequence_npy, base.sequence_npy),
        ("ppi_csv", ppi_csv, base.ppi_csv),
        ("pause_csv", pause_csv, base.pause_csv),
    ):
        if value is None:
            continue
        if default is None or Path(value).expanduser().resolve() != Path(default).expanduser().resolve():
            custom.append(name)
    return custom


def require_checkpoint_for_custom_inputs(custom: list[str], species: str, task: str) -> None:
    if custom:
        raise ValueError(
            f"Custom input file(s) {', '.join(custom)} were given without --train or an explicit checkpoint. The bundled "
            f"{species} {task}-protein checkpoint was trained on the RECIPE data and would be applied to your data "
            "unchanged. Pass --train to train on your data, or --checkpoint-path (Module C: --bulk-checkpoint-path) "
            "to use a model trained on these inputs. If the files are the RECIPE data in another folder, pass that "
            "folder with --data-root instead."
        )


def make_bulk_model(data, device: torch.device) -> RBULK:
    return RBULK(sequence_dim=int(data.seq.shape[1])).to(device)


def save_bulk_outputs(
    output_dir: Path,
    bulk_df: pd.DataFrame,
    predictions: torch.Tensor,
    embeddings: torch.Tensor,
    splits: BulkSplitBundle,
    summary: dict[str, Any],
    checkpoint_path: Path | None = None,
    target_scaled: torch.Tensor | None = None,
) -> dict[str, str]:
    """Write predictions.csv, embeddings.npy and metrics.json.

    predictions.csv has the prediction and the target in both spaces: ``prediction`` / ``target_scaled`` in the
    model space (log2(value / median + 1) by default; all metrics are computed there) and ``prediction_original`` /
    ``target`` in the units of the target column.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_vector = predictions.view(-1).numpy()
    target_vector = bulk_df[summary["target_col"]].to_numpy(dtype=np.float32)
    y_scaling = summary.get("scaling", {}).get("y", {})
    prediction_original = inverse_scale_values(pred_vector, y_scaling).astype(np.float32) if y_scaling else None
    target_scaled_vector = target_scaled.view(-1).cpu().numpy() if target_scaled is not None else None
    transcript_ids = (
        bulk_df["transcript_id"].astype(str).tolist()
        if "transcript_id" in bulk_df.columns
        else [str(idx) for idx in range(len(bulk_df))]
    )

    split_labels = np.full(len(bulk_df), "unlabeled", dtype=object)
    split_labels[splits.train_idx.numpy()] = "train"
    split_labels[splits.val_idx.numpy()] = "val"
    split_labels[splits.test_idx.numpy()] = "test"

    columns: dict[str, Any] = {"transcript_id": transcript_ids, "prediction": pred_vector}
    if target_scaled_vector is not None:
        columns["target_scaled"] = target_scaled_vector
    if prediction_original is not None:
        columns["prediction_original"] = prediction_original
    columns.update({"target": target_vector, "split": split_labels, "is_labeled": split_labels != "unlabeled"})
    prediction_df = pd.DataFrame(columns)
    prediction_csv = output_dir / "predictions.csv"
    embedding_npy = output_dir / "embeddings.npy"
    metrics_json = output_dir / "metrics.json"

    prediction_df.to_csv(prediction_csv, index=False)
    np.save(embedding_npy, embeddings.numpy())

    summary_payload = summary.copy()
    if checkpoint_path is not None:
        summary_payload["checkpoint"] = str(checkpoint_path)
    save_json(metrics_json, summary_payload)
    return {
        "prediction_csv": str(prediction_csv),
        "embedding_npy": str(embedding_npy),
        "metrics_json": str(metrics_json),
    }


def run_bulk_module(
    species: str,
    task: str,
    condition_name: str,
    output_dir: str | Path,
    seed: int = 12,
    device_name: str | None = None,
    train: bool = False,
    checkpoint_path: str | Path | None = None,
    learning_rate: float = 7e-2,
    max_epochs: int = 3000,
    patience: int = 200,
    log_every: int = 50,
    scale_method: str = "log_median",
    data_root: str | Path | None = None,
    model_root: str | Path | None = None,
    reference_csv: str | Path | None = None,
    sequence_npy: str | Path | None = None,
    ppi_csv: str | Path | None = None,
    pause_csv: str | Path | None = None,
    split_csv: str | Path | None = None,
    expression_col: str | None = None,
    target_col: str | None = None,
    pause_col: str | None = None,
    use_pause: bool = True,
    target_median_from_train: bool = False,
    allow_full_pickle: bool = False,
) -> dict[str, Any]:
    """Modules A/B. ``target_median_from_train`` (opt-in, default False) computes the median of the target
    scaling log2(y / median + 1) over the training nodes only; by default it is the median over all rows of the
    reference table, which includes the test rows (a single scalar, so a minor leak; the bundled checkpoints use the
    default). ``allow_full_pickle`` permits unpickling a non-bundled checkpoint that stores a whole Python object."""
    set_seed(seed)
    device = resolve_device(device_name)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config, bulk_df, data, scaling_summary = build_bulk_graph_for_task(
        species=species,
        task=task,
        condition_name=condition_name,
        scale_method=scale_method,
        data_root=data_root,
        model_root=model_root,
        reference_csv=reference_csv,
        sequence_npy=sequence_npy,
        ppi_csv=ppi_csv,
        pause_csv=pause_csv,
        expression_col=expression_col,
        target_col=target_col,
        pause_col=pause_col,
        use_pause=use_pause,
    )
    split_csv_path = Path(split_csv).expanduser().resolve() if split_csv else None
    splits = (
        load_labeled_splits_from_csv(
            split_csv_path,
            node_count=int(data.num_nodes),
            transcript_ids=bulk_df["transcript_id"].astype(str).tolist() if "transcript_id" in bulk_df.columns else None,
            target_values=bulk_df[scaling_summary["target_col"]].to_numpy(dtype=np.float64),
        )
        if split_csv_path
        else build_labeled_splits(data.y, seed=seed)
    )
    if target_median_from_train:
        data.y, scaling_summary["y"] = rescale_target_with_train_median(
            bulk_df[scaling_summary["target_col"]].to_numpy(dtype=np.float64),
            splits.train_idx.cpu().numpy(),
            scale_method=scale_method,
        )
    default_exists = config.default_checkpoint is not None and Path(config.default_checkpoint).exists()
    if not train and checkpoint_path is None and default_exists:
        require_checkpoint_for_custom_inputs(
            custom_input_overrides(
                species, task, data_root, model_root, reference_csv, sequence_npy, ppi_csv, pause_csv
            ),
            species,
            task,
        )
    model = make_bulk_model(data, device=device)
    target_scaled = data.y.detach().cpu().clone()
    data = data.to(device)

    checkpoint = Path(checkpoint_path) if checkpoint_path else config.default_checkpoint
    training_summary: dict[str, Any] = {"loaded_checkpoint": None}

    if train or checkpoint is None or not checkpoint.exists():
        model, training_summary = train_single_graph_bulk(
            model=model,
            data=data,
            train_idx=splits.train_idx.to(device),
            val_idx=splits.val_idx.to(device),
            test_idx=splits.test_idx.to(device),
            lr=learning_rate,
            max_epochs=max_epochs,
            patience=patience,
            log_every=log_every,
        )
        checkpoint = output_dir / "model.pth"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "recipe_metadata": {
                    "species": species,
                    "task": task,
                    "condition": condition_name.upper(),
                    "seed": int(seed),
                    "expression_col": scaling_summary["expression_col"],
                    "target_col": scaling_summary["target_col"],
                    "pause_col": scaling_summary["pause_col"],
                    "split": split_record(splits),
                },
            },
            checkpoint,
        )
        training_summary["trained_checkpoint"] = str(checkpoint)
    else:
        model = load_model_state(model, checkpoint, device=device, allow_full_pickle=allow_full_pickle)
        load_report = getattr(model, "_recipe_load_report", None) or {}
        training_summary["loaded_checkpoint"] = str(checkpoint)
        training_summary["checkpoint_load"] = {k: v for k, v in load_report.items() if k != "recipe_metadata"}
        training_summary["split_check"] = check_checkpoint_split(
            load_report.get("recipe_metadata"), splits, condition_name=condition_name
        )

    predictions, embeddings = predict_bulk_outputs(model, data)
    train_metrics = evaluate_graph_regression(model, data, splits.train_idx.to(device))
    val_metrics = evaluate_graph_regression(model, data, splits.val_idx.to(device))
    test_metrics = evaluate_graph_regression(model, data, splits.test_idx.to(device))

    summary = {
        "species": species,
        "task": task,
        "condition": condition_name.upper(),
        "seed": seed,
        "device": str(device),
        "expression_col": scaling_summary["expression_col"],
        "target_col": scaling_summary["target_col"],
        "pause_col": scaling_summary["pause_col"],
        "node_count": int(data.num_nodes),
        "labeled_node_count": int(len(splits.train_idx) + len(splits.val_idx) + len(splits.test_idx)),
        "unlabeled_node_count": int(len(splits.pool_idx)),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "scaling": scaling_summary,
        "training": training_summary,
        "inputs": {
            "reference_csv": str(config.reference_csv),
            "sequence_npy": str(config.sequence_npy),
            "ppi_csv": str(config.ppi_csv),
            "pause_csv": str(config.pause_csv) if config.pause_csv else None,
            "split_csv": str(split_csv_path) if split_csv_path else None,
        },
    }
    output_files = save_bulk_outputs(
        output_dir=output_dir,
        bulk_df=bulk_df,
        predictions=predictions,
        embeddings=embeddings,
        splits=splits,
        summary=summary,
        checkpoint_path=checkpoint,
        target_scaled=target_scaled,
    )
    summary["outputs"] = output_files
    return summary
