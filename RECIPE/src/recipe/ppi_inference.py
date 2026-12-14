"""Module C: PPI edge classifier and network refinement.

Revised procedure (revised manuscript, Figure 5 and Supplementary Fig. S13b):

* a protein pair (i, j) is encoded by the sum of the two node embeddings, h_i + h_j (additive pair encoding), so the
  classifier score does not depend on the order of the two proteins; the score of a pair is reported as
  s(i, j) = [C(h_i, h_j) + C(h_j, h_i)] / 2, which for the additive encoding equals either order;
* training positives are the pairs of the input network in both orders; training negatives are drawn uniformly from
  the pairs that are not in the input network (never a known interaction) and are redrawn for every batch;
* a fraction of the input pairs (default 10%) is held out from training and used, with a fixed set of negatives,
  for early stopping and for the reported held-out AUROC / AUPRC;
* the refined network adds every pair outside the input network with s > 0.97 and removes every input pair with
  s < 0.2 (`docs/parameter_selection.md`).

First-release classifiers (concatenated embeddings, order dependent) can still be loaded; their scores are
symmetrised as above.
"""

from __future__ import annotations

import pickle
import warnings
from copy import deepcopy
from pathlib import Path
import __main__
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from .bulk_data import load_ppi_graph
from .utils import full_pickle_allowed, full_pickle_refused_message

PAIR_ENCODINGS = ("add", "concat")
DEFAULT_PAIR_ENCODING = "add"
DEFAULT_ADD_THRESHOLD = 0.97
DEFAULT_REMOVE_THRESHOLD = 0.2
CHECKPOINT_FORMAT = "recipe_edge_classifier"
CHECKPOINT_VERSION = 2


class EdgeMLP(nn.Module):
    """Pair classifier: pair encoding -> Linear(d, hidden) -> ReLU -> Linear(hidden, 1).

    The forward pass returns logits (or probabilities when ``outputs_probabilities`` is set, used only for
    first-release checkpoints). Layer names match the first-release classifier, so its weights load unchanged.
    """

    def __init__(
        self,
        embedding_dim: int = 32,
        hidden_dim: int = 32,
        pair_encoding: str = DEFAULT_PAIR_ENCODING,
        outputs_probabilities: bool = False,
    ) -> None:
        super().__init__()
        if pair_encoding not in PAIR_ENCODINGS:
            raise ValueError(f"pair_encoding must be one of {PAIR_ENCODINGS}, got {pair_encoding!r}.")
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.pair_encoding = pair_encoding
        self.outputs_probabilities = bool(outputs_probabilities)
        input_dim = self.embedding_dim if pair_encoding == "add" else 2 * self.embedding_dim
        layers: list[nn.Module] = [nn.Linear(input_dim, self.hidden_dim), nn.ReLU(), nn.Linear(self.hidden_dim, 1)]
        if self.outputs_probabilities:
            layers.append(nn.Sigmoid())
        self.mlp = nn.Sequential(*layers)

    def encode(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        if self.pair_encoding == "add":
            return x1 + x2
        return torch.cat((x1, x2), dim=-1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.encode(x1, x2)).view(-1)


class LegacyProbabilityMLP(nn.Module):
    """Compatibility class for first-release PPI checkpoints saved as notebook-local ``MLP`` objects."""

    outputs_probabilities = True
    pair_encoding = "concat"

    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x = torch.cat((x1, x2), dim=-1)
        return self.mlp(x).view(-1)


# ----------------------------------------------------------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------------------------------------------------------


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor] | None:
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
        if all(isinstance(key, str) for key in checkpoint):
            tensor_values = [value for value in checkpoint.values() if torch.is_tensor(value)]
            if tensor_values:
                return checkpoint
    return None


def _checkpoint_loader_with_legacy_mlp(
    path: Path, map_location: torch.device | str, allow_full_pickle: bool = False
) -> Any:
    """Load a checkpoint: plain tensors first (``weights_only=True``), then a pickled first-release model.

    The fallback unpickles a full model object, which can run arbitrary code. It is used automatically only for the
    checkpoints bundled with RECIPE (inside the models directory); any other file needs ``allow_full_pickle=True``
    (``--allow-full-pickle``). A warning is emitted whenever the fallback is used.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, AttributeError) as error:
        if not full_pickle_allowed(path, allow_full_pickle):
            raise pickle.UnpicklingError(full_pickle_refused_message(path)) from error
    warnings.warn(
        f"{path} is not a plain state dict; unpickling it as a full first-release model object. Only load trusted files.",
        RuntimeWarning,
        stacklevel=3,
    )

    had_mlp = hasattr(__main__, "MLP")
    previous_mlp = getattr(__main__, "MLP", None)
    setattr(__main__, "MLP", LegacyProbabilityMLP)
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    finally:
        if had_mlp:
            setattr(__main__, "MLP", previous_mlp)
        else:
            delattr(__main__, "MLP")


def save_edge_classifier(model: EdgeMLP, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
    """Save a classifier as a plain dictionary of tensors and settings (loadable with ``weights_only=True``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "pair_encoding": model.pair_encoding,
        "embedding_dim": int(model.embedding_dim),
        "hidden_dim": int(model.hidden_dim),
        "outputs_probabilities": bool(model.outputs_probabilities),
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "metadata": metadata or {},
    }
    torch.save(payload, path)
    return path


def load_edge_classifier_checkpoint(
    checkpoint_path: str | Path,
    embedding_dim: int,
    device: torch.device,
    allow_full_pickle: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Edge-classifier checkpoint not found: {path}")

    checkpoint = _checkpoint_loader_with_legacy_mlp(path, map_location=device, allow_full_pickle=allow_full_pickle)
    if isinstance(checkpoint, nn.Module):
        model = checkpoint.to(device)
        model.eval()
        info = {
            "checkpoint": str(path),
            "checkpoint_format": "full_model",
            "model_class": model.__class__.__name__,
            "pair_encoding": pair_encoding_of(model),
            "outputs_probabilities": bool(edge_model_outputs_probabilities(model)),
        }
        _warn_if_order_dependent(info, path)
        return model, info

    if isinstance(checkpoint, dict) and checkpoint.get("format") == CHECKPOINT_FORMAT:
        if int(checkpoint["embedding_dim"]) != int(embedding_dim):
            raise ValueError(
                f"Edge classifier {path} expects {checkpoint['embedding_dim']}-d node embeddings, "
                f"but the bulk model gives {embedding_dim}-d embeddings."
            )
        model = EdgeMLP(
            embedding_dim=int(checkpoint["embedding_dim"]),
            hidden_dim=int(checkpoint["hidden_dim"]),
            pair_encoding=str(checkpoint["pair_encoding"]),
            outputs_probabilities=bool(checkpoint.get("outputs_probabilities", False)),
        ).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        info = {
            "checkpoint": str(path),
            "checkpoint_format": f"{CHECKPOINT_FORMAT}_v{checkpoint.get('version')}",
            "model_class": model.__class__.__name__,
            "pair_encoding": model.pair_encoding,
            "outputs_probabilities": model.outputs_probabilities,
            "metadata": checkpoint.get("metadata", {}),
        }
        _warn_if_order_dependent(info, path)
        return model, info

    state_dict = _extract_state_dict(checkpoint)
    if state_dict is None:
        raise TypeError(f"Unsupported edge-classifier checkpoint format: {path}")

    # Plain state dict: infer the pair encoding and output layer from the weight shapes.
    first_weight = state_dict.get("mlp.0.weight")
    if first_weight is None:
        raise KeyError(f"Edge-classifier state dict has no 'mlp.0.weight': {path}")
    input_dim = int(first_weight.shape[1])
    if input_dim == embedding_dim:
        pair_encoding = "add"
    elif input_dim == 2 * embedding_dim:
        pair_encoding = "concat"
    else:
        raise ValueError(
            f"Edge classifier {path} has input width {input_dim}, which fits neither {embedding_dim}-d (add) nor "
            f"{2 * embedding_dim}-d (concat) node embeddings."
        )
    model = EdgeMLP(embedding_dim=embedding_dim, hidden_dim=int(first_weight.shape[0]), pair_encoding=pair_encoding).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    info = {
        "checkpoint": str(path),
        "checkpoint_format": "state_dict",
        "model_class": model.__class__.__name__,
        "pair_encoding": pair_encoding,
        "outputs_probabilities": False,
    }
    _warn_if_order_dependent(info, path)
    return model, info


def _warn_if_order_dependent(info: dict[str, Any], path: Path) -> None:
    if info.get("pair_encoding") != "add":
        info["note"] = (
            "first-release classifier with concatenated (order-dependent) pair encoding; scores are symmetrised as "
            "[C(h_i, h_j) + C(h_j, h_i)] / 2. Retrain with --train-edge-classifier for the revised additive classifier."
        )
        warnings.warn(f"{path}: {info['note']}", RuntimeWarning, stacklevel=3)


def pair_encoding_of(model: nn.Module) -> str:
    return str(getattr(model, "pair_encoding", "concat"))


def edge_model_outputs_probabilities(model: nn.Module) -> bool:
    if bool(getattr(model, "outputs_probabilities", False)):
        return True
    mlp = getattr(model, "mlp", None)
    if isinstance(mlp, nn.Sequential) and len(mlp) > 0 and isinstance(mlp[-1], nn.Sigmoid):
        return True
    return False


def _probabilities(model: nn.Module, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    output = model(x1, x2)
    if edge_model_outputs_probabilities(model):
        return output.float()
    return torch.sigmoid(output).float()


def edge_probabilities(model: nn.Module, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Symmetric pair score s(i, j) = [C(h_i, h_j) + C(h_j, h_i)] / 2 (a single pass for the additive encoding)."""
    if pair_encoding_of(model) == "add":
        return _probabilities(model, x1, x2)
    return 0.5 * (_probabilities(model, x1, x2) + _probabilities(model, x2, x1))


# ----------------------------------------------------------------------------------------------------------------------
# Edge sets and negative sampling
# ----------------------------------------------------------------------------------------------------------------------


def unique_undirected_edge_index(
    edge_index: torch.Tensor,
    remove_self_loops: bool = True,
) -> torch.Tensor:
    if edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)

    src = edge_index[0].cpu().long()
    dst = edge_index[1].cpu().long()
    if remove_self_loops:
        keep_mask = src != dst
        src = src[keep_mask]
        dst = dst[keep_mask]

    undirected_pairs = torch.stack((torch.minimum(src, dst), torch.maximum(src, dst)), dim=1)
    if undirected_pairs.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)

    unique_pairs = torch.unique(undirected_pairs, dim=0)
    return unique_pairs.t().contiguous()


def pair_codes(edge_index: torch.Tensor | np.ndarray, num_nodes: int) -> np.ndarray:
    """Integer code min(i, j) * n + max(i, j) of each unordered pair."""
    pairs = edge_index.cpu().numpy() if torch.is_tensor(edge_index) else np.asarray(edge_index)
    if pairs.size == 0:
        return np.empty(0, dtype=np.int64)
    src = pairs[0].astype(np.int64)
    dst = pairs[1].astype(np.int64)
    return np.minimum(src, dst) * int(num_nodes) + np.maximum(src, dst)


def _in_sorted(codes: np.ndarray, sorted_codes: np.ndarray) -> np.ndarray:
    if sorted_codes.size == 0:
        return np.zeros(codes.shape, dtype=bool)
    position = np.minimum(np.searchsorted(sorted_codes, codes), sorted_codes.size - 1)
    return sorted_codes[position] == codes


def draw_negative_pairs(
    count: int,
    num_nodes: int,
    known_codes: np.ndarray,
    rng: np.random.Generator,
    unique: bool = False,
) -> np.ndarray:
    """Draw ``count`` pairs (i < j) uniformly from the pairs that are not known interactions.

    ``known_codes`` must be sorted (see :func:`pair_codes`). Self pairs are never drawn. With ``unique=True`` the
    pairs are distinct; otherwise they are independent draws.
    """
    count = int(count)
    if count <= 0:
        return np.empty((0, 2), dtype=np.int64)
    total = num_nodes * (num_nodes - 1) // 2
    # Counting the distinct known pairs is O(E); skip it in the per-batch training draws (unique=False), where it is
    # only needed when the known pairs could cover every pair.
    if unique or known_codes.size >= total:
        distinct = int(known_codes.size and 1 + np.count_nonzero(known_codes[1:] != known_codes[:-1]))
        available = total - distinct
        if available <= 0 or (unique and available < count):
            raise ValueError(
                f"Cannot draw {count} negative pairs: only {max(available, 0)} non-interacting pairs among "
                f"{num_nodes} nodes."
            )

    collected = np.empty((0, 2), dtype=np.int64)
    collected_codes = np.empty(0, dtype=np.int64)
    for _ in range(1000):
        need = count - len(collected)
        if need <= 0:
            break
        draw = rng.integers(0, num_nodes, size=(2 * need + 16, 2), dtype=np.int64)
        a = draw.min(axis=1)
        b = draw.max(axis=1)
        codes = a * num_nodes + b
        keep = (a != b) & ~_in_sorted(codes, known_codes)
        pairs = np.stack((a[keep], b[keep]), axis=1)
        codes = codes[keep]
        if unique:
            _, first = np.unique(codes, return_index=True)
            first = np.sort(first)  # keep the random draw order
            pairs, codes = pairs[first], codes[first]
            keep_new = ~np.isin(codes, collected_codes)
            pairs, codes = pairs[keep_new], codes[keep_new]
            collected_codes = np.concatenate((collected_codes, codes))
        collected = np.concatenate((collected, pairs), axis=0)
    if len(collected) < count:
        raise RuntimeError(f"Could not draw {count} negative pairs after 1000 rounds.")
    return collected[:count]


def sample_negative_edges(
    positive_edge_index: torch.Tensor,
    num_nodes: int,
    num_neg_samples: int,
    seed: int | None = None,
) -> torch.Tensor:
    """Distinct negative pairs (i < j) drawn uniformly from the non-interacting pairs, as a [2, k] tensor."""
    known = np.sort(pair_codes(positive_edge_index, num_nodes))
    pairs = draw_negative_pairs(num_neg_samples, num_nodes, known, np.random.default_rng(seed), unique=True)
    return torch.as_tensor(pairs.T.copy(), dtype=torch.long)


# ----------------------------------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------------------------------


def _split_positive_pairs(
    positive_pairs: np.ndarray, val_fraction: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1).")
    order = rng.permutation(len(positive_pairs))
    n_val = int(round(val_fraction * len(positive_pairs)))
    if val_fraction > 0 and n_val == 0 and len(positive_pairs) > 1:
        n_val = 1
    return positive_pairs[order[n_val:]], positive_pairs[order[:n_val]]


def _ranking_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    if labels.size == 0 or labels.min() == labels.max():
        return {"auroc": float("nan"), "auprc": float("nan"), "auprc_random": float(labels.mean()) if labels.size else float("nan")}
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "auprc_random": float(labels.mean()),
    }


def _labelled_scores(
    model: nn.Module, embeddings: torch.Tensor, positives: np.ndarray, negatives: np.ndarray, device: torch.device
) -> tuple[float, np.ndarray, np.ndarray]:
    """Binary cross-entropy, labels and symmetric scores on fixed positive and negative pairs."""
    pairs = np.concatenate((positives, negatives), axis=0)
    labels = np.concatenate((np.ones(len(positives)), np.zeros(len(negatives)))).astype(np.float32)
    index = torch.as_tensor(pairs.T.copy(), dtype=torch.long)
    model.eval()
    with torch.no_grad():
        scores = score_edge_index(model, embeddings, index, device=device).numpy()
    clipped = np.clip(scores, 1e-7, 1 - 1e-7)
    loss = float(-np.mean(labels * np.log(clipped) + (1 - labels) * np.log(1 - clipped)))
    return loss, labels, scores


def _fit_edge_mlp(
    embeddings: torch.Tensor,
    train_pairs: np.ndarray,
    val_pairs: np.ndarray,
    val_negatives: np.ndarray,
    forbidden_codes: np.ndarray,
    device: torch.device,
    rng: np.random.Generator,
    lr: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    negative_ratio: float,
    log_every: int,
    pair_encoding: str,
    seed: int,
    log_prefix: str = "Edge classifier",
) -> tuple[EdgeMLP, dict[str, Any]]:
    """Train on ``train_pairs`` (both orders) against negatives redrawn every batch from the pairs not in
    ``forbidden_codes`` (sorted); early stopping on the validation loss of ``val_pairs`` / ``val_negatives``."""
    num_nodes = int(embeddings.size(0))
    train_both = np.concatenate((train_pairs, train_pairs[:, ::-1]), axis=0)
    torch.manual_seed(seed)
    model = EdgeMLP(embedding_dim=int(embeddings.size(1)), pair_encoding=pair_encoding).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_state = deepcopy(model.state_dict())
    best_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0
    history: list[dict[str, float]] = []
    use_validation = len(val_pairs) > 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_loss = 0.0
        sample_count = 0
        order = rng.permutation(len(train_both))
        for start in range(0, len(order), batch_size):
            pos = train_both[order[start : start + batch_size]]
            neg = draw_negative_pairs(int(round(len(pos) * negative_ratio)), num_nodes, forbidden_codes, rng)
            pairs = torch.as_tensor(np.concatenate((pos, neg), axis=0), dtype=torch.long, device=device)
            labels = torch.cat((torch.ones(len(pos), device=device), torch.zeros(len(neg), device=device)))
            optimizer.zero_grad()
            logits = model(embeddings[pairs[:, 0]], embeddings[pairs[:, 1]])
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * int(labels.numel())
            sample_count += int(labels.numel())

        record = {"epoch": float(epoch), "train_loss": epoch_loss / max(sample_count, 1)}
        if use_validation:
            record["val_loss"] = _labelled_scores(model, embeddings, val_pairs, val_negatives, device)[0]
            improved = record["val_loss"] < best_val_loss
        else:
            improved = True
        history.append(record)
        if log_every > 0 and (epoch == 1 or epoch % log_every == 0):
            extra = f", val loss {record['val_loss']:.4f}" if use_validation else ""
            print(f"{log_prefix} epoch {epoch:03d}: train loss {record['train_loss']:.4f}{extra}", flush=True)

        if improved:
            best_val_loss = record.get("val_loss", float("nan"))
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": int(best_epoch), "best_val_loss": best_val_loss, "history": history}


def _forbidden_codes(*code_arrays: np.ndarray) -> np.ndarray:
    return np.unique(np.concatenate([np.asarray(codes, dtype=np.int64) for codes in code_arrays]))


def train_edge_classifier(
    node_embeddings: torch.Tensor,
    positive_edge_index: torch.Tensor,
    device: torch.device,
    lr: float = 1e-3,
    batch_size: int = 8192,
    max_epochs: int = 30,
    patience: int = 5,
    negative_ratio: float = 1.0,
    log_every: int = 1,
    pair_encoding: str = DEFAULT_PAIR_ENCODING,
    val_fraction: float = 0.1,
    seed: int = 12,
) -> tuple[EdgeMLP, dict[str, Any]]:
    """Train the deployed pair classifier on the input network.

    ``val_fraction`` of the input pairs is held out from classifier training; together with ``negative_ratio`` times
    as many fixed negatives it picks the epoch (validation loss). The AUROC / AUPRC on these pairs is reported as
    ``early_stopping_metrics``: it is optimistic, because the pairs also chose the epoch and stay in the graph from
    which the node embeddings are computed. Use :func:`heldout_edge_evaluation` for a held-out estimate. With
    ``val_fraction=0`` the model trains for ``max_epochs`` epochs on every pair. Training negatives are redrawn for
    every batch and are never a known pair or one of the fixed validation negatives.
    """
    rng = np.random.default_rng(seed)
    num_nodes = int(node_embeddings.size(0))
    positives = unique_undirected_edge_index(positive_edge_index, remove_self_loops=True).t().numpy()
    if len(positives) == 0:
        raise ValueError("The input network has no edges; the edge classifier cannot be trained.")
    known_codes = np.sort(pair_codes(positives.T, num_nodes))
    train_pairs, val_pairs = _split_positive_pairs(positives, val_fraction, rng)
    val_negatives = draw_negative_pairs(
        int(round(len(val_pairs) * negative_ratio)), num_nodes, known_codes, rng, unique=True
    ) if len(val_pairs) else np.empty((0, 2), dtype=np.int64)
    forbidden = _forbidden_codes(known_codes, pair_codes(val_negatives.T, num_nodes))

    embeddings = node_embeddings.detach().float().to(device)
    model, fit = _fit_edge_mlp(
        embeddings, train_pairs, val_pairs, val_negatives, forbidden, device, rng, lr, batch_size, max_epochs,
        patience, negative_ratio, log_every, pair_encoding, seed,
    )
    summary: dict[str, Any] = {
        "pair_encoding": pair_encoding,
        "seed": int(seed),
        "learning_rate": float(lr),
        "batch_size": int(batch_size),
        "max_epochs": int(max_epochs),
        "patience": int(patience),
        "negative_ratio": float(negative_ratio),
        "negatives": "uniform over non-interacting pairs, redrawn every batch; never a known pair or a fixed validation negative",
        "val_fraction": float(val_fraction),
        "positive_pairs": int(len(positives)),
        "train_positive_pairs": int(len(train_pairs)),
        "val_positive_pairs": int(len(val_pairs)),
        "val_negative_pairs": int(len(val_negatives)),
        **fit,
    }
    if len(val_pairs):
        _, labels, scores = _labelled_scores(model, embeddings, val_pairs, val_negatives, device)
        summary["early_stopping_metrics"] = _ranking_metrics(labels, scores)
        summary["early_stopping_metrics_note"] = (
            "optimistic: these pairs chose the epoch and are in the graph used for the node embeddings; see "
            "heldout_evaluation for a held-out estimate"
        )
    # unordered pairs held out from training, for the known-edge score table
    summary["_val_pairs"] = val_pairs
    return model, summary


def split_edges_for_evaluation(
    positive_edge_index: torch.Tensor,
    num_nodes: int,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    negative_ratio: float = 1.0,
    seed: int = 12,
) -> dict[str, np.ndarray]:
    """Split the input pairs into train / early-stopping (val) / test pairs, with disjoint fixed negatives for val and
    test. The val and test pairs are to be removed from the graph before the node embeddings are computed."""
    if not (0.0 < val_fraction and 0.0 < test_fraction and val_fraction + test_fraction < 1.0):
        raise ValueError("val_fraction and test_fraction must be positive and sum to less than 1.")
    rng = np.random.default_rng(seed + 1_000_003)
    positives = unique_undirected_edge_index(positive_edge_index, remove_self_loops=True).t().numpy()
    if len(positives) < 3:
        raise ValueError("The input network has too few edges for a held-out evaluation.")
    known_codes = np.sort(pair_codes(positives.T, num_nodes))
    order = rng.permutation(len(positives))
    n_test = max(1, int(round(test_fraction * len(positives))))
    n_val = max(1, int(round(val_fraction * len(positives))))
    test_pairs = positives[order[:n_test]]
    val_pairs = positives[order[n_test : n_test + n_val]]
    train_pairs = positives[order[n_test + n_val :]]
    negatives = draw_negative_pairs(
        int(round(n_test * negative_ratio)) + int(round(n_val * negative_ratio)), num_nodes, known_codes, rng, unique=True
    )
    n_test_neg = int(round(n_test * negative_ratio))
    return {
        "known_codes": known_codes,
        "train_pairs": train_pairs,
        "val_pairs": val_pairs,
        "test_pairs": test_pairs,
        "val_negatives": negatives[n_test_neg:],
        "test_negatives": negatives[:n_test_neg],
    }


def remove_pairs_from_graph(edge_index: torch.Tensor, pairs: np.ndarray, num_nodes: int) -> torch.Tensor:
    """Drop both orientations of the given unordered pairs from a graph's ``edge_index`` (self loops are kept)."""
    if len(pairs) == 0 or edge_index.numel() == 0:
        return edge_index
    removed = np.sort(pair_codes(np.asarray(pairs).T, num_nodes))
    keep = ~_in_sorted(pair_codes(edge_index, num_nodes), removed)
    return edge_index[:, torch.as_tensor(np.flatnonzero(keep), dtype=torch.long, device=edge_index.device)]


def _degree_product_scores(graph_edge_index: torch.Tensor, pairs: np.ndarray, num_nodes: int) -> np.ndarray:
    undirected = unique_undirected_edge_index(graph_edge_index.cpu(), remove_self_loops=True).numpy()
    degree = np.bincount(undirected.ravel(), minlength=num_nodes).astype(np.float64)
    return np.log1p(degree[pairs[:, 0]]) + np.log1p(degree[pairs[:, 1]])


def heldout_edge_evaluation(
    node_embeddings: torch.Tensor,
    split: dict[str, np.ndarray],
    train_graph_edge_index: torch.Tensor,
    device: torch.device,
    lr: float = 1e-3,
    batch_size: int = 8192,
    max_epochs: int = 30,
    patience: int = 5,
    negative_ratio: float = 1.0,
    log_every: int = 1,
    pair_encoding: str = DEFAULT_PAIR_ENCODING,
    seed: int = 12,
) -> dict[str, Any]:
    """Held-out AUROC / AUPRC of the pair classifier (M1).

    ``node_embeddings`` must be computed on ``train_graph_edge_index``, the input graph without the val and test pairs
    of ``split`` (see :func:`split_edges_for_evaluation` and :func:`remove_pairs_from_graph`). A classifier is trained on
    the train pairs, stops early on the val pairs and is scored once on the test pairs. Training negatives never
    include a known pair or a fixed val / test negative. A degree-product baseline (log(1 + d_i) + log(1 + d_j), degrees
    in the training graph) is scored on the same test pairs.
    """
    num_nodes = int(node_embeddings.size(0))
    rng = np.random.default_rng(seed + 2_000_003)
    forbidden = _forbidden_codes(
        split["known_codes"], pair_codes(split["val_negatives"].T, num_nodes), pair_codes(split["test_negatives"].T, num_nodes)
    )
    embeddings = node_embeddings.detach().float().to(device)
    model, fit = _fit_edge_mlp(
        embeddings, split["train_pairs"], split["val_pairs"], split["val_negatives"], forbidden, device, rng, lr,
        batch_size, max_epochs, patience, negative_ratio, log_every, pair_encoding, seed, log_prefix="Held-out evaluation",
    )
    _, labels, scores = _labelled_scores(model, embeddings, split["test_pairs"], split["test_negatives"], device)
    test_pairs_all = np.concatenate((split["test_pairs"], split["test_negatives"]), axis=0)
    baseline = _degree_product_scores(train_graph_edge_index, test_pairs_all, num_nodes)
    _, val_labels, val_scores = _labelled_scores(model, embeddings, split["val_pairs"], split["val_negatives"], device)
    return {
        "protocol": (
            "val and test pairs removed from the graph before the node embeddings are computed; classifier trained on "
            "the train pairs, early stopping on the val pairs, metrics on the test pairs; training negatives exclude "
            "the fixed val/test negatives. The bulk model itself was trained on the full graph."
        ),
        "train_positive_pairs": int(len(split["train_pairs"])),
        "val_positive_pairs": int(len(split["val_pairs"])),
        "test_positive_pairs": int(len(split["test_pairs"])),
        "test_negative_pairs": int(len(split["test_negatives"])),
        "best_epoch": fit["best_epoch"],
        "val_metrics": _ranking_metrics(val_labels, val_scores),
        "test_metrics": _ranking_metrics(labels, scores),
        "degree_product_baseline_test_metrics": _ranking_metrics(labels, baseline),
    }


# ----------------------------------------------------------------------------------------------------------------------
# Scoring and refinement
# ----------------------------------------------------------------------------------------------------------------------


def score_edge_index(
    model: nn.Module,
    node_embeddings: torch.Tensor,
    edge_index: torch.Tensor,
    device: torch.device,
    batch_size: int = 262144,
) -> torch.Tensor:
    """Symmetric scores of the pairs in ``edge_index`` ([2, k])."""
    model.eval()
    scores: list[torch.Tensor] = []
    edge_pairs = edge_index.t().contiguous().cpu()
    embeddings = node_embeddings.to(device)

    with torch.no_grad():
        for start in range(0, edge_pairs.size(0), batch_size):
            batch_pairs = edge_pairs[start : start + batch_size].to(device)
            probs = edge_probabilities(model, embeddings[batch_pairs[:, 0]], embeddings[batch_pairs[:, 1]]).cpu()
            scores.append(probs)

    if not scores:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(scores, dim=0)


def iter_all_pair_scores(
    model: nn.Module,
    node_embeddings: torch.Tensor,
    device: torch.device,
    max_pairs_per_block: int = 2_000_000,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Yield (src, dst, score) blocks covering every unordered pair i < j once."""
    num_nodes = int(node_embeddings.size(0))
    embeddings = node_embeddings.to(device)
    model.eval()
    row = 0
    with torch.no_grad():
        while row < num_nodes - 1:
            rows: list[int] = []
            count = 0
            while row < num_nodes - 1 and (not rows or count + (num_nodes - 1 - row) <= max_pairs_per_block):
                rows.append(row)
                count += num_nodes - 1 - row
                row += 1
            src = torch.cat([torch.full((num_nodes - 1 - r,), r, dtype=torch.long) for r in rows])
            dst = torch.cat([torch.arange(r + 1, num_nodes, dtype=torch.long) for r in rows])
            scores = edge_probabilities(model, embeddings[src.to(device)], embeddings[dst.to(device)]).cpu()
            yield src, dst, scores


def infer_candidate_edges(
    model: nn.Module,
    node_embeddings: torch.Tensor,
    device: torch.device,
    threshold: float = DEFAULT_ADD_THRESHOLD,
    batch_size: int = 2_000_000,
    export_score_matrix: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray | None]:
    """All unordered pairs i < j with symmetric score > ``threshold`` (known pairs included; filter them afterwards)."""
    num_nodes = int(node_embeddings.size(0))
    selected_src: list[torch.Tensor] = []
    selected_dst: list[torch.Tensor] = []
    selected_prob: list[torch.Tensor] = []
    score_matrix = np.zeros((num_nodes, num_nodes), dtype=np.float32) if export_score_matrix else None

    for src, dst, probs in iter_all_pair_scores(model, node_embeddings, device, max_pairs_per_block=batch_size):
        if score_matrix is not None:
            score_matrix[src.numpy(), dst.numpy()] = probs.numpy()
            score_matrix[dst.numpy(), src.numpy()] = probs.numpy()
        keep_mask = probs > threshold
        if keep_mask.any():
            selected_src.append(src[keep_mask])
            selected_dst.append(dst[keep_mask])
            selected_prob.append(probs[keep_mask])

    if not selected_src:
        return torch.empty((2, 0), dtype=torch.long), torch.empty(0, dtype=torch.float32), score_matrix

    new_edge_index = torch.stack((torch.cat(selected_src), torch.cat(selected_dst)), dim=0)
    new_edge_probs = torch.cat(selected_prob, dim=0)
    return new_edge_index, new_edge_probs, score_matrix


def removed_edge_mask(known_edge_scores: torch.Tensor, remove_threshold: float = DEFAULT_REMOVE_THRESHOLD) -> torch.Tensor:
    """Input pairs removed from the refined network: symmetric score < ``remove_threshold``."""
    return known_edge_scores < remove_threshold


def save_new_edges_csv(
    path: str | Path,
    edge_index: torch.Tensor,
    edge_probabilities: torch.Tensor | None = None,
    node_ids: list[str] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    node1 = edge_index[0].cpu().numpy() if edge_index.numel() else np.array([], dtype=np.int64)
    node2 = edge_index[1].cpu().numpy() if edge_index.numel() else np.array([], dtype=np.int64)
    payload: dict[str, Any] = {"node1": node1, "node2": node2}
    if node_ids is not None:
        ids = np.asarray(node_ids, dtype=object)
        payload["node1_id"] = ids[node1] if node1.size else np.array([], dtype=object)
        payload["node2_id"] = ids[node2] if node2.size else np.array([], dtype=object)
    if edge_probabilities is not None:
        payload["probability"] = edge_probabilities.cpu().numpy()

    pd.DataFrame(payload).to_csv(path, index=False)


def save_score_matrix(path: str | Path, score_matrix: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        np.savetxt(path, score_matrix, delimiter=",", fmt="%.6f")
        return
    np.save(path, score_matrix)


def load_positive_ppi_edges(ppi_csv_path: str | Path) -> torch.Tensor:
    edge_index, _ = load_ppi_graph(ppi_csv_path, add_loops=False)
    return unique_undirected_edge_index(edge_index, remove_self_loops=True)
