"""RECIPE single-cell Ribo-seq module, revised design (v2).

Pipeline (one gene split shared by every phase; the split never uses test genes for any decision):

* Input: per-cell library-size normalisation of the raw counts, then ``log2(x / m + 1)`` with ``m`` the median, over the genes of the
  bulk reference table, of the control (Rich) pseudo-bulk. This is the scale of the bulk model input (median 1), so the bulk-trained
  encoder sees single cells on the scale it was trained on.
* Phase 0: bulk self-learning model (``run_single_cell_phase0``), unchanged.
* Phase 1 (:func:`finetune_pseudobulk`): fine-tune the phase-0 model on the control pseudo-bulk (full graph, Adam 1e-3, <= 1000
  epochs, early stopping on validation R^2, patience 100), pausing of the control condition.
* Per-cell encoding (:func:`encode_cells`): the fine-tuned model applied to every cell with the pausing of the cell's condition gives
  the node embeddings ``z`` (cells x genes x 32).
* Phase 2 (:func:`train_phase2`): prediction = gene-level base + cell-graph head + lambda * Ribo-seq deviation.
  - gene-level base: ordinary least squares, fitted on the training genes, of the label on three gene features (control pseudo-bulk
    of the input, detection fraction over all cells, mean label of the gene's PPI neighbours among the training genes);
  - cell-graph head: GraphSAGE (mean aggregation) on a cell-cell kNN graph built within each condition on PCA coordinates of the input,
    then an MLP with a linear output (one graph per gene, node features ``z``);
  - Ribo-seq deviation: the cell's input minus the control-cell mean (zero control mean), by default first averaged over the cell
    and its graph neighbours (``deviation_smoothing="knn"``; ``"none"`` uses the cell's own input);
  - loss: mean squared error between the control-cell mean prediction and the bulk label on the training genes; early stopping on
    the validation-gene R^2 (patience 50, <= 391 epochs); a run with negative validation R^2 or a constant output is restarted with
    seed + 1000.
  - What is supervised: only the control-cell MEAN of each gene enters the loss, validation and test. The head's variation between
    cells is therefore not identified by training, and by default (``head_mode="gene"``) the head is collapsed to its control-cell
    mean per gene before prediction. This leaves the control-cell mean, and so the loss, every validation / test metric and the
    selected epoch, unchanged; the cell-to-cell variation of the output is then exactly lambda * deviation. ``head_mode="cell"``
    keeps the per-cell head output (first v2 release).
  - lambda is a fixed assumption, not a fitted weight: the deviation has zero control-cell mean, so it contributes nothing to the
    loss and no training signal can set it. lambda = 1 assumes that a cell's log2 protein deviation equals its (smoothed) log2
    Ribo-seq deviation; lambda = 0 gives every cell of a gene the same prediction.
* Condition module (:func:`fit_condition_module` / :func:`apply_condition_module`, optional): for perturbation conditions with a bulk
  translatome (e.g. AHA nascent-protein proteomics), a ridge regression (alpha by 5-fold CV) on the training genes maps gene features
  (CDS length and Arg/Leu codon content, pausing, Ribo-seq change, mean translatome change of PPI neighbours among the training genes)
  to the measured log2 change; the predicted change is applied to the cells of that condition on the protein scale after centring the
  condition on the control mean ("all": the condition module gives all between-condition differences; "ribo": only the Ribo-seq
  deviation is centred within the condition). Proteins used for downstream tests can be held out of the targets.

Outputs of the perturbation conditions describe translational output (synthesis), the quantity of the translatome they are trained on.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import add_self_loops, from_scipy_sparse_matrix

from .bulk_data import load_ppi_matrix
from .models import RBULK
from .utils import remap_legacy_rbulk_state_dict

PAUSE_FRACTION_FILES = {
    "Rich": "fraction_rich_pause.csv",
    "Arg3h": "fraction_arg3h_pause.csv",
    "Arg6h": "fraction_arg6h_pause.csv",
    "Leu3h": "fraction_leu3h_pause.csv",
    "Leu6h": "fraction_leu6h_pause.csv",
}
ARG_CODONS = {"CGT", "CGC", "CGA", "CGG", "AGA", "AGG"}
LEU_CODONS = {"CTT", "CTC", "CTA", "CTG", "TTA", "TTG"}


# ----------------------------------------------------------------------------------------------------------------------------------
# utilities
# ----------------------------------------------------------------------------------------------------------------------------------
def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def strip_version(ids: Iterable[str]) -> pd.Index:
    return pd.Index([str(x).split(".")[0] for x in ids])


def r2_score_np(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return float(1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def load_ppi_coo(ppi_csv: str | Path) -> sp.coo_matrix:
    """PPI matrix (CSV with or without a header row, or NPZ); same reader and checks as the bulk modules."""
    return load_ppi_matrix(ppi_csv)


def binary_adjacency(ppi: sp.spmatrix) -> sp.csr_matrix:
    adj = sp.csr_matrix((ppi.tocsr() != 0).astype(np.float64))
    adj.setdiag(0)
    adj.eliminate_zeros()
    return adj


# ----------------------------------------------------------------------------------------------------------------------------------
# inputs and labels
# ----------------------------------------------------------------------------------------------------------------------------------
def gene_labels(cds_csv: str | Path, bulk_reference_csv: str | Path, genes: Sequence[str], target_col: str = "NC3") -> np.ndarray:
    """log2(target / median(bulk reference target) + 1) per gene (0 where the gene has no measured target)."""
    cds = pd.read_csv(cds_csv)
    tx_col = "transcript_id_x" if "transcript_id_x" in cds.columns else "transcript_id"
    cds["tx"] = strip_version(cds[tx_col])
    target = cds.drop_duplicates("tx").set_index("tx")[target_col].reindex(pd.Index(genes)).fillna(0.0).to_numpy(dtype=np.float64)
    reference = pd.read_csv(bulk_reference_csv)
    return np.log2(target / float(np.median(reference[target_col].to_numpy())) + 1.0)


def libsize_log_median_input(
    raw_counts: pd.DataFrame, rich_mask: np.ndarray, reference_genes: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Per-cell input (genes x cells), control pseudo-bulk input (genes,) and the scale m.

    Library-size normalisation to the median library size, then log2(x / m + 1), m = median over the reference genes of the control
    pseudo-bulk (so the pseudo-bulk input has median 1 on those genes, as the bulk model input)."""
    counts = raw_counts.fillna(0.0).to_numpy(dtype=np.float64)
    totals = counts.sum(axis=0)
    normalised = counts / np.where(totals > 0, totals, 1.0) * np.median(totals[totals > 0])
    rich_mean = normalised[:, rich_mask].mean(axis=1)
    scale = float(np.median(rich_mean[reference_genes]))
    per_cell = pd.DataFrame(np.log2(normalised / scale + 1.0), index=raw_counts.index, columns=raw_counts.columns)
    return per_cell, np.log2(rich_mean / scale + 1.0), scale


def load_fraction_pause(pausing_dir: str | Path, genes: Sequence[str], fractions: Iterable[str]) -> dict[str, np.ndarray]:
    """High-pause counts per gene for each condition (pseudo-bulk of the condition's cells); max over duplicated transcripts."""
    out = {}
    for fraction in fractions:
        table = pd.read_csv(Path(pausing_dir) / PAUSE_FRACTION_FILES[fraction])
        tx_col = "Gene" if "Gene" in table.columns else "transcript_id"
        table["tx"] = strip_version(table[tx_col])
        out[fraction] = table.groupby("tx").High_Pause_Counts.max().reindex(pd.Index(genes)).fillna(0.0).to_numpy(dtype=np.float32)
    return out


def _load_rbulk(state_dict: dict[str, torch.Tensor], sequence_dim: int, device: torch.device) -> RBULK:
    model = RBULK(sequence_dim=sequence_dim)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        remapped, _ = remap_legacy_rbulk_state_dict(state_dict)
        model.load_state_dict(remapped)
    return model.to(device)


# ----------------------------------------------------------------------------------------------------------------------------------
# phase 1: control pseudo-bulk fine-tuning
# ----------------------------------------------------------------------------------------------------------------------------------
def finetune_pseudobulk(
    phase0_state: dict[str, torch.Tensor],
    pseudobulk_input: np.ndarray,
    labels: np.ndarray,
    split: tuple[np.ndarray, np.ndarray, np.ndarray],
    ppi: sp.coo_matrix,
    sequence: np.ndarray,
    rich_pause: np.ndarray,
    device: torch.device,
    seed: int = 8,
    learning_rate: float = 1e-3,
    max_epochs: int = 1000,
    patience: int = 100,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    train_ids, val_ids, test_ids = split
    edge_index, _ = from_scipy_sparse_matrix(ppi)
    data = Data(x=torch.tensor(pseudobulk_input, dtype=torch.float32).view(-1, 1), edge_index=edge_index,
                y=torch.tensor(labels, dtype=torch.float32).view(-1, 1))
    data.pause = torch.tensor(rich_pause, dtype=torch.float32).view(-1, 1)
    data.seq = torch.tensor(sequence, dtype=torch.float32)
    data = data.to(device)
    model = _load_rbulk(phase0_state, sequence.shape[1], device)
    set_all_seeds(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best, counter, best_state, best_test, epoch = -np.inf, 0, None, float("nan"), 0
    y_val = data.y[val_ids].cpu().numpy().ravel()
    y_test = data.y[test_ids].cpu().numpy().ravel()
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        out, _ = model(data)
        loss = F.mse_loss(out[train_ids], data.y[train_ids])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            out, _ = model(data)
        pred = out.cpu().numpy().ravel()
        val_r2 = r2_score_np(y_val, pred[val_ids])
        if val_r2 > best:
            best, counter, best_test = val_r2, 0, r2_score_np(y_test, pred[test_ids])
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            counter += 1
            if counter >= patience:
                break
    return best_state, {"epochs_run": epoch, "best_val_r2": best, "test_r2_at_best_val": best_test}


def encode_cells(
    state: dict[str, torch.Tensor],
    per_cell_input: pd.DataFrame,
    fractions: np.ndarray,
    fraction_pause: dict[str, np.ndarray],
    ppi: sp.coo_matrix,
    sequence: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Node embeddings z (cells x genes x 32) and per-cell outputs (cells x genes) of the fine-tuned model."""
    edge_index, edge_weight = from_scipy_sparse_matrix(ppi)
    edge_index, _ = add_self_loops(edge_index, edge_weight)
    model = _load_rbulk(state, sequence.shape[1], device).eval()
    edge_index = edge_index.to(device)
    seq = torch.tensor(sequence, dtype=torch.float32, device=device)
    n_cells, n_genes = per_cell_input.shape[1], per_cell_input.shape[0]
    z_all = np.zeros((n_cells, n_genes, 32), dtype=np.float32)
    out_all = np.zeros((n_cells, n_genes), dtype=np.float32)
    for c, cell in enumerate(per_cell_input.columns):
        data = Data(x=torch.tensor(per_cell_input[cell].to_numpy(), dtype=torch.float32).view(-1, 1).to(device), edge_index=edge_index)
        data.seq = seq
        data.pause = torch.tensor(fraction_pause[fractions[c]], dtype=torch.float32).view(-1, 1).to(device)
        with torch.no_grad():
            out, z = model(data)
        z_all[c] = z.cpu().numpy()
        out_all[c] = out.view(-1).cpu().numpy()
    return z_all, out_all


# ----------------------------------------------------------------------------------------------------------------------------------
# phase 2: gene-level base + within-condition cell graph + Ribo-seq deviation
# ----------------------------------------------------------------------------------------------------------------------------------
def within_condition_cell_graph(cell_by_gene: np.ndarray, fractions: np.ndarray, n_neighbors: int = 3, n_pcs: int = 50,
                                seed: int = 42) -> torch.Tensor:
    """Symmetric kNN graph on PCA coordinates of all cells, neighbours searched only among cells of the same condition."""
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    values = np.nan_to_num(np.asarray(cell_by_gene, dtype=np.float32))
    reduced = PCA(n_components=min(n_pcs, *values.shape), random_state=seed).fit_transform(values)
    rows: list[int] = []
    cols: list[int] = []
    for fraction in pd.unique(fractions):
        idx = np.where(fractions == fraction)[0]
        k = min(n_neighbors, len(idx) - 1)
        if k < 1:
            continue
        _, nbr = NearestNeighbors(n_neighbors=k + 1).fit(reduced[idx]).kneighbors(reduced[idx])
        for a in range(len(idx)):
            for b in nbr[a, 1:]:
                rows += [idx[a], idx[b]]
                cols += [idx[b], idx[a]]
    return torch.tensor(np.vstack([rows, cols]), dtype=torch.long)


def smoothed_deviation(cell_by_gene: np.ndarray, edge_index: torch.Tensor, rich_mask: np.ndarray) -> np.ndarray:
    """Input averaged over each cell and its graph neighbours, minus the control-cell mean per gene."""
    n = cell_by_gene.shape[0]
    src, dst = edge_index.cpu().numpy()
    adj = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n)) + sp.eye(n)
    adj = sp.diags(1.0 / np.asarray(adj.sum(1)).ravel()) @ adj
    smooth = adj @ np.asarray(cell_by_gene, dtype=np.float64)
    return (smooth - smooth[rich_mask].mean(0, keepdims=True)).astype(np.float32)


def cell_deviation(cell_by_gene: np.ndarray, rich_mask: np.ndarray) -> np.ndarray:
    """Unsmoothed deviation: the cell's own input minus the control-cell mean per gene."""
    x = np.asarray(cell_by_gene, dtype=np.float64)
    return (x - x[rich_mask].mean(0, keepdims=True)).astype(np.float32)


HEAD_MODES = ("gene", "cell")
DEVIATION_SMOOTHING = ("knn", "none")


BASE_FEATURES = ("all", "no_ppi")


def gene_level_base(per_cell_input: np.ndarray, raw_counts: np.ndarray, rich_mask: np.ndarray, labels: np.ndarray,
                    train_ids: np.ndarray, ppi: sp.spmatrix, features: str = "all") -> tuple[np.ndarray, dict[str, Any]]:
    """OLS on the training genes of [control pseudo-bulk input, detection fraction, PPI training-neighbour mean label].

    ``features="no_ppi"`` drops the PPI training-neighbour label (ablation of the strongest gene feature)."""
    from sklearn.linear_model import LinearRegression

    if features not in BASE_FEATURES:
        raise ValueError(f"unknown base features {features!r}; use one of {BASE_FEATURES}")

    adj = binary_adjacency(ppi)
    is_train = np.zeros(len(labels))
    is_train[train_ids] = 1.0
    count = adj @ is_train
    neighbour_label = np.where(count > 0, (adj @ (is_train * labels)) / np.maximum(count, 1), labels[train_ids].mean())
    columns = [per_cell_input[:, rich_mask].mean(1), (raw_counts > 0).mean(1)] + ([neighbour_label] if features == "all" else [])
    design = np.column_stack(columns)
    fit = LinearRegression().fit(design[train_ids], labels[train_ids])
    return fit.predict(design).astype(np.float32), {"coef": fit.coef_.tolist(), "intercept": float(fit.intercept_), "features": features}


class CellGraphHead(nn.Module):
    """GraphSAGE over the cell graph (one graph per gene) -> MLP 16-16-1 with a linear output."""

    def __init__(self, input_dim: int = 32, hidden_dim: int = 16):
        super().__init__()
        self.conv1 = SAGEConv(input_dim, hidden_dim, aggr="mean")
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n_genes, n_cells, n_feat = x.shape
        batch_edges = torch.cat([edge_index + i * n_cells for i in range(n_genes)], dim=1)
        hidden = F.relu(self.conv1(x.reshape(n_genes * n_cells, n_feat), batch_edges))
        return self.mlp(hidden).view(n_genes, n_cells)


class Phase2Model:
    """Trained phase-2 predictor: max(0, base[g] + head(z[:, g]) + lambda * deviation[:, g]) (``nonnegative``, default True).

    ``head_mode="gene"``: the head output of gene g is replaced by its mean over the control cells (one value per gene, the same for
    every cell); the control-cell mean of the prediction is identical in both modes."""

    def __init__(self, head: CellGraphHead, z: np.ndarray, base: np.ndarray, deviation: np.ndarray | None, lam: float,
                 edge_index: torch.Tensor, device: torch.device, rich_mask: np.ndarray | None = None, head_mode: str = "gene",
                 nonnegative: bool = True):
        if head_mode not in HEAD_MODES:
            raise ValueError(f"unknown head_mode {head_mode!r}; use one of {HEAD_MODES}")
        if head_mode == "gene" and rich_mask is None:
            raise ValueError("head_mode='gene' needs the control-cell mask")
        self.head, self.z, self.base, self.deviation, self.lam = head, z, base, deviation, lam
        self.edge_index, self.device, self.head_mode, self.nonnegative = edge_index.to(device), device, head_mode, nonnegative
        self.base_t = torch.tensor(base, device=device)
        self.dev_t = torch.tensor(deviation, device=device) if deviation is not None else None
        self.rich_t = torch.as_tensor(np.asarray(rich_mask, dtype=bool), device=device) if rich_mask is not None else None

    def _batch(self, gene_ids: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(np.transpose(self.z[:, gene_ids, :], (1, 0, 2)))).float().to(self.device)

    def cell_values(self, gene_ids: np.ndarray) -> torch.Tensor:
        """genes x cells prediction without the gene-level base"""
        out = self.head(self._batch(gene_ids), self.edge_index)
        if self.head_mode == "gene":
            out = out[:, self.rich_t].mean(1, keepdim=True).expand_as(out)
        if self.dev_t is not None:
            out = out + self.lam * self.dev_t[:, torch.as_tensor(gene_ids, device=self.device)].T
        return out

    def rich_mean(self, gene_ids: np.ndarray, rich_t: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
        parts = []
        for i in range(0, len(gene_ids), batch_size):
            g = gene_ids[i:i + batch_size]
            parts.append(self.cell_values(g)[:, rich_t].mean(1) + self.base_t[torch.as_tensor(g, device=self.device)])
        return torch.cat(parts)

    def predict(self, batch_size: int = 64) -> np.ndarray:
        n_cells, n_genes = self.z.shape[0], self.z.shape[1]
        out = np.zeros((n_cells, n_genes), dtype=np.float32)
        self.head.eval()
        with torch.no_grad():
            for i in range(0, n_genes, batch_size):
                g = np.arange(i, min(i + batch_size, n_genes))
                out[:, g] = self.cell_values(g).T.cpu().numpy()
        out = out + self.base[None, :]
        # protein abundance cannot be negative: the prediction (label scale log2(protein / median + 1)) is truncated at 0, as the output ReLU
        # of the original phase-2 head; training and validation use the untruncated control-cell mean
        return np.maximum(out, 0.0) if self.nonnegative else out


def train_phase2(
    z: np.ndarray,
    base: np.ndarray,
    deviation: np.ndarray | None,
    labels: np.ndarray,
    split: tuple[np.ndarray, np.ndarray, np.ndarray],
    rich_mask: np.ndarray,
    edge_index: torch.Tensor,
    seed: int,
    device: torch.device,
    lam: float = 1.0,
    learning_rate: float = 1e-2,
    batch_size: int = 64,
    max_epochs: int = 391,
    patience: int = 50,
    head_mode: str = "gene",
    nonnegative: bool = True,
) -> tuple[Phase2Model, dict[str, Any]]:
    train_ids, val_ids, test_ids = (np.asarray(s) for s in split)
    y = torch.tensor(labels, dtype=torch.float32, device=device)
    rich_t = torch.tensor(rich_mask, device=device)
    set_all_seeds(seed)
    head = CellGraphHead(z.shape[2]).to(device)
    model = Phase2Model(head, z, base, deviation, lam, edge_index, device, rich_mask=rich_mask, head_mode=head_mode, nonnegative=nonnegative)
    optimizer = torch.optim.Adam(head.parameters(), lr=learning_rate)
    best, counter, best_state, best_epoch, epoch = -np.inf, 0, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        head.train()
        perm = np.random.permutation(train_ids)
        for i in range(0, len(perm), batch_size):
            g = perm[i:i + batch_size]
            gt = torch.as_tensor(g, device=device)
            optimizer.zero_grad()
            pred = model.cell_values(g)[:, rich_t].mean(1) + model.base_t[gt]
            F.mse_loss(pred, y[gt]).backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            val_r2 = r2_score_np(labels[val_ids], model.rich_mean(val_ids, rich_t).cpu().numpy())
        if val_r2 > best:
            best, counter, best_epoch = val_r2, 0, epoch
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            counter += 1
            if counter >= patience:
                break
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        test_r2 = r2_score_np(labels[test_ids], model.rich_mean(test_ids, rich_t).cpu().numpy())
    return model, {"seed": seed, "epochs_run": epoch, "best_epoch": best_epoch, "best_val_r2": best, "test_r2_at_best_val": test_r2,
                   "head_mode": head_mode}


def train_phase2_with_restart(*args, seed: int, **kwargs) -> tuple[Phase2Model, np.ndarray, dict[str, Any]]:
    """Restart with seed + 1000 when the validation R^2 is negative or the prediction is constant."""
    model, info = train_phase2(*args, seed=seed, **kwargs)
    pred = model.predict()
    info["restarted"] = False
    if info["best_val_r2"] < 0 or float(np.std(pred)) < 1e-6:
        model, info = train_phase2(*args, seed=seed + 1000, **kwargs)
        pred = model.predict()
        info["restarted"] = True
    info["collapsed"] = bool(float(np.std(pred)) < 1e-6)
    info["between_cell_var_share"] = float(pred.astype(np.float64).var(0).mean() / pred.astype(np.float64).var())
    return model, pred, info


# ----------------------------------------------------------------------------------------------------------------------------------
# condition module (bulk translatome of a perturbation)
# ----------------------------------------------------------------------------------------------------------------------------------
def cds_codon_features(cds_sequences: dict[str, str], genes: Sequence[str]) -> pd.DataFrame:
    """log CDS length, Arg/Leu codon fraction and log count per gene (NaN for genes without a CDS sequence)."""
    rows = {}
    for gene in genes:
        seq = cds_sequences.get(gene)
        if not seq:
            continue
        codons = [seq[i:i + 3] for i in range(0, len(seq) - len(seq) % 3, 3)]
        n = max(len(codons), 1)
        n_arg = sum(c in ARG_CODONS for c in codons)
        n_leu = sum(c in LEU_CODONS for c in codons)
        rows[gene] = {"log_cds_len": np.log(max(len(seq), 1)), "arg_frac": n_arg / n, "leu_frac": n_leu / n,
                      "log_arg_n": np.log1p(n_arg), "log_leu_n": np.log1p(n_leu)}
    return pd.DataFrame.from_dict(rows, orient="index").reindex(pd.Index(genes))


def condition_features(cds_features: pd.DataFrame, per_cell_input: np.ndarray, fractions: np.ndarray,
                       fraction_pause: dict[str, np.ndarray], conditions: Sequence[str], control: str = "Rich") -> pd.DataFrame:
    """Input-derived gene features of the condition module (no protein labels)."""
    feats = cds_features.copy()
    rich_mean = per_cell_input[:, fractions == control].mean(1)
    feats["log_pause_rich"] = np.log1p(fraction_pause[control])
    feats["ribo_rich"] = rich_mean
    for cond in conditions:
        tag = cond.rstrip("0123456789h")
        feats[f"pause_change_{tag}"] = np.log((fraction_pause[cond] + 1) / (fraction_pause[control] + 1))
        feats[f"ribo_change_{tag}"] = per_cell_input[:, fractions == cond].mean(1) - rich_mean
    return feats


def fit_condition_module(features: pd.DataFrame, targets: dict[str, np.ndarray], train_ids: np.ndarray, ppi: sp.spmatrix,
                         seed: int = 0, val_ids: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Ridge (alpha by 5-fold CV) per condition on the training genes with a target; returns the predicted log2 change per gene.

    ``targets[cond]`` holds the measured log2 change per gene (NaN where unavailable or held out). Only training genes are used,
    for the regression and for the PPI-neighbour feature. With ``val_ids``, the Pearson r between predicted and measured change on
    the validation genes with a target (never used in the fit) is reported as the held-out accuracy (``val_r``); test genes are
    never scored here."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    base = features.to_numpy(dtype=np.float64)
    base = np.where(np.isfinite(base), base, np.nanmedian(base, axis=0))
    is_train = np.zeros(len(features), dtype=bool)
    is_train[train_ids] = True
    masked = {c: np.where(is_train, t, np.nan) for c, t in targets.items()}
    adj = binary_adjacency(ppi)
    extra = []
    for t in masked.values():
        has = np.isfinite(t).astype(float)
        count = adj @ has
        neighbour = (adj @ np.nan_to_num(t)) / np.maximum(count, 1)
        extra += [np.where(count > 0, neighbour, np.nanmedian(t)), np.log1p(count)]
    design = np.column_stack([base] + extra)
    shifts, info = {}, {}
    for cond, t in masked.items():
        ok = np.isfinite(t)
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13), cv=5)).fit(design[ok], t[ok])
        shifts[cond] = model.predict(design)
        info[cond] = {"n_train_genes": int(ok.sum()), "alpha": float(model[-1].alpha_), "mean_target": float(np.nanmean(t[ok])),
                      "train_r": float(np.corrcoef(model.predict(design[ok]), t[ok])[0, 1])}
        if val_ids is not None:
            val = np.zeros(len(features), dtype=bool)
            val[np.asarray(val_ids)] = True
            vok = val & np.isfinite(targets[cond])
            info[cond]["n_val_genes"] = int(vok.sum())
            info[cond]["val_r"] = float(np.corrcoef(shifts[cond][vok], targets[cond][vok])[0, 1]) if vok.sum() > 2 else float("nan")
    return shifts, info


def apply_condition_module(prediction: np.ndarray, fractions: np.ndarray, shifts: dict[str, np.ndarray], centring: str = "all",
                           smoothed_input: np.ndarray | None = None, control: str = "Rich") -> np.ndarray:
    """For each condition WITH a shift (i.e. with a translatome): centre it on the control (``all``: prediction; ``ribo``: Ribo-seq
    deviation, needs ``smoothed_input`` and lambda 1), then multiply its protein-scale prediction by 2**shift. Control cells and the
    cells of conditions without a shift (e.g. 6 h withdrawal, no translatome) are returned unchanged."""
    out = np.asarray(prediction, dtype=np.float64).copy()
    rich = fractions == control
    if centring not in ("all", "ribo"):
        raise ValueError(f"unknown centring {centring!r}")
    if centring == "ribo" and smoothed_input is None:
        raise ValueError("centring='ribo' needs the smoothed per-cell input")
    ref = out[rich].mean(0) if centring == "all" else smoothed_input[rich].mean(0)
    for f in shifts:
        if f == control:
            continue
        m = fractions == f
        out[m] -= ((out[m].mean(0) if centring == "all" else smoothed_input[m].mean(0)) - ref)[None, :]
    for cond, shift in shifts.items():
        m = fractions == cond
        out[m] = np.log2(np.maximum(np.exp2(out[m]) - 1.0, 0.0) * np.exp2(shift)[None, :] + 1.0)
    return np.maximum(out, 0.0).astype(np.float32)  # non-negative protein (label scale >= 0)
