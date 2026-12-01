"""Notebook-faithful core for RECIPE bulk (Module A, "unknown") revision experiments.

Reproduces the setup used for Fig. 3 (2411代码整合预测未知早停*.ipynb / 2412出图*未知*.ipynb):
- inputs: log2(Ribo-seq / median + 1), ribosome pausing counts, DNABERT transcript embeddings, PPI matrix
- target: log2(MS / median + 1)
- train on NC (rNC2 -> NC3), early stopping on validation R^2, evaluate on NC and on KD (rKD2 -> KD3)

Note: the packaged RECIPE/data/networks/human_ppi_unknown.csv is NOT the matrix used by the notebooks
(it is a 54 GB edge list); we read the original matrices from my_project/data instead.
"""
from __future__ import annotations

import os
import random
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy import sparse as sp
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import from_scipy_sparse_matrix

PROJECT_ROOT = Path("/scratch/luyingsu/recipe/from_A_rebuttal_final/my_project")
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "model"
CACHE_DIR = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/cache")


@dataclass(frozen=True)
class SpeciesSpec:
    name: str
    merged_csv: Path
    sequence_npy: Path
    ppi_csv: Path
    pause_nc: str
    pause_kd: str
    patience: int
    published_checkpoint: Path  # seed-8 model used for Fig. 3
    expr_nc: str = "rNC2"
    target_nc: str = "NC3"
    expr_kd: str = "rKD2"
    target_kd: str = "KD3"
    ms_replicates: tuple[str, ...] = ("NC1", "NC2", "NC3", "KD1", "KD2", "KD3")


SPECIES = {
    "human": SpeciesSpec(
        name="human",
        merged_csv=DATA_DIR / "24077132kdncmergedf.csv",
        sequence_npy=DATA_DIR / "all_sequence_outputs7132.npy",
        ppi_csv=DATA_DIR / "ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_p.csv",
        pause_nc="High_Pause_Countsnc",
        pause_kd="High_Pause_Countskd",
        patience=200,
        published_checkpoint=MODEL_DIR / "241103预测未知cpmlog1p均一化e_200best_models8.pth",
    ),
    "mouse": SpeciesSpec(
        name="mouse",
        merged_csv=DATA_DIR / "24msc18allmergedDF7594.csv",
        sequence_npy=DATA_DIR / "all_sequence_outputsnewms7594.npy",
        ppi_csv=DATA_DIR / "msppi_matrixppiebilr2BIOGRID_corum_uniport.csv",
        pause_nc="High_Pause_Countsc18nc",
        pause_kd="High_Pause_Countsc18ko",
        patience=400,
        published_checkpoint=MODEL_DIR / "241103预测未知cpmlog1p均一化e_200best_models8ms.pth",
    ),
}

# PPI variants (2026-10-23 decision: every module moves to the small STRING-only graph; the published graphs are kept as a
# sensitivity analysis). Select with the environment variable RECIPE_PPI; outputs of a non-default variant go to folders with
# the suffix returned by ppi_suffix(). Files of the small graphs are filled in when they arrive from server B.
PPI_DIR = DATA_DIR / "ppi_small_20261023"
PPI_VARIANTS = {
    "published": {"human": SPECIES["human"].ppi_csv, "mouse": SPECIES["mouse"].ppi_csv},
    # v2 from server B (2026-10-23, ppi_small_for_A/*_ppi_string12_v2.csv, md5-verified; converted to symmetric 0/1 npz)
    "string_v2": {"human": PPI_DIR / "human_string12_v2.npz", "mouse": PPI_DIR / "mouse_string12_v2.npz"},
    "string_alias": {"human": PPI_DIR / "human_7132_string_alias.npz", "mouse": PPI_DIR / "mouse_7594_string_alias.npz"},
    "string_strict": {"human": DATA_DIR / "9606ppi_matrix.csv", "mouse": PPI_DIR / "mouse_7594_string_strict.npz"},
}


def ppi_variant() -> str:
    v = os.environ.get("RECIPE_PPI", "published")
    if v not in PPI_VARIANTS:
        raise ValueError(f"RECIPE_PPI={v!r}; choose one of {sorted(PPI_VARIANTS)}")
    return v


def ppi_suffix() -> str:
    """'' for the published graphs, '_ppi-<variant>' otherwise; append to experiment output folders."""
    v = ppi_variant()
    return "" if v == "published" else f"_ppi-{v}"


def ppi_path(species: str) -> Path:
    return Path(PPI_VARIANTS[ppi_variant()][species])


# Notebook split: 75% train, then the remaining 25% -> 2/3 val, 1/3 test (8.33% of all proteins).
TRAIN_FRAC = 0.75
VAL_FRAC = 0.25 * 2 / 3
TEST_FRAC = 0.25 / 3


def set_seed(seed: int) -> None:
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
    # warn_only: some PyG CUDA scatter kernels have no deterministic implementation
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def log2_median(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.log2(values / np.median(values) + 1.0)


def load_edge_index(ppi_csv: Path) -> torch.Tensor:
    """PPI file -> edge_index (no self loops added, as in the notebooks). Cached as .npy.

    Accepted formats: dense node x node matrix (.csv, as in the notebooks), scipy sparse matrix (.npz), or a 2 x E edge
    index (.npy). Node order must be the row order of the species table.
    """
    ppi_csv = Path(ppi_csv)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"{ppi_csv.stem}_edge_index.npy"
    if cache.exists() and cache.stat().st_mtime >= ppi_csv.stat().st_mtime:
        return torch.from_numpy(np.load(cache))
    if ppi_csv.suffix == ".npz":
        matrix = sp.load_npz(ppi_csv).tocoo()
    elif ppi_csv.suffix == ".npy":
        ei = np.load(ppi_csv).astype(np.int64)
        np.save(cache, ei)
        return torch.from_numpy(ei)
    else:
        matrix = sp.coo_matrix(pd.read_csv(ppi_csv).values.astype("float32"))
    edge_index, _ = from_scipy_sparse_matrix(matrix)
    np.save(cache, edge_index.numpy())
    return edge_index


@dataclass
class SpeciesData:
    spec: SpeciesSpec
    df: pd.DataFrame
    nc: Data
    kd: Data
    ms_abundance: np.ndarray  # mean log2-median-normalized MS over all replicates, used for ranking


def _make_graph(df, spec, seq, edge_index, expr_col, target_col, pause_col) -> Data:
    data = Data(
        x=torch.tensor(log2_median(df[[expr_col]].values), dtype=torch.float32).view(-1, 1),
        edge_index=edge_index,
        y=torch.tensor(log2_median(df[[target_col]].values), dtype=torch.float32).view(-1, 1),
    )
    data.pause = torch.tensor(df[pause_col].to_numpy(dtype=np.float32).reshape(-1, 1))
    data.seq = seq
    return data


def load_species(species: str) -> SpeciesData:
    spec = SPECIES[species]
    df = pd.read_csv(spec.merged_csv)
    import sys as _sys  # RECIPE_PAUSE=recomputed: corrected pausing columns (server B, 2026-10-26)
    _sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code")
    import pause_recomputed
    if pause_recomputed.enabled():
        df = pause_recomputed.apply(df, species, spec.pause_nc, spec.pause_kd)
    seq = torch.tensor(np.load(spec.sequence_npy), dtype=torch.float32)
    if seq.shape[0] != len(df):
        raise ValueError(f"{species}: {seq.shape[0]} sequence rows vs {len(df)} table rows")
    edge_index = load_edge_index(ppi_path(species))  # RECIPE_PPI selects the graph (default: published)
    nc = _make_graph(df, spec, seq, edge_index, spec.expr_nc, spec.target_nc, spec.pause_nc)
    kd = _make_graph(df, spec, seq, edge_index, spec.expr_kd, spec.target_kd, spec.pause_kd)
    ms = np.column_stack([log2_median(df[[c]].values).ravel() for c in spec.ms_replicates]).mean(axis=1)
    return SpeciesData(spec=spec, df=df, nc=nc, kd=kd, ms_abundance=ms)


class NeuralGraph(nn.Module):
    """Same layers and parameter names as the notebooks, so published checkpoints load directly."""

    def __init__(self):
        super().__init__()
        self.fc_x = nn.Sequential(nn.Linear(1, 32), nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.2))
        self.fc_paired = nn.Sequential(nn.Linear(1, 32), nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.2))
        self.encoder = nn.Sequential(nn.Linear(9216, 32), nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.2))
        self.fc = nn.Sequential(nn.Linear(64, 32), nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.2))
        self.conv = SAGEConv(32, 32, aggr="sum")
        self.conv_activation = nn.Sequential(nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.2))
        self.regressor = nn.Linear(32, 1)
        self.regressor_activation = nn.Sequential(nn.ReLU())

    def forward(self, data):
        x = self.fc_x(data.x) + self.encoder(data.seq)
        x = torch.cat((x, self.fc_paired(data.pause)), dim=1)
        x = self.fc(x)
        z = self.conv_activation(self.conv(x, data.edge_index))
        return self.regressor_activation(self.regressor(z)), z


def notebook_split(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact split of the notebooks (sklearn train_test_split 0.25, then 1/3)."""
    from sklearn.model_selection import train_test_split

    train_idx, temp_idx = train_test_split(np.arange(n), test_size=0.25, random_state=seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=1 / 3, random_state=seed)
    return train_idx, val_idx, test_idx


def train_model(data: Data, train_idx, val_idx, seed: int, device: torch.device,
                patience: int, lr: float = 7e-2, max_epochs: int = 3000, log_every: int = 0):
    """Notebook training loop: full-graph Adam, MSE on train nodes, keep the epoch with best val R^2."""
    set_seed(seed)
    model = NeuralGraph().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    data = data.to(device)
    tr = torch.as_tensor(train_idx, device=device)
    va = torch.as_tensor(val_idx, device=device)
    y_val = data.y[va].cpu().numpy()

    best_state, best_val_r2, best_epoch, counter = deepcopy(model.state_dict()), float("-inf"), 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        out, _ = model(data)
        loss = criterion(out[tr], data.y[tr])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out, _ = model(data)
        val_r2 = r2_score(y_val, val_out[va].cpu().numpy())
        if val_r2 > best_val_r2:
            best_state, best_val_r2, best_epoch, counter = deepcopy(model.state_dict()), val_r2, epoch, 0
        else:
            counter += 1
            if counter >= patience:
                break
        if log_every and epoch % log_every == 0:
            print(f"epoch {epoch:04d} train_loss {loss.item():.3f} best_val_r2 {best_val_r2:.3f}", flush=True)

    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "best_val_r2": float(best_val_r2), "stopped_epoch": epoch}


def predict(model: nn.Module, data: Data, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        out, _ = model(data.to(device))
    return out.view(-1).cpu().numpy()


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    n = int(y_true.size)
    if n < 3:
        return {"n": n}
    err = y_pred - y_true
    return {
        "n": n,
        "pearson": float(pearsonr(y_true, y_pred)[0]),
        "pearson_p": float(pearsonr(y_true, y_pred)[1]),
        "spearman": float(spearmanr(y_true, y_pred)[0]),
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
    }
