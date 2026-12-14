"""End-to-end runner of the revised single-cell Ribo-seq module (see :mod:`recipe.single_cell_v2`).

``run_single_cell_v2`` takes a trained phase-0 checkpoint (``run_single_cell_phase0`` with the same split CSV), fine-tunes it on the
control pseudo-bulk, encodes every cell, trains phase 2 for each requested seed and, when a processed translatome table is given,
adds the condition module. One gene split (``split_csv``) is used everywhere; outputs are one prediction matrix per seed
(cells x genes, log2(protein / median + 1)), with and without the condition module, and a JSON summary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_ind

from .config import SINGLE_CELL_TRANSFER_CONFIG, SingleCellTransferConfig
from .single_cell_v2 import (
    DEVIATION_SMOOTHING,
    HEAD_MODES,
    PAUSE_FRACTION_FILES,
    apply_condition_module,
    cell_deviation,
    condition_features,
    encode_cells,
    finetune_pseudobulk,
    fit_condition_module,
    gene_labels,
    gene_level_base,
    libsize_log_median_input,
    load_fraction_pause,
    load_ppi_coo,
    smoothed_deviation,
    strip_version,
    train_phase2_with_restart,
    within_condition_cell_graph,
)
from .utils import resolve_device, save_json

DEFAULT_HELD_OUT_SYMBOLS = ("YBX1", "PDCD5", "CYC1", "POMP")


def _split_from_csv(split_csv: str | Path, genes: pd.Index) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    table = pd.read_csv(split_csv).sort_values("node_index")
    if not (strip_version(table["transcript_id"]) == genes).all():
        raise ValueError("split CSV transcript order does not match the expression matrix")
    return tuple(np.where(table["split"].to_numpy() == k)[0] for k in ("train", "val", "test"))


def load_translatome_fold_changes(
    translatome_csv: str | Path,
    genes: pd.Index,
    conditions: Sequence[str] = ("Arg", "Leu"),
    control: str = "UT",
    held_out_symbols: Sequence[str] = DEFAULT_HELD_OUT_SYMBOLS,
    held_out_top_down: int = 50,
    held_out_p: float = 0.05,
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Measured log2 change (mean log2 condition replicates - mean log2 control replicates, no loading normalisation, as in the
    source translatome) per gene, NaN where unavailable. Proteins reserved for downstream tests are set to NaN: the listed symbols
    and, per condition, the ``held_out_top_down`` strongest decreases with one-sided Welch P < ``held_out_p``."""
    table = pd.read_csv(translatome_csv)
    table["tx"] = strip_version(table["transcript_id"])
    table = table.drop_duplicates("tx").set_index("tx")
    ctrl = [c for c in table.columns if c.startswith(control)]
    held = set(table.index[table["symbol"].astype(str).str.upper().isin([s.upper() for s in held_out_symbols])])
    changes = {}
    for cond in conditions:
        reps = [c for c in table.columns if c.startswith(cond) and c[len(cond):].isdigit()]
        logs = np.log2(table[ctrl + reps].astype(float))
        fc = logs[reps].mean(1) - logs[ctrl].mean(1)
        p = ttest_ind(logs[reps], logs[ctrl], axis=1, equal_var=False, alternative="less").pvalue
        down = pd.DataFrame({"fc": fc, "p": p}).dropna()
        held |= set(down[down.p < held_out_p].sort_values("fc").head(held_out_top_down).index)
        changes[cond] = fc
    usable = pd.concat(changes, axis=1).dropna().index.difference(held)
    out = {cond: fc.reindex(usable).reindex(genes).to_numpy(dtype=np.float64) for cond, fc in changes.items()}
    return out, sorted(held)


def run_single_cell_v2(
    output_dir: str | Path,
    phase0_checkpoint: str | Path,
    split_csv: str | Path,
    seeds: Sequence[int] = (15,),
    config: SingleCellTransferConfig | None = None,
    device_name: str | None = None,
    n_neighbors: int = 3,
    n_pcs: int = 50,
    graph_seed: int = 42,
    deviation_lambda: float = 1.0,
    finetune_seed: int = 8,
    control_label: str = "Rich",
    translatome_csv: str | Path | None = None,
    cds_features_csv: str | Path | None = None,
    condition_map: dict[str, str] | None = None,
    centring: str = "all",
    held_out_symbols: Sequence[str] = DEFAULT_HELD_OUT_SYMBOLS,
    head_mode: str = "gene",
    deviation_smoothing: str = "knn",
    base_features: str = "all",
) -> dict[str, Any]:
    if head_mode not in HEAD_MODES:
        raise ValueError(f"unknown head_mode {head_mode!r}; use one of {HEAD_MODES}")
    if deviation_smoothing not in DEVIATION_SMOOTHING:
        raise ValueError(f"unknown deviation_smoothing {deviation_smoothing!r}; use one of {DEVIATION_SMOOTHING}")
    config = config or SINGLE_CELL_TRANSFER_CONFIG
    device = resolve_device(device_name)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(config.expression_csv, index_col=0)
    raw.index = strip_version(raw.index)
    genes = raw.index
    meta = pd.read_csv(config.metadata_csv)
    cell_col = "cell_names" if "cell_names" in meta.columns else meta.columns[0]
    fractions = meta.drop_duplicates(cell_col).set_index(cell_col)["fraction"].reindex(raw.columns).to_numpy()
    if pd.isna(fractions).any():
        raise KeyError("cells without a fraction label in the metadata")
    rich = fractions == control_label
    reference = pd.read_csv(config.bulk_reference_csv)
    reference_genes = np.isin(np.asarray(genes), strip_version(reference["transcript_id"]))
    labels = gene_labels(config.cds_csv, config.bulk_reference_csv, genes, config.phase0_target_col)
    split = _split_from_csv(split_csv, genes)
    if set(np.concatenate(split)) != set(np.where(labels != 0)[0]):
        raise ValueError("split CSV labelled genes differ from the genes with a bulk target")

    per_cell, pseudobulk, scale = libsize_log_median_input(raw, rich, reference_genes)
    pausing_dir = Path(config.phase1_pause_csv).parent
    fraction_pause = load_fraction_pause(pausing_dir, genes, [f for f in PAUSE_FRACTION_FILES if f in set(fractions)])
    ppi = load_ppi_coo(config.ppi_csv)
    sequence = np.load(config.sequence_npy)

    # phase 1 + per-cell encoding
    state0 = torch.load(phase0_checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state0, dict):
        state0 = state0.state_dict()
    state1, ft_info = finetune_pseudobulk(state0, pseudobulk, labels, split, ppi, sequence, fraction_pause[control_label], device,
                                          seed=finetune_seed)
    torch.save(state1, output_dir / "phase1_finetuned.pth")
    z, _ = encode_cells(state1, per_cell, fractions, fraction_pause, ppi, sequence, device)

    # phase 2 inputs
    cell_by_gene = per_cell.T.to_numpy(dtype=np.float32)
    edge_index = within_condition_cell_graph(cell_by_gene, fractions, n_neighbors=n_neighbors, n_pcs=n_pcs, seed=graph_seed)
    deviation = None
    if deviation_lambda:
        deviation = (smoothed_deviation(cell_by_gene, edge_index, rich) if deviation_smoothing == "knn"
                     else cell_deviation(cell_by_gene, rich))
    base, base_info = gene_level_base(per_cell.to_numpy(), raw.fillna(0).to_numpy(), rich, labels, split[0], ppi, features=base_features)

    # optional condition module (fitted once; independent of the phase-2 seed)
    shifts, cm_info, held = None, None, []
    if translatome_csv:
        condition_map = condition_map or {"Arg3h": "Arg", "Leu3h": "Leu"}
        targets_by_aa, held = load_translatome_fold_changes(translatome_csv, genes, list(condition_map.values()),
                                                            held_out_symbols=held_out_symbols)
        cds = pd.read_csv(cds_features_csv, index_col=0)
        cds.index = strip_version(cds.index)
        feats = condition_features(cds.reindex(genes), per_cell.to_numpy(), fractions, fraction_pause, list(condition_map))
        aa_shifts, cm_info = fit_condition_module(feats, targets_by_aa, split[0], ppi, val_ids=split[1])
        shifts = {cond: aa_shifts[aa] for cond, aa in condition_map.items()}
        # predicted change of translational output (log2, condition vs control) per gene, kept separate from the abundance prediction
        pd.DataFrame({f"log2_translational_change_{c}": s for c, s in shifts.items()}, index=genes).to_csv(
            output_dir / "condition_shift.csv", float_format="%.6g")

    runs = []
    for seed in seeds:
        _, pred, info = train_phase2_with_restart(z, base, deviation, labels, split, rich, edge_index, seed=seed, device=device,
                                                   lam=deviation_lambda, head_mode=head_mode)
        pd.DataFrame(pred, index=raw.columns, columns=genes).to_csv(output_dir / f"prediction_seed{seed}.csv", float_format="%.6g")
        if shifts is not None:
            cond_pred = apply_condition_module(pred, fractions, shifts, centring=centring,
                                               smoothed_input=deviation if centring == "ribo" else None, control=control_label)
            pd.DataFrame(cond_pred, index=raw.columns, columns=genes).to_csv(output_dir / f"prediction_condition_seed{seed}.csv",
                                                                             float_format="%.6g")
        runs.append(info)
        print(f"[SC-v2] seed {seed}: {info}", flush=True)

    summary = {"split_csv": str(split_csv), "split_sizes": {k: int(len(v)) for k, v in zip(("train", "val", "test"), split)},
               "input_scale_m": scale, "finetune": ft_info, "gene_base": base_info, "cell_graph": {"n_neighbors": n_neighbors,
               "n_pcs": n_pcs, "within_condition": True, "directed_edges": int(edge_index.shape[1])},
               "deviation_lambda": deviation_lambda, "deviation_smoothing": deviation_smoothing, "head_mode": head_mode,
               "phase2_supervision": (
                   "loss, validation and test use only the control-cell mean per gene; per-cell variation is not supervised. "
                   + ("head collapsed to its control-cell mean per gene, so cell-to-cell variation = lambda * Ribo-seq deviation"
                      if head_mode == "gene" else "per-cell head output kept (not identified by the loss)")
                   + f"; lambda = {deviation_lambda} is fixed (assumed log2 protein deviation = lambda x log2 Ribo-seq deviation), not fitted"),
               "runs": runs, "condition_module": cm_info, "centring": centring if shifts else None,
               "held_out_from_condition_targets": held,
               "output_quantities": {
                   "prediction_seed<s>.csv": "all cells: log2(protein abundance / median + 1), trained on the control bulk proteome",
                   "prediction_condition_seed<s>.csv": (
                       "control cells and conditions without a translatome: as prediction_seed<s>.csv; cells of "
                       f"{sorted(shifts) if shifts else []}: control-centred prediction scaled by the predicted change of "
                       "translational output (translatome-trained), i.e. translational output, not steady-state abundance"),
                   "condition_shift.csv": "per gene: predicted log2 change of translational output, condition vs control"},
               "conditions_without_condition_module": sorted(set(pd.unique(fractions)) - set(shifts or {}) - {control_label})}
    save_json(output_dir / "single_cell_v2_summary.json", summary)
    return summary


def run_scriboseq_v2_module(
    output_dir: str | Path,
    seed: int = 12,
    device_name: str | None = None,
    data_root: str | Path | None = None,
    model_root: str | Path | None = None,
    split_csv: str | Path | None = None,
    phase0_checkpoint: str | Path | None = None,
    phase2_seeds: Sequence[int] = (15,),
    n_neighbors: int = 3,
    n_pcs: int = 50,
    graph_seed: int = 42,
    deviation_lambda: float = 1.0,
    translatome_csv: str | Path | None = None,
    cds_features_csv: str | Path | None = None,
    centring: str = "all",
    head_mode: str = "gene",
    deviation_smoothing: str = "knn",
    base_features: str = "all",
    bulk_reference_csv: str | Path | None = None,
    transcript_order_csv: str | Path | None = None,
    sequence_npy: str | Path | None = None,
    ppi_csv: str | Path | None = None,
    cds_csv: str | Path | None = None,
    phase0_pause_csv: str | Path | None = None,
    phase1_pause_csv: str | Path | None = None,
    expression_csv: str | Path | None = None,
    metadata_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Single-cell Ribo-seq Module D, model v2 (default of ``run_module_d.py`` and ``run_recipe.py``).

    One gene split (``split_csv``; default ``<data_root>/splits/single_cell_split_rs42.csv``) is used by every phase.
    Phase 0 is trained on that split unless ``phase0_checkpoint`` (trained on the same split) is given; then
    :func:`run_single_cell_v2` runs phase 1, the per-cell encoding and phase 2 under ``<output_dir>/single_cell_v2``.
    """
    from .assets import DATA_ROOT
    from .config import with_single_cell_input_paths
    from .single_cell_riboseq_workflow import run_single_cell_transfer

    root = Path(data_root) if data_root else DATA_ROOT
    if not split_csv:
        split_csv = root / "splits" / "single_cell_split_rs42.csv"
        print(f"[SC-v2] split CSV not given, using {split_csv}")
    split_csv = str(split_csv)
    out = Path(output_dir).expanduser().resolve()
    if phase0_checkpoint is None:
        run_single_cell_transfer(
            output_dir=out, steps=("phase0",), seed=seed, device_name=device_name, train_phase0=True,
            data_root=data_root, model_root=model_root, bulk_reference_csv=bulk_reference_csv,
            transcript_order_csv=transcript_order_csv, sequence_npy=sequence_npy, ppi_csv=ppi_csv, cds_csv=cds_csv,
            phase0_pause_csv=phase0_pause_csv, phase0_split_csv=split_csv,
        )
        phase0_checkpoint = out / "phase0" / "phase0_bulk_self_learning_model.pth"
    config = with_single_cell_input_paths(
        SINGLE_CELL_TRANSFER_CONFIG, data_root=data_root, model_root=model_root, bulk_reference_csv=bulk_reference_csv,
        sequence_npy=sequence_npy, ppi_csv=ppi_csv, cds_csv=cds_csv, phase1_pause_csv=phase1_pause_csv,
        expression_csv=expression_csv, metadata_csv=metadata_csv,
    )
    return run_single_cell_v2(
        output_dir=out / "single_cell_v2", phase0_checkpoint=phase0_checkpoint, split_csv=split_csv,
        seeds=[int(s) for s in phase2_seeds], config=config, device_name=device_name,
        n_neighbors=n_neighbors, n_pcs=n_pcs, graph_seed=graph_seed, deviation_lambda=deviation_lambda,
        translatome_csv=translatome_csv,
        cds_features_csv=cds_features_csv or (root / "single_cell" / "gene_cds_features.csv"),
        centring=centring, head_mode=head_mode, deviation_smoothing=deviation_smoothing, base_features=base_features,
    )
