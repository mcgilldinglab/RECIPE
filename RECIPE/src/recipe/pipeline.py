from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable, Sequence

from .bulk_workflow import run_bulk_module
from .ppi_workflow import run_ppi_refinement
from .single_cell_rnaseq_workflow import (
    SCRNASEQ_NO_PROTEIN_SPLIT_WARNING,
    default_scrnaseq_args,
    run_phase0 as run_scrnaseq_phase0,
    run_phase12 as run_scrnaseq_phase12,
    run_phase3 as run_scrnaseq_phase3,
)
from .single_cell_riboseq_workflow import LEGACY_SPLIT_SEED, run_single_cell_transfer
from .single_cell_v2_workflow import run_scriboseq_v2_module

SCRIBOSEQ_MODELS = ("v2", "legacy")


def run_recipe_pipeline(
    modules: Iterable[str],
    output_root: str | Path,
    species: str = "human",
    condition: str = "KD",
    seed: int = 12,
    device_name: str | None = None,
    data_root: str | Path | None = None,
    model_root: str | Path | None = None,
    bulk_unknown_split_csv: str | Path | None = None,
    bulk_known_split_csv: str | Path | None = None,
    bulk_expression_col: str | None = None,
    bulk_target_col: str | None = None,
    bulk_pause_col: str | None = None,
    use_bulk_pause: bool = True,
    bulk_train: bool = False,
    bulk_max_epochs: int = 3000,
    bulk_patience: int = 200,
    bulk_learning_rate: float = 7e-2,
    edge_max_epochs: int = 30,
    edge_patience: int = 5,
    ppi_add_threshold: float = 0.97,
    ppi_remove_threshold: float = 0.2,
    train_edge_classifier: bool = False,
    edge_checkpoint_path: str | Path | None = None,
    candidate_edge_csv: str | Path | None = None,
    skip_candidate_inference: bool = False,
    train_phase0: bool = False,
    train_phase1: bool = False,
    train_phase2: bool = False,
    single_cell_assay: str = "scriboseq",
    phase1_checkpoint: str | Path | None = None,
    phase2_checkpoint: str | Path | None = None,
    phase0_split_csv: str | Path | None = None,
    phase1_split_csv: str | Path | None = None,
    phase2_split_csv: str | Path | None = None,
    use_bundled_cell_embeddings: bool = False,
    phase2_n_neighbors: int = 3,
    phase2_n_pcs: int = 50,
    phase2_selection_metric: str = "val_r2",
    rnaseq_phase0_args: Sequence[str] | None = None,
    rnaseq_phase12_args: Sequence[str] | None = None,
    rnaseq_phase3_args: Sequence[str] | None = None,
    scriboseq_model: str = "v2",
    single_cell_split_csv: str | Path | None = None,
    phase0_checkpoint: str | Path | None = None,
    phase2_seeds: Sequence[int] = (15,),
    graph_seed: int = 42,
    deviation_lambda: float = 1.0,
    translatome_csv: str | Path | None = None,
    head_mode: str = "gene",
    legacy_split_seed: int = LEGACY_SPLIT_SEED,
    bulk_target_median_from_train: bool = False,
    allow_full_pickle: bool = False,
    scrnaseq_bundle_dir: str | Path | None = None,
    scrnaseq_ppi_path: str | Path | None = None,
    nanospins_truth_csv: str | Path | None = None,
    nanospins_mapping_xlsx: str | Path | None = None,
    scrnaseq_protein_split_csv: str | Path | None = None,
) -> dict[str, object]:
    """Run Modules A-D.

    Module D with ``single_cell_assay="scriboseq"`` runs the single-cell model v2 by default (one gene split for every
    phase, as ``run_module_d.py``); ``scriboseq_model="legacy"`` runs the first-release phase 0/1/2 workflow, kept to
    reproduce the original checkpoints (its phase-1/phase-2 test metrics are not held-out estimates). With
    ``single_cell_assay="scrnaseq"``, phases 0, 12 and 3 are chained through ``<output_root>/module_d`` using the
    ``scrnaseq_*``/``nanospins_*`` paths; ``rnaseq_phase*_args`` replace the default arguments of a phase when given.
    """
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    normalized_modules = [module.upper() for module in modules]
    single_cell_assay = single_cell_assay.lower()
    if single_cell_assay not in {"scriboseq", "scrnaseq"}:
        raise ValueError("single_cell_assay must be 'scriboseq' or 'scrnaseq'.")
    scriboseq_model = scriboseq_model.lower()
    if scriboseq_model not in SCRIBOSEQ_MODELS:
        raise ValueError(f"scriboseq_model must be one of {SCRIBOSEQ_MODELS}.")
    if "D" in normalized_modules and single_cell_assay == "scriboseq" and scriboseq_model == "v2":
        legacy_only = {
            "train_phase1": train_phase1,
            "train_phase2": train_phase2,
            "phase1_checkpoint": phase1_checkpoint,
            "phase2_checkpoint": phase2_checkpoint,
            "phase0_split_csv": phase0_split_csv,
            "phase1_split_csv": phase1_split_csv,
            "phase2_split_csv": phase2_split_csv,
            "use_bundled_cell_embeddings": use_bundled_cell_embeddings,
        }
        given = [name for name, value in legacy_only.items() if value]
        if given:
            raise ValueError(
                f"{', '.join(given)} only apply to the legacy single-cell workflow; pass scriboseq_model='legacy' "
                "(--scriboseq-model legacy) or use single_cell_split_csv / phase0_checkpoint for model v2."
            )
    summary: dict[str, object] = {}

    if "A" in normalized_modules:
        summary["A"] = run_bulk_module(
            species=species,
            task="known",
            condition_name=condition,
            output_dir=output_root / "module_a",
            seed=seed,
            device_name=device_name,
            data_root=data_root,
            model_root=model_root,
            split_csv=bulk_known_split_csv,
            expression_col=bulk_expression_col,
            target_col=bulk_target_col,
            pause_col=bulk_pause_col,
            use_pause=use_bulk_pause,
            train=bulk_train,
            max_epochs=bulk_max_epochs,
            patience=bulk_patience,
            learning_rate=bulk_learning_rate,
            target_median_from_train=bulk_target_median_from_train,
            allow_full_pickle=allow_full_pickle,
        )
    if "B" in normalized_modules:
        summary["B"] = run_bulk_module(
            species=species,
            task="unknown",
            condition_name=condition,
            output_dir=output_root / "module_b",
            seed=seed,
            device_name=device_name,
            data_root=data_root,
            model_root=model_root,
            split_csv=bulk_unknown_split_csv,
            expression_col=bulk_expression_col,
            target_col=bulk_target_col,
            pause_col=bulk_pause_col,
            use_pause=use_bulk_pause,
            train=bulk_train,
            max_epochs=bulk_max_epochs,
            patience=bulk_patience,
            learning_rate=bulk_learning_rate,
            target_median_from_train=bulk_target_median_from_train,
            allow_full_pickle=allow_full_pickle,
        )
    if "C" in normalized_modules:
        # Use the Module A model of this run only if Module A trained one now; a model.pth left in the output folder
        # by an earlier run (other species, columns or split) is never reused. Otherwise the bundled checkpoint is used.
        module_a_summary = summary.get("A") if isinstance(summary.get("A"), dict) else {}
        trained_checkpoint = (module_a_summary.get("training") or {}).get("trained_checkpoint")
        bulk_checkpoint_path = Path(trained_checkpoint) if trained_checkpoint else None
        summary["C"] = run_ppi_refinement(
            species=species,
            condition_name=condition,
            output_dir=output_root / "module_c",
            seed=seed,
            device_name=device_name,
            bulk_checkpoint_path=bulk_checkpoint_path,
            data_root=data_root,
            model_root=model_root,
            expression_col=bulk_expression_col,
            target_col=bulk_target_col,
            pause_col=bulk_pause_col,
            use_pause=use_bulk_pause,
            edge_max_epochs=edge_max_epochs,
            edge_patience=edge_patience,
            add_threshold=ppi_add_threshold,
            remove_threshold=ppi_remove_threshold,
            # H4: the bundled classifier only fits the bundled bulk model; a newly trained Module A model needs its own
            train_edge_classifier=train_edge_classifier or bulk_checkpoint_path is not None,
            edge_checkpoint_path=edge_checkpoint_path,
            candidate_edge_csv=candidate_edge_csv,
            skip_candidate_inference=skip_candidate_inference,
            allow_full_pickle=allow_full_pickle,
        )
    if "D" in normalized_modules and single_cell_assay == "scrnaseq":
        module_d_dir = output_root / "module_d"
        explicit = {
            "phase0": list(rnaseq_phase0_args or []),
            "phase12": list(rnaseq_phase12_args or []),
            "phase3": list(rnaseq_phase3_args or []),
        }
        forwarded = {
            step: explicit[step]
            or default_scrnaseq_args(
                step,
                output_dir=module_d_dir,
                bundle_dir=scrnaseq_bundle_dir,
                ppi_path=scrnaseq_ppi_path,
                truth_csv=nanospins_truth_csv,
                mapping_xlsx=nanospins_mapping_xlsx,
                seed=seed,
                device=device_name or "auto",
                protein_split_csv=scrnaseq_protein_split_csv,
            )
            for step in ("phase0", "phase12", "phase3")
        }
        if not any("--protein-split-csv" in step_args for step_args in forwarded.values()):
            warnings.warn(SCRNASEQ_NO_PROTEIN_SPLIT_WARNING, RuntimeWarning, stacklevel=2)
        run_scrnaseq_phase0(forwarded["phase0"])
        run_scrnaseq_phase12(forwarded["phase12"])
        run_scrnaseq_phase3(forwarded["phase3"])
        summary["D"] = {
            "assay": "scrnaseq",
            "steps": ["phase0", "phase12", "phase3"],
            "output_dir": str(module_d_dir.expanduser().resolve()),
            "forwarded_args": forwarded,
        }
    elif "D" in normalized_modules and scriboseq_model == "v2":
        summary["D"] = run_scriboseq_v2_module(
            output_dir=output_root / "module_d",
            seed=seed,
            device_name=device_name,
            data_root=data_root,
            model_root=model_root,
            split_csv=single_cell_split_csv,
            phase0_checkpoint=phase0_checkpoint,
            phase2_seeds=phase2_seeds,
            n_neighbors=phase2_n_neighbors,
            n_pcs=phase2_n_pcs,
            graph_seed=graph_seed,
            deviation_lambda=deviation_lambda,
            translatome_csv=translatome_csv,
            head_mode=head_mode,
        )
    elif "D" in normalized_modules:
        summary["D"] = run_single_cell_transfer(
            output_dir=output_root / "module_d",
            seed=seed,
            device_name=device_name,
            data_root=data_root,
            model_root=model_root,
            train_phase0=train_phase0,
            train_phase1=train_phase1,
            train_phase2=train_phase2,
            phase1_checkpoint=phase1_checkpoint,
            phase2_checkpoint=phase2_checkpoint,
            phase0_split_csv=phase0_split_csv,
            phase1_split_csv=phase1_split_csv,
            phase2_split_csv=phase2_split_csv,
            use_bundled_cell_embeddings=use_bundled_cell_embeddings,
            phase2_n_neighbors=phase2_n_neighbors,
            phase2_n_pcs=phase2_n_pcs,
            phase2_selection_metric=phase2_selection_metric,
            legacy_split_seed=legacy_split_seed,
            allow_full_pickle=allow_full_pickle,
        )

    return summary
