from __future__ import annotations

import argparse
import json
import shlex

from _bootstrap import add_src_to_path

add_src_to_path()

from recipe.pipeline import run_recipe_pipeline
from recipe.utils import json_sanitize


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run multiple RECIPE modules.")
    parser.add_argument("--modules", default="A,B,C,D")
    parser.add_argument("--species", choices=("human", "mouse"), default="mouse")
    parser.add_argument("--condition", default="KD", help="Condition name, for example NC or KD.")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", default=None, help="Directory containing RECIPE data subfolders.")
    parser.add_argument("--model-root", default=None, help="Directory containing RECIPE checkpoint subfolders.")
    parser.add_argument("--bulk-unknown-split-csv", default=None)
    parser.add_argument("--bulk-known-split-csv", default=None)
    parser.add_argument(
        "--bulk-input-col",
        "--bulk-expression-col",
        dest="bulk_expression_col",
        default=None,
        help="Bulk input signal column, for example RNA-seq, Ribo-seq, or another transcript-level feature.",
    )
    parser.add_argument("--bulk-target-col", default=None, help="Bulk protein abundance target column.")
    parser.add_argument("--bulk-pause-col", default=None, help="Bulk pausing-count column.")
    parser.add_argument("--no-bulk-pause", action="store_true", help="Use zero pausing features for bulk modules.")
    parser.add_argument("--bulk-train", action="store_true", help="Force bulk model training for modules A/B.")
    parser.add_argument("--bulk-max-epochs", type=int, default=3000)
    parser.add_argument("--bulk-patience", type=int, default=200)
    parser.add_argument("--bulk-learning-rate", type=float, default=7e-2)
    parser.add_argument("--edge-max-epochs", type=int, default=30)
    parser.add_argument("--edge-patience", type=int, default=5)
    parser.add_argument("--ppi-add-threshold", type=float, default=0.97)
    parser.add_argument("--ppi-remove-threshold", type=float, default=0.2)
    parser.add_argument("--train-edge-classifier", action="store_true")
    parser.add_argument("--edge-checkpoint-path", default=None)
    parser.add_argument("--candidate-edge-csv", default=None)
    parser.add_argument("--skip-candidate-inference", action="store_true")
    parser.add_argument("--train-phase0", action="store_true")
    parser.add_argument("--train-phase1", action="store_true")
    parser.add_argument("--train-phase2", action="store_true")
    parser.add_argument(
        "--single-cell-assay",
        choices=("scriboseq", "scrnaseq"),
        default="scriboseq",
        help="Module D input assay. scriboseq: model v2 (default) or --scriboseq-model legacy (phase0/phase1/phase2); "
        "scrnaseq: phase0/phase12/phase3.",
    )
    parser.add_argument("--phase1-checkpoint", default=None)
    parser.add_argument("--phase2-checkpoint", default=None)
    parser.add_argument("--phase0-split-csv", default=None)
    parser.add_argument("--phase1-split-csv", default=None)
    parser.add_argument("--phase2-split-csv", default=None)
    parser.add_argument("--use-bundled-cell-embeddings", action="store_true")
    parser.add_argument(
        "--phase2-n-neighbors",
        "--phase2-k",
        dest="phase2_n_neighbors",
        type=int,
        default=3,
        help="KNN size for the scRibo-seq Module D phase2 shared cell graph.",
    )
    parser.add_argument("--phase2-n-pcs", type=int, default=50)
    parser.add_argument(
        "--phase2-selection-metric",
        choices=("train_loss", "train_r2", "val_loss", "val_r2"),
        default="val_r2",
    )
    parser.add_argument(
        "--bulk-target-median-from-train",
        action="store_true",
        help="Modules A/B: compute the median of the target scaling over training nodes only (default: all rows of the "
        "reference table, which include test rows; a minor leak kept as default so the bundled checkpoints reproduce).",
    )
    parser.add_argument(
        "--allow-full-pickle",
        action="store_true",
        help="Allow unpickling checkpoints outside the bundled models directory that store a whole Python object "
        "(can run arbitrary code; trusted files only).",
    )
    sc = parser.add_argument_group("Module D, scRibo-seq")
    sc.add_argument(
        "--scriboseq-model",
        choices=("v2", "legacy"),
        default="v2",
        help="v2 (default, as run_module_d.py): revised single-cell model with one gene split for every phase. legacy: "
        "first-release phase 0/1/2 workflow, kept to reproduce the original checkpoints; its phase-1/phase-2 test "
        "metrics are not held-out estimates. --train-phase1/2, --phase1/2-checkpoint, --phase0/1/2-split-csv and "
        "--use-bundled-cell-embeddings apply to legacy only.",
    )
    sc.add_argument("--single-cell-split-csv", default=None,
                    help="v2: gene split CSV used by every phase (default data/splits/single_cell_split_rs42.csv).")
    sc.add_argument("--phase0-checkpoint", default=None, help="v2: phase-0 checkpoint trained on the same split (trained if omitted).")
    sc.add_argument("--phase2-seeds", default="15", help="v2: comma-separated phase-2 seeds.")
    sc.add_argument("--graph-seed", type=int, default=42, help="v2: random state of the PCA of the cell graph.")
    sc.add_argument("--deviation-lambda", type=float, default=1.0, help="v2: weight of the Ribo-seq deviation term.")
    sc.add_argument("--translatome-csv", default=None, help="v2: processed translatome; enables the condition module.")
    sc.add_argument("--head-mode", choices=("gene", "cell"), default="gene", help="v2: phase-2 head mode (see run_module_d.py).")
    sc.add_argument(
        "--legacy-split-seed",
        type=int,
        default=42,
        help="legacy: random state of the phase-1/phase-2 gene splits without split CSVs (default 42, as the bundled checkpoints).",
    )
    rna = parser.add_argument_group("Module D, scRNA-seq (phase 0 -> phase 12 -> phase 3, chained under <output-root>/module_d)")
    rna.add_argument("--scrnaseq-bundle-dir", default=None, help="Prepared scRNA-seq bundle directory.")
    rna.add_argument("--scrnaseq-ppi-path", default=None, help="Numeric PPI matrix (CSV or SciPy sparse NPZ).")
    rna.add_argument("--nanospins-truth-csv", default=None, help="Matched nanoSPINS protein measurements.")
    rna.add_argument("--nanospins-mapping-xlsx", default=None, help="nanoSPINS cell-to-sample mapping workbook.")
    rna.add_argument(
        "--scrnaseq-protein-split-csv",
        default=None,
        help="One protein split (protein_id, split) for phases 0, 12 and 3; without it the phase-12 test metrics are not held-out.",
    )
    rna.add_argument("--rnaseq-phase0-args", default="", help="Shell-style args replacing the default scRNA-seq phase0 args.")
    rna.add_argument("--rnaseq-phase12-args", default="", help="Shell-style args replacing the default scRNA-seq phase12 args.")
    rna.add_argument("--rnaseq-phase3-args", default="", help="Shell-style args replacing the default scRNA-seq phase3 args.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    modules = tuple(module.strip() for module in args.modules.split(",") if module.strip())
    summary = run_recipe_pipeline(
        modules=modules,
        output_root=args.output_root,
        species=args.species,
        condition=args.condition,
        seed=args.seed,
        device_name=args.device,
        data_root=args.data_root,
        model_root=args.model_root,
        bulk_unknown_split_csv=args.bulk_unknown_split_csv,
        bulk_known_split_csv=args.bulk_known_split_csv,
        bulk_expression_col=args.bulk_expression_col,
        bulk_target_col=args.bulk_target_col,
        bulk_pause_col=args.bulk_pause_col,
        use_bulk_pause=not args.no_bulk_pause,
        bulk_train=args.bulk_train,
        bulk_max_epochs=args.bulk_max_epochs,
        bulk_patience=args.bulk_patience,
        bulk_learning_rate=args.bulk_learning_rate,
        edge_max_epochs=args.edge_max_epochs,
        edge_patience=args.edge_patience,
        ppi_add_threshold=args.ppi_add_threshold,
        ppi_remove_threshold=args.ppi_remove_threshold,
        train_edge_classifier=args.train_edge_classifier,
        edge_checkpoint_path=args.edge_checkpoint_path,
        candidate_edge_csv=args.candidate_edge_csv,
        skip_candidate_inference=args.skip_candidate_inference,
        train_phase0=args.train_phase0,
        train_phase1=args.train_phase1,
        train_phase2=args.train_phase2,
        single_cell_assay=args.single_cell_assay,
        phase1_checkpoint=args.phase1_checkpoint,
        phase2_checkpoint=args.phase2_checkpoint,
        phase0_split_csv=args.phase0_split_csv,
        phase1_split_csv=args.phase1_split_csv,
        phase2_split_csv=args.phase2_split_csv,
        use_bundled_cell_embeddings=args.use_bundled_cell_embeddings,
        phase2_n_neighbors=args.phase2_n_neighbors,
        phase2_n_pcs=args.phase2_n_pcs,
        phase2_selection_metric=args.phase2_selection_metric,
        rnaseq_phase0_args=shlex.split(args.rnaseq_phase0_args),
        rnaseq_phase12_args=shlex.split(args.rnaseq_phase12_args),
        rnaseq_phase3_args=shlex.split(args.rnaseq_phase3_args),
        scriboseq_model=args.scriboseq_model,
        single_cell_split_csv=args.single_cell_split_csv,
        phase0_checkpoint=args.phase0_checkpoint,
        phase2_seeds=[int(s) for s in args.phase2_seeds.split(",") if s.strip()],
        graph_seed=args.graph_seed,
        deviation_lambda=args.deviation_lambda,
        translatome_csv=args.translatome_csv,
        head_mode=args.head_mode,
        legacy_split_seed=args.legacy_split_seed,
        bulk_target_median_from_train=args.bulk_target_median_from_train,
        allow_full_pickle=args.allow_full_pickle,
        scrnaseq_bundle_dir=args.scrnaseq_bundle_dir,
        scrnaseq_ppi_path=args.scrnaseq_ppi_path,
        nanospins_truth_csv=args.nanospins_truth_csv,
        nanospins_mapping_xlsx=args.nanospins_mapping_xlsx,
        scrnaseq_protein_split_csv=args.scrnaseq_protein_split_csv,
    )
    print(json.dumps(json_sanitize(summary), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
