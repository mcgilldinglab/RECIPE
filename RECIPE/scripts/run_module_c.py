from __future__ import annotations

import argparse
import json

from _bootstrap import add_src_to_path

add_src_to_path()

from recipe.ppi_workflow import run_ppi_refinement
from recipe.utils import json_sanitize


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run RECIPE module C: PPI refinement.")
    parser.add_argument("--species", choices=("human", "mouse"), default="mouse")
    parser.add_argument("--condition", default="KD", help="Condition name, for example NC or KD.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bulk-checkpoint-path", default=None)
    parser.add_argument("--data-root", default=None, help="Directory containing RECIPE data subfolders.")
    parser.add_argument("--model-root", default=None, help="Directory containing RECIPE checkpoint subfolders.")
    parser.add_argument("--reference-csv", default=None, help="Bulk reference CSV used by the known-protein model.")
    parser.add_argument("--sequence-npy", default=None, help="Sequence embedding NPY used by the known-protein model.")
    parser.add_argument("--ppi-csv", default=None, help="Known PPI adjacency CSV.")
    parser.add_argument("--coexpression-csv", default=None, help="Optional coexpression CSV for edge-score summaries.")
    parser.add_argument(
        "--input-col",
        "--expression-col",
        dest="expression_col",
        default=None,
        help="Input signal column, for example RNA-seq, Ribo-seq, or another transcript-level feature.",
    )
    parser.add_argument("--target-col", default=None, help="Protein abundance target column.")
    parser.add_argument("--pause-col", default=None, help="Pausing-count column.")
    parser.add_argument("--no-pause", action="store_true", help="Use zero pausing features when no pausing column is available.")
    parser.add_argument("--edge-max-epochs", type=int, default=30)
    parser.add_argument("--edge-patience", type=int, default=5, help="Early-stopping patience on the held-out pairs.")
    parser.add_argument("--edge-batch-size", type=int, default=8192)
    parser.add_argument("--edge-learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--edge-val-fraction",
        type=float,
        default=0.1,
        help=(
            "Fraction of input pairs held out from classifier training for early stopping (0 = none); also the "
            "early-stopping fraction of the held-out evaluation."
        ),
    )
    parser.add_argument(
        "--edge-test-fraction",
        type=float,
        default=0.1,
        help=(
            "Fraction of input pairs used as test pairs in the held-out evaluation (removed from the graph before the "
            "node embeddings are computed, as are the early-stopping pairs)."
        ),
    )
    parser.add_argument(
        "--skip-edge-evaluation",
        action="store_true",
        help="With --train-edge-classifier: skip the held-out evaluation (test AUROC/AUPRC and degree-product baseline).",
    )
    parser.add_argument("--negative-ratio", type=float, default=1.0, help="Negative pairs per positive pair.")
    parser.add_argument(
        "--pair-encoding",
        choices=("add", "concat"),
        default="add",
        help="Pair encoding of the classifier: add (h_i + h_j, revised manuscript) or concat (first release).",
    )
    parser.add_argument(
        "--train-edge-classifier",
        action="store_true",
        help=(
            "Retrain the PPI edge classifier instead of loading the bundled checkpoint. Required with a bulk checkpoint "
            "other than the one the classifier was trained on."
        ),
    )
    parser.add_argument("--edge-checkpoint-path", default=None, help="Optional PPI edge-classifier checkpoint.")
    parser.add_argument(
        "--candidate-edge-csv",
        default=None,
        help="Optional precomputed candidate-edge CSV with node1/node2 or source/target columns.",
    )
    parser.add_argument(
        "--skip-candidate-inference",
        action="store_true",
        help="Score known PPI edges and save embeddings without running all-pairs candidate inference.",
    )
    parser.add_argument(
        "--add-threshold",
        type=float,
        default=0.97,
        help="Add pairs outside the input network with symmetric score above this value (revised manuscript: 0.97).",
    )
    parser.add_argument(
        "--remove-threshold",
        type=float,
        default=0.2,
        help="Remove input interactions with symmetric score below this value (revised manuscript: 0.2).",
    )
    parser.add_argument("--export-score-matrix", action="store_true")
    parser.add_argument(
        "--allow-full-pickle",
        action="store_true",
        help="Allow unpickling a checkpoint outside the bundled models directory that stores a whole Python object "
        "(weights_only=False can run arbitrary code; use only for trusted files).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = run_ppi_refinement(
        species=args.species,
        condition_name=args.condition,
        output_dir=args.output_dir,
        seed=args.seed,
        device_name=args.device,
        bulk_checkpoint_path=args.bulk_checkpoint_path,
        edge_max_epochs=args.edge_max_epochs,
        edge_patience=args.edge_patience,
        edge_batch_size=args.edge_batch_size,
        edge_learning_rate=args.edge_learning_rate,
        edge_val_fraction=args.edge_val_fraction,
        edge_test_fraction=args.edge_test_fraction,
        evaluate_edge_classifier=not args.skip_edge_evaluation,
        negative_ratio=args.negative_ratio,
        pair_encoding=args.pair_encoding,
        train_edge_classifier=args.train_edge_classifier,
        edge_checkpoint_path=args.edge_checkpoint_path,
        allow_full_pickle=args.allow_full_pickle,
        candidate_edge_csv=args.candidate_edge_csv,
        skip_candidate_inference=args.skip_candidate_inference,
        add_threshold=args.add_threshold,
        remove_threshold=args.remove_threshold,
        export_score_matrix=args.export_score_matrix,
        data_root=args.data_root,
        model_root=args.model_root,
        reference_csv=args.reference_csv,
        sequence_npy=args.sequence_npy,
        ppi_csv=args.ppi_csv,
        coexpression_csv=args.coexpression_csv,
        expression_col=args.expression_col,
        target_col=args.target_col,
        pause_col=args.pause_col,
        use_pause=not args.no_pause,
    )
    print(json.dumps(json_sanitize(summary), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
