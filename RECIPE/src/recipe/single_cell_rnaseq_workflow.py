from __future__ import annotations

import argparse
import importlib.util
import shlex
import sys
from pathlib import Path
from types import ModuleType
from typing import Sequence


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
RNASEQ_SCRIPT_DIR = PACKAGE_ROOT / "scripts" / "rnaseq"
PHASE0_SCRIPT = RNASEQ_SCRIPT_DIR / "train_phase0_ensmusp_pseudobulk_raw_bulkprot.py"
PHASE12_SCRIPT = RNASEQ_SCRIPT_DIR / "train_phase12_ensmusp_scRNA_bulkprot.py"
PHASE3_SCRIPT = RNASEQ_SCRIPT_DIR / "train_phase3_ensmusp_nanospins_matched.py"
PHASE3_C10_SVEC_SCATTER_SCRIPT = RNASEQ_SCRIPT_DIR / "plot_phase3_c10_svec_test_scatter.py"

BULK_MODULE_STEP = "Bulk Module"
RNASEQ_PSEUDOBULK_FINETUNING_STEP = "Phase 12: RNA-seq Pseudo-Bulk/Cell-Graph Finetuning"
SINGLE_CELL_PROTEIN_FINETUNING_STEP = "Phase 3: nanoSPINS Single-Cell Protein Finetuning"
PHASE3_C10_SVEC_SCATTER_STEP = "Phase 3: C10/SVEC Scatter Reproduction"


def _load_script_module(script_path: Path) -> ModuleType:
    module_name = f"recipe_wrapped_{script_path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load workflow script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    previous_module = sys.modules.get(module_name)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        if previous_module is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous_module
        raise
    return module


def _normalize_script_args(script_args: Sequence[str] | None) -> list[str]:
    args = list(script_args or [])
    if args and args[0] == "--":
        return args[1:]
    return args


def _run_script_main(script_path: Path, script_args: Sequence[str] | None = None) -> None:
    args = _normalize_script_args(script_args)
    if not script_path.exists():
        raise FileNotFoundError(f"Missing scRNA-seq workflow script: {script_path}")
    module = _load_script_module(script_path)
    if not hasattr(module, "main"):
        raise AttributeError(f"{script_path} does not define a main() entry point.")

    original_argv = sys.argv[:]
    sys.argv = [str(script_path), *args]
    try:
        module.main()
    finally:
        sys.argv = original_argv


def run_phase0(script_args: Sequence[str] | None = None) -> None:
    _run_script_main(PHASE0_SCRIPT, script_args)


def run_phase12(script_args: Sequence[str] | None = None) -> None:
    _run_script_main(PHASE12_SCRIPT, script_args)


def run_phase3(script_args: Sequence[str] | None = None) -> None:
    _run_script_main(PHASE3_SCRIPT, script_args)


def run_phase3_c10_svec_scatter(script_args: Sequence[str] | None = None) -> None:
    _run_script_main(PHASE3_C10_SVEC_SCATTER_SCRIPT, script_args)


SCRNASEQ_NO_PROTEIN_SPLIT_WARNING = (
    "scRNA-seq Module D runs without --protein-split-csv: phase 0 draws its own protein split, phase 12 splits only "
    "cells (train, val and test graphs hold the same proteins with the same bulk labels) and phase 3 draws another "
    "protein split, so the phase-12 test_metrics are within-protein consistency, not a held-out estimate, and phase-3 "
    "test proteins were phase-12 targets. Pass one protein split CSV (protein_id,split) to every phase for held-out results."
)


def _resolve_required(value: str | Path | None, option: str) -> str:
    if value is None:
        raise ValueError(f"{option} is required for the scRNA-seq workflow.")
    return str(Path(value).expanduser().resolve())


def default_scrnaseq_args(
    step: str,
    output_dir: str | Path,
    bundle_dir: str | Path | None,
    ppi_path: str | Path | None = None,
    truth_csv: str | Path | None = None,
    mapping_xlsx: str | Path | None = None,
    seed: int = 12,
    device: str = "auto",
    protein_split_csv: str | Path | None = None,
) -> list[str]:
    """Default arguments of one scRNA-seq Module D step (phase0, phase12 or phase3). The phases are chained through
    ``output_dir``: phase 12 reads ``phase0/summary.json`` and ``phase0/best_model.pth``, phase 3 reads
    ``phase2_hidden_cache``. ``protein_split_csv`` (protein_id,split) is passed to every phase when given."""
    output_root = Path(output_dir).expanduser().resolve()
    bundle = _resolve_required(bundle_dir, "--scrnaseq-bundle-dir")
    split_args = ["--protein-split-csv", _resolve_required(protein_split_csv, "--protein-split-csv")] if protein_split_csv else []
    if step == "phase0":
        return [
            "--bundle-dir", bundle,
            "--ppi-path", _resolve_required(ppi_path, "--scrnaseq-ppi-path"),
            "--output-dir", str(output_root / "phase0"),
            "--seed", str(seed),
            "--device", str(device),
            *split_args,
        ]
    if step == "phase12":
        phase0_dir = output_root / "phase0"
        return [
            "--bundle-dir", bundle,
            "--phase0-summary", str(phase0_dir / "summary.json"),
            "--phase0-model", str(phase0_dir / "best_model.pth"),
            "--ppi-path", _resolve_required(ppi_path, "--scrnaseq-ppi-path"),
            "--output-root", str(output_root / "phase12"),
            "--seed", str(seed),
            "--device", str(device),
            *split_args,
        ]
    if step == "phase3":
        return [
            "--bundle-dir", bundle,
            "--hidden-cache-root", str(output_root / "phase2_hidden_cache"),
            "--truth-csv", _resolve_required(truth_csv, "--nanospins-truth-csv"),
            "--mapping-xlsx", _resolve_required(mapping_xlsx, "--nanospins-mapping-xlsx"),
            "--output-root", str(output_root / "phase3"),
            "--seed", str(seed),
            "--device", str(device),
            *split_args,
        ]
    raise ValueError(f"Unsupported scRNA-seq workflow step: {step}")


def run_scrnaseq_workflow(
    bulk_module_args: Sequence[str] | None = None,
    phase1_rnaseq_pseudo_bulk_finetuning_args: Sequence[str] | None = None,
    phase2_single_cell_protein_finetuning_args: Sequence[str] | None = None,
    *,
    phase0_args: Sequence[str] | None = None,
    phase12_args: Sequence[str] | None = None,
    phase3_args: Sequence[str] | None = None,
) -> None:
    run_phase0(bulk_module_args if bulk_module_args is not None else phase0_args)
    run_phase12(
        phase1_rnaseq_pseudo_bulk_finetuning_args
        if phase1_rnaseq_pseudo_bulk_finetuning_args is not None
        else phase12_args
    )
    run_phase3(
        phase2_single_cell_protein_finetuning_args
        if phase2_single_cell_protein_finetuning_args is not None
        else phase3_args
    )


def run_phase023(
    bulk_module_args: Sequence[str] | None = None,
    phase1_rnaseq_pseudo_bulk_finetuning_args: Sequence[str] | None = None,
    phase2_single_cell_protein_finetuning_args: Sequence[str] | None = None,
    *,
    phase0_args: Sequence[str] | None = None,
    phase12_args: Sequence[str] | None = None,
    phase3_args: Sequence[str] | None = None,
) -> None:
    run_scrnaseq_workflow(
        bulk_module_args=bulk_module_args,
        phase1_rnaseq_pseudo_bulk_finetuning_args=phase1_rnaseq_pseudo_bulk_finetuning_args,
        phase2_single_cell_protein_finetuning_args=phase2_single_cell_protein_finetuning_args,
        phase0_args=phase0_args,
        phase12_args=phase12_args,
        phase3_args=phase3_args,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Unified RNA-seq single-cell workflow wrapper for the current ENSMUSP pipeline. "
            "This workflow keeps the training logic in the original bulk module / "
            "RNA-seq pseudo-bulk finetuning / single-cell protein finetuning "
            "scripts and centralizes entry points under RECIPE."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    phase0_parser = subparsers.add_parser("phase0", help=f"Run {BULK_MODULE_STEP}.")
    phase0_parser.add_argument("script_args", nargs=argparse.REMAINDER, help=f"Args forwarded to {BULK_MODULE_STEP}.")

    phase12_parser = subparsers.add_parser("phase12", help=f"Run {RNASEQ_PSEUDOBULK_FINETUNING_STEP}.")
    phase12_parser.add_argument(
        "script_args",
        nargs=argparse.REMAINDER,
        help=f"Args forwarded to {RNASEQ_PSEUDOBULK_FINETUNING_STEP}.",
    )

    phase3_parser = subparsers.add_parser("phase3", help=f"Run {SINGLE_CELL_PROTEIN_FINETUNING_STEP}.")
    phase3_parser.add_argument(
        "script_args",
        nargs=argparse.REMAINDER,
        help=f"Args forwarded to {SINGLE_CELL_PROTEIN_FINETUNING_STEP}.",
    )

    scatter_parser = subparsers.add_parser(
        "phase3_c10_svec_scatter",
        help=f"Run {PHASE3_C10_SVEC_SCATTER_STEP}.",
    )
    scatter_parser.add_argument(
        "script_args",
        nargs=argparse.REMAINDER,
        help=f"Args forwarded to {PHASE3_C10_SVEC_SCATTER_STEP}.",
    )

    phase023_parser = subparsers.add_parser(
        "scrnaseq_workflow",
        aliases=["phase023"],
        help=(
            f"Run {BULK_MODULE_STEP}, {RNASEQ_PSEUDOBULK_FINETUNING_STEP}, "
            f"and {SINGLE_CELL_PROTEIN_FINETUNING_STEP} sequentially."
        ),
    )
    phase023_parser.add_argument(
        "--bulk-module-args",
        default="",
        help=f"Shell-style argument string forwarded to {BULK_MODULE_STEP}.",
    )
    phase023_parser.add_argument(
        "--phase1-rnaseq-pseudo-bulk-finetuning-args",
        default="",
        help=f"Shell-style argument string forwarded to {RNASEQ_PSEUDOBULK_FINETUNING_STEP}.",
    )
    phase023_parser.add_argument(
        "--phase2-single-cell-protein-finetuning-args",
        default="",
        help=f"Shell-style argument string forwarded to {SINGLE_CELL_PROTEIN_FINETUNING_STEP}.",
    )
    phase023_parser.add_argument(
        "--phase0-args",
        default="",
        help=f"Deprecated alias for --bulk-module-args.",
    )
    phase023_parser.add_argument(
        "--phase12-args",
        default="",
        help=f"Deprecated alias for --phase1-rnaseq-pseudo-bulk-finetuning-args.",
    )
    phase023_parser.add_argument(
        "--phase3-args",
        default="",
        help=f"Deprecated alias for --phase2-single-cell-protein-finetuning-args.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "phase0":
        run_phase0(args.script_args)
        return
    if args.command == "phase12":
        run_phase12(args.script_args)
        return
    if args.command == "phase3":
        run_phase3(args.script_args)
        return
    if args.command == "phase3_c10_svec_scatter":
        run_phase3_c10_svec_scatter(args.script_args)
        return
    if args.command in {"scrnaseq_workflow", "phase023"}:
        bulk_module_args = (
            args.bulk_module_args if args.bulk_module_args else args.phase0_args
        )
        phase1_args = (
            args.phase1_rnaseq_pseudo_bulk_finetuning_args
            if args.phase1_rnaseq_pseudo_bulk_finetuning_args
            else args.phase12_args
        )
        phase2_args = (
            args.phase2_single_cell_protein_finetuning_args
            if args.phase2_single_cell_protein_finetuning_args
            else args.phase3_args
        )
        run_scrnaseq_workflow(
            bulk_module_args=shlex.split(bulk_module_args),
            phase1_rnaseq_pseudo_bulk_finetuning_args=shlex.split(phase1_args),
            phase2_single_cell_protein_finetuning_args=shlex.split(phase2_args),
        )
        return
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
