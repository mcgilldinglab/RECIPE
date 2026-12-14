# Module D scRNA-seq Phase Scripts

These scripts implement the Module D scRNA-seq branch:

- `train_phase0_ensmusp_pseudobulk_raw_bulkprot.py`: phase0 bulk module using pseudo-bulk RNA and bulk protein.
- `train_phase12_ensmusp_scRNA_bulkprot.py`: phase12 cell-split RNA pseudo-bulk/cell-graph training and phase2 hidden-cache export.
- `train_phase3_ensmusp_nanospins_matched.py`: phase3 nanoSPINS matched single-cell protein training.
- `plot_phase3_c10_svec_test_scatter.py`: phase3 C10/SVEC held-out and cross-condition plot reproduction from archived nanoSPINS checkpoints.

Run them through `scripts/run_module_d.py --assay scrnaseq` so the public entry point is consistent with the rest of RECIPE. All data locations must be passed explicitly; these scripts do not contain local absolute-path defaults.

All three training scripts take `--protein-split-csv` (columns `protein_id`, `split` in train/val/test; one row per protein of
the bundle order), and `run_module_d.py --scrnaseq-protein-split-csv` passes the same file to every phase. With it, phase 0, phase
12 and phase 3 share one protein split: phase 12 trains on the training proteins only and evaluates the val/test proteins on the
val/test cells, so test proteins are never a training target. Without it (default, first-release behaviour) each phase draws its
own split and phase 12 splits only cells, so the phase-12 `test_metrics` are within-protein consistency, not held-out estimates;
the scripts print a warning. Proteins of the bundle order missing from an input table are reported with counts (phase 0) and
non-finite single-cell expression is reported and set to 0 (phase 12) instead of being filled silently.
