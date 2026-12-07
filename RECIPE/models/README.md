# Model Checkpoints

Pretrained checkpoints used by the default workflows are included in this directory and tracked with Git LFS. After cloning, run:

```bash
git lfs pull
```

Bundled checkpoints:

- `bulk/human_known_seed12.pth`: human known-protein bulk model of the revised manuscript (Figure 2, seed 12), trained on the original network
  `data/networks/human_ppi_unknown.csv` with the corrected inputs; with the package defaults it gives KD Pearson r 0.959 and R² 0.884 on all
  7,132 proteins.
- `bulk/human_known_seed12_strictppi.pth`: the first-release human known-protein model, trained on the strict STRING network
  `data/networks/human_ppi_known.csv` (kept for comparison; pass it with `--checkpoint-path` together with `--ppi-csv data/networks/human_ppi_known.csv`).
- `bulk/human_unknown_seed0.pth`: human unknown-protein bulk model.
- `bulk/mouse_known_seed7.pth`: mouse known-protein bulk model of the revised manuscript (Figure 2, seed 7), trained with the corrected
  KD pausing column of `data/bulk/mouse_reference.csv`; with the package defaults it gives KD Pearson r 0.943 and R² 0.889 on all 7,594
  proteins.
- `bulk/mouse_known_seed5.pth`: the first-release mouse known-protein model (trained with the uncorrected KD pausing column).
- `bulk/mouse_unknown_seed1.pth`: mouse unknown-protein bulk model.
- `ppi/human_edge_classifier.pth`: human PPI edge classifier trained with `scripts/run_module_c.py` (KD, seed 12) on the current human defaults
  (original network, `bulk/human_known_seed12.pth`).
- `ppi/human_edge_classifier_strictppi.pth`: first-release human edge classifier (strict network, `bulk/human_known_seed12_strictppi.pth`).
- `ppi/mouse_edge_classifier.pth`: mouse PPI edge classifier trained with `scripts/run_module_c.py` (KD, seed 12) on the current mouse
  defaults (`bulk/mouse_known_seed7.pth`, corrected KD pausing).
- `ppi/mouse_edge_classifier_firstrelease.pth`: first-release mouse edge classifier (`bulk/mouse_known_seed5.pth`).
- `single_cell/bulk_self_learning.pth`: Module D phase0 initialization checkpoint.
- `single_cell/bulk_self_learning_full.pth`: full phase0 self-learning checkpoint.
- `single_cell/pseudobulk_finetuned.pth`: phase1 pseudobulk fine-tuned checkpoint.
- `single_cell/cell_graph_seed12.pth`: phase2 cell-graph checkpoint.
- `single_cell/seed7_phase1_pseudobulk_model.pth`: archived phase1 checkpoint used to reproduce the scRibo-seq Module D `seed7_npcs20_k7_all_labeled` run.
- `single_cell/seed7_npcs20_k7_phase2_rsc_model.pth`: archived phase2 `RSCHead` checkpoint from the scRibo-seq Module D `seed7_npcs20_k7_all_labeled` run.

Modules A and B use the bulk checkpoints unless `--train` is passed or a different `--checkpoint-path` is provided. Module C uses the bundled PPI edge-classifier checkpoint unless `--train-edge-classifier` is passed; use `--edge-checkpoint-path` to override it. Module D `--assay scriboseq` uses the phase0, phase1, and phase2 single-cell checkpoints by default unless the matching `--train-phase*` flag is passed. Module D `--assay scrnaseq` writes its phase3 checkpoint as `phase3/models/phase3_nanospins_best.pth` under the requested output root.
