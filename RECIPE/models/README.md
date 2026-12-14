# Model Checkpoints

Pretrained checkpoints used by the default workflows are included in this directory and tracked with Git LFS. After cloning, run:

```bash
git lfs pull
```

Bundled checkpoints:

- `bulk/human_known_seed12.pth`: human known-protein bulk model of the revised manuscript (Figure 2, seed 12), trained on the original network
  `data/networks/human_ppi_unknown.csv` with the corrected inputs, on every protein under NC (rNC2 -> NC3; no held-out proteins, epoch chosen
  by training R²); with the package defaults it gives KD Pearson r 0.959 and R² 0.884 on all 7,132 proteins. Its `recipe_metadata` records
  this (`split.scheme = all_nodes`), so Module A reports val/test metrics on a split as `condition_transfer` (KD) or `in_sample` (NC).
- `bulk/human_known_seed12_strictppi.pth`: the first-release human known-protein model, trained on the strict STRING network
  `data/networks/human_ppi_known.csv` (kept for comparison; pass it with `--checkpoint-path` together with `--ppi-csv data/networks/human_ppi_known.csv`).
- `bulk/human_unknown_seed0.pth`: human unknown-protein bulk model.
- `bulk/mouse_known_seed7.pth`: mouse known-protein bulk model of the revised manuscript (Figure 2, seed 7), trained with the corrected
  KD pausing column of `data/bulk/mouse_reference.csv`, on every protein under NC as the human model (recorded in `recipe_metadata`); with
  the package defaults it gives KD Pearson r 0.943 and R² 0.889 on all 7,594 proteins.
- `bulk/mouse_known_seed5.pth`: the first-release mouse known-protein model (trained with the uncorrected KD pausing column).
- `bulk/mouse_unknown_seed1.pth`: mouse unknown-protein bulk model.
- `ppi/human_edge_classifier.pth`, `ppi/mouse_edge_classifier.pth`: the default edge classifiers used by Module C
  without `--train-edge-classifier`, trained with the revised Module C procedure
  (`scripts/run_module_c.py --condition KD --seed 12 --train-edge-classifier`; additive pair encoding h_i + h_j,
  negatives drawn uniformly from non-interacting pairs, 10% of the input interactions held out for early stopping).
  Each fits only the bulk model it was trained on (recorded as `bulk_state_fingerprint`; Module C refuses another bulk model).
  Human: `bulk/human_known_seed12.pth` on `data/networks/human_ppi_unknown.csv`; mouse: `bulk/mouse_known_seed7.pth` on
  `data/networks/mouse_ppi_known.csv`. Held-out evaluation (`metadata.heldout_evaluation`; 10% test pairs removed from the graph
  before the embeddings are computed, separate early-stopping pairs, one negative per positive): test AUROC 0.786 / AUPRC 0.794
  (human) and 0.821 / 0.821 (mouse); a degree-product baseline on the same pairs gives 0.779 / 0.786 and 0.820 / 0.815, so most of
  the ranking of input interactions against uniform random pairs is explained by node degree. The AUROC on the early-stopping pairs
  (0.790 human, 0.827 mouse) is optimistic. At add > 0.97 / remove < 0.2: human 13,875 added and 77,094 removed interactions, mouse
  21,497 added and 62,249 removed. Training, evaluation and the all-pairs scan took about 6 minutes on one CPU.
- `ppi/human_edge_classifier_strictppi.pth`: first-release human edge classifier (strict network,
  `bulk/human_known_seed12_strictppi.pth`; pair encoding concat(h_i, h_j), MLP 64-32-1 with a sigmoid output).
- `ppi/mouse_edge_classifier_firstrelease.pth`: first-release mouse edge classifier (`bulk/mouse_known_seed5.pth`; same
  concatenation architecture). The package averages both pair orders when scoring the first-release classifiers and
  prints a warning.
- `single_cell/bulk_self_learning.pth`: Module D phase0 initialization checkpoint.
- `single_cell/bulk_self_learning_full.pth`: full phase0 self-learning checkpoint.
- `single_cell/pseudobulk_finetuned.pth`: phase1 pseudobulk fine-tuned checkpoint.
- `single_cell/cell_graph_seed12.pth`: phase2 cell-graph checkpoint.
- `single_cell/seed7_phase1_pseudobulk_model.pth`: archived phase1 checkpoint used to reproduce the scRibo-seq Module D `seed7_npcs20_k7_all_labeled` run.
- `single_cell/seed7_npcs20_k7_phase2_rsc_model.pth`: archived phase2 `RSCHead` checkpoint from the scRibo-seq Module D `seed7_npcs20_k7_all_labeled` run.

Modules A and B use the bulk checkpoints unless `--train` is passed or a different `--checkpoint-path` is provided. Module C uses the bundled PPI edge-classifier checkpoint unless `--train-edge-classifier` is passed; use `--edge-checkpoint-path` to override it. Module D `--assay scriboseq` uses the phase0, phase1, and phase2 single-cell checkpoints by default unless the matching `--train-phase*` flag is passed. Module D `--assay scrnaseq` writes its phase3 checkpoint as `phase3/models/phase3_nanospins_best.pth` under the requested output root.

All checkpoints are loaded with `torch.load(weights_only=True)` first. Three bundled files store whole pickled Python objects
rather than plain tensors (`ppi/human_edge_classifier_strictppi.pth`, `ppi/mouse_edge_classifier_firstrelease.pth`,
`single_cell/bulk_self_learning_full.pth`); they are unpickled (with a warning) only because they lie inside this directory (or the
configured `RECIPE_MODEL_ROOT`). Any other checkpoint that needs full unpickling, for example a copy of these files elsewhere, is
refused unless `--allow-full-pickle` (Python: `allow_full_pickle=True`) is given, because unpickling can run arbitrary code. All
other bundled checkpoints are plain tensors.
