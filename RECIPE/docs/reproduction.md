# Reproduction Commands

Use this page as the canonical command list for reproducing the public RECIPE tasks.

## Clone And Install

```bash
git lfs install
git clone https://github.com/mcgilldinglab/RECIPE.git
cd RECIPE/RECIPE
git lfs pull

conda activate recipe
python -m pip install -e . --no-deps
```

Use the fresh-environment instructions in `installation.md` if PyTorch and PyTorch Geometric are not already installed.

Set these paths for your local checkout. `DATA_ROOT` may point to the repository data directory or to another directory with the same file layout.

```bash
DATA_ROOT="${PWD}/data"
MODEL_ROOT="${PWD}/models"
OUTPUT_ROOT="${PWD}/outputs/reproduce"
```

## Data Preparation

Create derived inputs when needed and check that the reproduction files are present:

```bash
python scripts/prepare_public_data.py \
  --data-root "${DATA_ROOT}" \
  --model-root "${MODEL_ROOT}" \
  --manifest-json "${OUTPUT_ROOT}/data_preparation.json"
```

`data/single_cell/expression_normalized.csv` is the input of the legacy single-cell model. It uses the original gene-specific
normalisation of the first release, not CPM of `expression_raw.csv`, and cannot be regenerated from the raw counts, so no script
overwrites it: `prepare_public_data.py --force-normalize`, `build_single_cell_inputs.py` and `build_all_data.py` write a CPM matrix
to `data/single_cell/expression_cpm.csv` instead (an existing, different output is replaced only with `--overwrite`). The v2 model
reads `expression_raw.csv`.

For the Module C coexpression summary, build the mouse coexpression matrix. This creates a large CSV file under `${DATA_ROOT}/networks/`. The matrix correlates the Ribo-seq columns (`rNC*`, `rKD*`) of the
reference table; the protein target columns (`NC*`, `KD*`) are no longer included (first-release behaviour:
`build_coexpression.py --include-protein-columns`; any column list: `--expression-columns`). It is used only for the Module C
coexpression summary.

```bash
python scripts/prepare_public_data.py \
  --data-root "${DATA_ROOT}" \
  --model-root "${MODEL_ROOT}" \
  --build-mouse-coexpression \
  --manifest-json "${OUTPUT_ROOT}/data_preparation_with_coexpression.json"
```

If the fixed split files need to be regenerated, run:

```bash
python scripts/build_training_splits.py --output-dir "${DATA_ROOT}/splits"
```

The complete data inventory and external download instructions are in [`data.md`](data.md).

## Quick Check

```bash
python scripts/run_smoke_demo.py --device cpu --output-dir outputs/smoke_demo
```

Expected run time: under 1 minute. Expected files:

- `outputs/smoke_demo/predictions.csv`
- `outputs/smoke_demo/embeddings.npy`
- `outputs/smoke_demo/metrics.json`

## Public Task Reproduction

Run commands from the `RECIPE/` package directory.

The bulk and PPI tasks are separated by species:

| Module | Task | Human status | Mouse status |
| --- | --- | --- | --- |
| A | Known bulk protein prediction | Reproducible from GitHub LFS files | Reproducible from GitHub LFS files |
| B | Unknown bulk protein inference | Requires external `data/networks/human_ppi_unknown.csv` | Reproducible from GitHub LFS files |
| C | PPI refinement from known bulk embeddings | Reproducible from GitHub LFS files | Reproducible from GitHub LFS files |
| D | Single-cell transfer | Human HEK293T single-cell workflow | Not used |

### Module A: Bulk Known Protein Prediction

Inputs passed explicitly:

- `${DATA_ROOT}/bulk/mouse_reference.csv`
- `${DATA_ROOT}/bulk/mouse_sequence_known.npy`
- `${DATA_ROOT}/networks/mouse_ppi_known.csv`
- `${DATA_ROOT}/splits/bulk_mouse_known_seed12.csv`
- `${MODEL_ROOT}/bulk/mouse_known_seed7.pth` unless `--train` is used.

```bash
python scripts/run_module_a.py \
  --species mouse \
  --condition KD \
  --seed 12 \
  --device auto \
  --model-root "${MODEL_ROOT}" \
  --reference-csv "${DATA_ROOT}/bulk/mouse_reference.csv" \
  --sequence-npy "${DATA_ROOT}/bulk/mouse_sequence_known.npy" \
  --ppi-csv "${DATA_ROOT}/networks/mouse_ppi_known.csv" \
  --split-csv "${DATA_ROOT}/splits/bulk_mouse_known_seed12.csv" \
  --output-dir "${OUTPUT_ROOT}/module_a_mouse_known"
```

Expected files:

- `${OUTPUT_ROOT}/module_a_mouse_known/predictions.csv`
- `${OUTPUT_ROOT}/module_a_mouse_known/embeddings.npy`
- `${OUTPUT_ROOT}/module_a_mouse_known/metrics.json`
- `${OUTPUT_ROOT}/module_a_mouse_known/model.pth` when `--train` is used or no bundled checkpoint is available.

The bundled known-protein checkpoints are the Figure 2 models: trained on every protein under NC (rNC2 -> NC3) and applied to KD.
Their `recipe_metadata` records this (`split.scheme = all_nodes`), so `metrics.json` reports `training.split_check.status =
condition_transfer` for the KD run above: every val/test protein of `bulk_mouse_known_seed12.csv` was a training protein (under NC),
and the val/test metrics measure transfer to KD on seen proteins, not prediction for held-out proteins. For held-out-protein
metrics on this split, add `--train`.

For the human known-protein run, use the same command with `--species human`, `human_reference.csv`, `human_sequence_known.npy`, `human_ppi_unknown.csv` (the original network; see `docs/data.md`), `bulk_human_known_seed12.csv`, and output directory `${OUTPUT_ROOT}/module_a_human_known`.

### Module B: Bulk Unknown Protein Inference

Inputs passed explicitly:

- `${DATA_ROOT}/bulk/mouse_reference.csv`
- `${DATA_ROOT}/bulk/mouse_sequence_unknown.npy`
- `${DATA_ROOT}/networks/mouse_ppi_unknown.csv`
- `${DATA_ROOT}/splits/bulk_mouse_unknown_seed12.csv`
- `${MODEL_ROOT}/bulk/mouse_unknown_seed1.pth` unless `--train` is used.

```bash
python scripts/run_module_b.py \
  --species mouse \
  --condition KD \
  --seed 12 \
  --device auto \
  --model-root "${MODEL_ROOT}" \
  --reference-csv "${DATA_ROOT}/bulk/mouse_reference.csv" \
  --sequence-npy "${DATA_ROOT}/bulk/mouse_sequence_unknown.npy" \
  --ppi-csv "${DATA_ROOT}/networks/mouse_ppi_unknown.csv" \
  --split-csv "${DATA_ROOT}/splits/bulk_mouse_unknown_seed12.csv" \
  --output-dir "${OUTPUT_ROOT}/module_b_mouse_unknown"
```

Expected files:

- `${OUTPUT_ROOT}/module_b_mouse_unknown/predictions.csv`
- `${OUTPUT_ROOT}/module_b_mouse_unknown/embeddings.npy`
- `${OUTPUT_ROOT}/module_b_mouse_unknown/metrics.json`
- `${OUTPUT_ROOT}/module_b_mouse_unknown/model.pth` when `--train` is used or no bundled checkpoint is available.

The human unknown-protein run uses `human_reference.csv`, `human_sequence_unknown.npy`, `bulk/human_unknown_seed0.pth`, and the externally downloaded `data/networks/human_ppi_unknown.csv` file described in [`data.md`](data.md#external-human-ppi-graph).

### Module C: PPI Refinement

Module C requires a trained known-protein bulk checkpoint. Either use the bundled known-protein checkpoint or run Module A with `--train` first and pass its checkpoint.

Procedure (revised manuscript, Figure 5): the node embeddings of the bulk model are fed to an edge classifier that encodes a protein
pair by the sum of the two embeddings (h_i + h_j), so the score does not depend on the order of the two proteins; scores are reported
as s(i, j) = [C(h_i, h_j) + C(h_j, h_i)] / 2 for unordered pairs. With `--train-edge-classifier` the classifier is trained on the
input interactions in both orders against negatives drawn uniformly from the non-interacting pairs (never a known interaction,
redrawn every batch, never a fixed validation negative); 10% of the input interactions are held out for early stopping
(`--edge-val-fraction`; their AUROC/AUPRC is reported as `early_stopping_metrics` and is optimistic). Before this deployed
classifier is trained, a held-out evaluation is run (`edge_classifier.heldout_evaluation` in `summary.json`; skip it with
`--skip-edge-evaluation`): 10% early-stopping and 10% test pairs (`--edge-test-fraction`) are removed from the graph before the
node embeddings are computed, a separate classifier is trained on the remaining pairs with negatives that exclude the fixed
val/test negatives, and its test AUROC/AUPRC is reported next to a degree-product baseline (log(1 + d_i) + log(1 + d_j)) on the
same pairs. The bulk model itself was trained on the full graph. Each classifier records the bulk model it was trained on
(`bulk_state_fingerprint`); a classifier that records another bulk model is refused (`--train-edge-classifier` trains a matching one). The refined network removes the input interactions with s < 0.2 (`--remove-threshold`)
and adds the pairs outside the input network with s > 0.97 (`--add-threshold`); see [`parameter_selection.md`](parameter_selection.md).
A first-release classifier (concatenated embeddings) can still be passed with `--edge-checkpoint-path`; its scores are symmetrised
in the same way and a warning is printed.

Inputs passed explicitly:

- `${MODEL_ROOT}/bulk/mouse_known_seed7.pth`, or `${OUTPUT_ROOT}/module_a_mouse_known/model.pth` together with `--train-edge-classifier`
- `${MODEL_ROOT}/ppi/mouse_edge_classifier.pth` (fits `mouse_known_seed7.pth` only) unless `--train-edge-classifier` is used. The bundled classifiers were trained with this procedure (additive encoding; see `models/README.md`); the first-release concatenation classifiers are kept as `ppi/human_edge_classifier_strictppi.pth` and `ppi/mouse_edge_classifier_firstrelease.pth`.
- `${DATA_ROOT}/bulk/mouse_reference.csv`
- `${DATA_ROOT}/bulk/mouse_sequence_known.npy`
- `${DATA_ROOT}/networks/mouse_ppi_known.csv`
- `${DATA_ROOT}/networks/mouse_coexpression.csv` if generated during data preparation.

```bash
python scripts/run_module_c.py \
  --species mouse \
  --condition KD \
  --seed 12 \
  --device auto \
  --model-root "${MODEL_ROOT}" \
  --reference-csv "${DATA_ROOT}/bulk/mouse_reference.csv" \
  --sequence-npy "${DATA_ROOT}/bulk/mouse_sequence_known.npy" \
  --ppi-csv "${DATA_ROOT}/networks/mouse_ppi_known.csv" \
  --coexpression-csv "${DATA_ROOT}/networks/mouse_coexpression.csv" \
  --bulk-checkpoint-path "${MODEL_ROOT}/bulk/mouse_known_seed7.pth" \
  --edge-checkpoint-path "${MODEL_ROOT}/ppi/mouse_edge_classifier.pth" \
  --skip-candidate-inference \
  --output-dir "${OUTPUT_ROOT}/module_c_mouse_ppi"
```

For the human PPI run, use `--species human`, `human_reference.csv`, `human_sequence_known.npy`, `human_ppi_unknown.csv`, `${MODEL_ROOT}/bulk/human_known_seed12.pth`, and `${MODEL_ROOT}/ppi/human_edge_classifier.pth`. The first release used the strict network `human_ppi_known.csv` with `bulk/human_known_seed12_strictppi.pth` and `ppi/human_edge_classifier_strictppi.pth`.

The command above is the quick checkpoint-based review run. It scores the input interactions (and reports the removed ones) and writes the node embeddings, but it does not scan all possible gene pairs. To generate the added interactions, remove `--skip-candidate-inference` (about 29 million mouse pairs; a few minutes on one CPU; with `--train-edge-classifier`, training, the held-out evaluation and the scan took about 6 minutes on one CPU for the 2.07 million human input interactions). To reproduce from a precomputed candidate-edge table without rescanning all pairs, pass `--candidate-edge-csv /path/to/candidate_edges.csv`.

Expected files:

- `${OUTPUT_ROOT}/module_c_mouse_ppi/candidate_edges.csv` (added interactions; empty with `--skip-candidate-inference`)
- `${OUTPUT_ROOT}/module_c_mouse_ppi/removed_edges.csv`
- `${OUTPUT_ROOT}/module_c_mouse_ppi/refined_ppi_edges.csv`
- `${OUTPUT_ROOT}/module_c_mouse_ppi/known_edge_scores.csv`
- `${OUTPUT_ROOT}/module_c_mouse_ppi/edge_classifier.pth`
- `${OUTPUT_ROOT}/module_c_mouse_ppi/bulk_node_embeddings.npy`
- `${OUTPUT_ROOT}/module_c_mouse_ppi/summary.json`

### Module D: Single-Cell Transfer

Module D uses a single entry script with two assay options:

- `--assay scriboseq`: use scRibo-seq input to predict single-cell protein abundance.
- `--assay scrnaseq`: use scRNA-seq input to predict single-cell protein abundance.

#### scRibo-seq: revised model (default, `--scriboseq-model v2`)

One gene split (`--split-csv`, default `data/splits/single_cell_split_rs42.csv`) is used by every phase, so the test genes are never a
training label. Phase 0 is trained on that split (or loaded with `--phase0-checkpoint`), fine-tuned on the control (Rich) pseudo-bulk,
and phase 2 combines a gene-level base (OLS on the training genes), GraphSAGE on a within-condition cell-cell graph and each cell's
smoothed Ribo-seq deviation (`recipe/single_cell_v2.py` documents every step). Per-cell input: library-size normalisation and
log2(x / m + 1), m = median of the Rich pseudo-bulk over the bulk-reference genes. Pausing is taken per condition
(`data/pausing/fraction_<condition>_pause.csv`). Use the split seed as `--seed` (phase 0) and `--graph-seed`.

```bash
python scripts/run_module_d.py \
  --assay scriboseq \
  --split-csv "${DATA_ROOT}/splits/single_cell_split_rs42.csv" --seed 42 --graph-seed 42 \
  --phase2-seeds 15,0,8,12,24,48,7,6,123,42 \
  --data-root "${DATA_ROOT}" \
  --model-root "${MODEL_ROOT}" \
  --output-dir "${OUTPUT_ROOT}/module_d_single_cell"
```

What is supervised: only the control-cell (Rich) mean of each gene enters the phase-2 loss, validation and test, so the reported
metrics are pseudo-bulk metrics. By default (`--head-mode gene`) the cell-graph head is collapsed to its control-cell mean per gene,
which leaves the loss and every gene-level metric unchanged; the cell-to-cell variation of the output is then exactly
lambda x the Ribo-seq deviation (`--deviation-lambda`, default 1, a fixed assumption rather than a fitted weight). `--head-mode cell`
keeps the per-cell head output of the first v2 release. Predictions are truncated at 0 (protein abundance cannot be negative).
Phase 0 self-learning keeps the round with the best validation R^2 and stops each fit on the validation loss (PR #7 L1).
Ablations: `--base-features no_ppi` drops the PPI training-neighbour label from the gene-level base; `--deviation-smoothing none` uses
each cell's own input instead of the kNN-smoothed deviation.

Optional condition module for perturbations with a bulk translatome (amino-acid withdrawal, An et al. 2020 AHA translatome): prepare
the table once, then pass it. The module is a ridge regression fitted on the training genes only; the proteins of the downstream
tests (YBX1, PDCD5, CYC1, POMP and the 50 strongest decreases per amino acid) are held out of its targets. Outputs for the Arg3h /
Leu3h cells then describe translational output (synthesis), the quantity of the translatome; control cells and conditions without
a translatome (Arg6h, Leu6h) keep the abundance prediction unchanged. `single_cell_v2/condition_shift.csv` holds the predicted log2
change of translational output per gene separately, and `single_cell_v2_summary.json` (`output_quantities`) states which quantity
each output contains.

```bash
python scripts/prepare_translatome_an2020.py   # writes data/single_cell/translatome_an2020.csv
python scripts/run_module_d.py --assay scriboseq --split-csv "${DATA_ROOT}/splits/single_cell_split_rs42.csv" --seed 42 \
  --translatome-csv "${DATA_ROOT}/single_cell/translatome_an2020.csv" --condition-centring all \
  --data-root "${DATA_ROOT}" --model-root "${MODEL_ROOT}" --output-dir "${OUTPUT_ROOT}/module_d_single_cell"
```

Expected key outputs (`${OUTPUT_ROOT}/module_d_single_cell/`): `phase0/phase0_bulk_self_learning_model.pth`,
`single_cell_v2/phase1_finetuned.pth`, `single_cell_v2/prediction_seed<s>.csv` (cells x genes, log2(protein / median + 1)),
`single_cell_v2/prediction_condition_seed<s>.csv` (with the condition module) and `single_cell_v2/single_cell_v2_summary.json`
(split sizes, fine-tuning, gene-level base, cell graph, per-seed validation / test R^2, between-cell variance share, held-out proteins).
Split 42 is a development split. Before the PR #7 L1 phase-0 fix and the `--head-mode gene` default, it reproduced the earlier
single-split analysis (held-out-gene r of the Rich pseudo-bulk 0.74; cell x gene r with the analysis matrices 0.97-1.00). The
revised Figures 6 a and 7 f use ten other splits (3, 4, 6, 10, 13, 14, 17, 18, 19, 20) x ten phase-2 seeds with the current code
(mean held-out-gene r 0.772; see `revision/FIGURE_INDEX.md`). The first-release model is still available with `--scriboseq-model legacy` and is used by the preset below.

#### scRibo-seq: first-release model (`--scriboseq-model legacy`)

To reproduce the archived scRibo-seq phase2 result named `seed7_npcs20_k7_all_labeled`,
use the packaged preset. This uses the settings of the original
`codex_runs/shared_global_phase2_runner.py` run (seed 7, 20 expression PCs, KNN k=7). The archived run
chose its best checkpoint on the test genes; the preset chooses it on the validation genes (`val_r2`),
because checkpoints and runs must never be selected on test data, so its numbers can differ slightly
from the archived export.

```bash
python scripts/run_module_d.py \
  --assay scriboseq \
  --scriboseq-reproduction-preset seed7_npcs20_k7_all_labeled \
  --data-root "${DATA_ROOT}" \
  --model-root "${MODEL_ROOT}" \
  --output-dir "${OUTPUT_ROOT}/module_d_seed7_npcs20_k7"
```

Expected key outputs:

- `${OUTPUT_ROOT}/module_d_seed7_npcs20_k7/phase2/phase2_summary.json`
- `${OUTPUT_ROOT}/module_d_seed7_npcs20_k7/phase2/phase2_predicted_cell_matrix.csv`
- `${OUTPUT_ROOT}/module_d_seed7_npcs20_k7/phase2/seed7_npcs20_k7_all_labeled_predictions_vs_real.csv`
- `${OUTPUT_ROOT}/module_d_seed7_npcs20_k7/phase2/seed7_npcs20_k7_all_labeled_performance.pdf`

To retrain the phase2 checkpoint instead of loading the archived one, add
`--train-phase2`. Exact retraining also requires the archived
`${MODEL_ROOT}/single_cell/seed7_phase1_pseudobulk_model.pth` checkpoint because
phase2 starts from phase1-derived cell embeddings.

Without split files, the legacy phase-1 and phase-2 gene splits are drawn with `--legacy-split-seed` (default 42, the split of
the bundled checkpoints); `--seed` changes only the phase-0 split and training. These phase-1/phase-2 splits are independent of
phase 0, so their `test_metrics` are not held-out estimates (see "One-Command Pipeline"). `--target-median-from-train` computes the
target scaling median over training genes only (default: the bulk reference table, which includes test genes).

```bash
python scripts/run_module_d.py \
  --assay scrnaseq \
  --scrnaseq-bundle-dir "${SCRNASEQ_BUNDLE_DIR}" \
  --scrnaseq-ppi-path "${SCRNASEQ_PPI_PATH}" \
  --nanospins-truth-csv "${NANOSPINS_TRUTH_CSV}" \
  --nanospins-mapping-xlsx "${NANOSPINS_MAPPING_XLSX}" \
  --seed 0 \
  --device auto \
  --output-dir "${OUTPUT_ROOT}/module_d_scrnaseq"
```

For the scRNA-seq option, set `SCRNASEQ_BUNDLE_DIR`, `SCRNASEQ_PPI_PATH`, `NANOSPINS_TRUTH_CSV`, and `NANOSPINS_MAPPING_XLSX` to the corresponding local inputs before running. The PPI path may be a numeric CSV or SciPy sparse NPZ matrix.

Add `--scrnaseq-protein-split-csv protein_split.csv` (columns `protein_id`, `split` in train/val/test, one row per protein of the
bundle order; `revision/code/scrna_split/make_protein_splits.py` writes such files) to give phase 0, phase 12 and phase 3 the same
protein split, as in the Figure 6 d, e analysis. Phase 12 then trains on the training proteins only, and its val/test graphs hold
the val/test proteins on the val/test cells, so every `test_metrics` is held out by protein. Without the file (the first-release
behaviour, kept as default), each phase draws its own split and phase 12 splits only cells: its train, val and test graphs hold the
same proteins with the same bulk labels, so the phase-12 `test_metrics` measure within-protein consistency, not prediction of
held-out proteins, and the phase-3 test proteins were phase-12 targets. A warning is printed in that case. The phase scripts take
the same file as `--protein-split-csv`.

To reproduce the archived Module D scRNA-seq phase3 C10/SVEC plots, use the
phase3 scatter preset with the archived phase23 output root. The following
command recreates `svec_best_on_svec_test.pdf` and
`svec_model_on_c10_test.pdf`; omit `--scrnaseq-reproduction-scenarios` to
recreate all four C10/SVEC scatter plots. The run is the one with the pre-specified seed
(`--scrnaseq-seed`, default 72, used for both conditions); the script no longer picks the run with the
highest test R². Pass `--scrnaseq-c10-summary` / `--scrnaseq-svec-summary` to use other runs.

```bash
python scripts/run_module_d.py \
  --assay scrnaseq \
  --scrnaseq-reproduction-preset phase3_c10_svec_test_scatter \
  --scrnaseq-phase23-root "${SCRNASEQ_PHASE23_ROOT}" \
  --scrnaseq-bundle-dir "${SCRNASEQ_BUNDLE_DIR}" \
  --nanospins-truth-csv "${NANOSPINS_TRUTH_CSV}" \
  --nanospins-mapping-xlsx "${NANOSPINS_MAPPING_XLSX}" \
  --scrnaseq-reproduction-scenarios svec_best_on_svec_test,svec_model_on_c10_test \
  --device auto \
  --output-dir "${OUTPUT_ROOT}/module_d_scrnaseq_phase3_c10_svec_scatter"
```

This preset selects the best C10 and SVEC phase3 summaries by held-out
`test_metrics.r2` unless `--scrnaseq-c10-summary` or
`--scrnaseq-svec-summary` is provided. It expects the archived phase3 summaries,
phase3 checkpoints, phase3 target tables, and phase2 hidden-cache metadata to be
present under `${SCRNASEQ_PHASE23_ROOT}`. Scenarios that use a condition as the
source model also require that condition's `phase2_hidden_all.npy` hidden cache.

## One-Command Pipeline

To run the mouse bulk/PPI tasks together with the human single-cell transfer task:

```bash
python scripts/run_recipe.py \
  --modules A,B,C,D \
  --species mouse \
  --condition KD \
  --seed 12 \
  --device auto \
  --data-root "${DATA_ROOT}" \
  --model-root "${MODEL_ROOT}" \
  --single-cell-assay scriboseq \
  --bulk-unknown-split-csv "${DATA_ROOT}/splits/bulk_mouse_unknown_seed12.csv" \
  --bulk-known-split-csv "${DATA_ROOT}/splits/bulk_mouse_known_seed12.csv" \
  --single-cell-split-csv "${DATA_ROOT}/splits/single_cell_split_rs42.csv" \
  --skip-candidate-inference \
  --output-root "${OUTPUT_ROOT}/all_modules"
```

Module D of this command is the revised single-cell model v2, as `run_module_d.py` runs by default: one gene split
(`--single-cell-split-csv`, default `single_cell_split_rs42.csv`) is used by every phase, so its test genes are never a training
label. Phase 0 is trained on that split unless `--phase0-checkpoint` gives one trained on the same split; the v2 options
`--phase2-seeds`, `--graph-seed`, `--deviation-lambda`, `--translatome-csv` and `--head-mode` are passed through (all other
v2 options: `run_module_d.py`). Outputs are under `${OUTPUT_ROOT}/all_modules/module_d/single_cell_v2/`.

The first-release single-cell workflow is still available with `--scriboseq-model legacy`, to reproduce the original
checkpoints:

```bash
python scripts/run_recipe.py \
  --modules D \
  --seed 12 \
  --device auto \
  --data-root "${DATA_ROOT}" \
  --model-root "${MODEL_ROOT}" \
  --single-cell-assay scriboseq \
  --scriboseq-model legacy \
  --phase0-split-csv "${DATA_ROOT}/splits/single_cell_self_learning_seed12.csv" \
  --phase1-split-csv "${DATA_ROOT}/splits/single_cell_module_a_seed42.csv" \
  --phase2-split-csv "${DATA_ROOT}/splits/single_cell_graph_seed42.csv" \
  --use-bundled-cell-embeddings \
  --output-root "${OUTPUT_ROOT}/module_d_legacy"
```

In the legacy workflow phases 0, 1 and 2 each use their own gene split (above: three different split files; without split
files, phases 1 and 2 use `--legacy-split-seed`, default 42, whatever `--seed` is), and all three phases are supervised on the
same bulk `NC3` target. Most phase-1 and phase-2 test genes were therefore training genes of an earlier phase, so the legacy
phase-1/phase-2 `test_metrics` are **not held-out estimates**; use model v2 for held-out results. The legacy-only options
(`--train-phase1`, `--train-phase2`, `--phase1-checkpoint`, `--phase2-checkpoint`, `--phase0/1/2-split-csv`,
`--use-bundled-cell-embeddings`) are refused without `--scriboseq-model legacy`. When an upstream phase is retrained
(`--train-phase0`/`--train-phase1`) but a later phase would still use a bundled checkpoint or the bundled cell embeddings, a
warning is printed and listed under `phase_chain_warnings` in `single_cell_transfer_summary.json`; add the downstream
`--train-phase*` flags (and drop `--use-bundled-cell-embeddings`) to propagate the retrained model.

In the combined command, `--species mouse` applies to Modules A-C. `--single-cell-assay scriboseq` makes Module D use the human scRibo-seq transfer inputs listed above. With `--single-cell-assay scrnaseq`, Module D runs phase 0, phase 12 and phase 3 chained under `${OUTPUT_ROOT}/all_modules/module_d` from `--scrnaseq-bundle-dir`, `--scrnaseq-ppi-path`, `--nanospins-truth-csv`, `--nanospins-mapping-xlsx` and, for held-out results, `--scrnaseq-protein-split-csv` (as `run_module_d.py --assay scrnaseq`; `--rnaseq-phase*-args` replace the default arguments of one phase). When Module A and Module C are run together with `--bulk-train`, Module C uses `${OUTPUT_ROOT}/all_modules/module_a/model.pth`. Without `--bulk-train`, Module C falls back to the bundled known-protein bulk checkpoint.

Add `--bulk-train` to retrain Modules A and B, `--bulk-max-epochs`, `--bulk-patience`, and `--bulk-learning-rate` to change bulk training, and `--train-edge-classifier`, `--edge-max-epochs`, and `--edge-patience` to change Module C training. Module D branch-specific options are controlled through `run_module_d.py`. `--bulk-target-median-from-train` computes the median of the target scaling log2(y / median + 1) over the training nodes only; by default (kept so the bundled checkpoints reproduce) it is the median over all rows of the reference table, which includes the test rows (a single scalar, so a minor leak). The same option is `--target-median-from-train` in `run_module_a.py`, `run_module_b.py` and, for the legacy single-cell workflow, `run_module_d.py`.

Checkpoints are loaded as plain tensors (`weights_only=True`). A checkpoint that stores a whole pickled Python object (the first-release classifiers `ppi/human_edge_classifier_strictppi.pth` and `ppi/mouse_edge_classifier_firstrelease.pth`, `single_cell/bulk_self_learning_full.pth`, or scTranslator releases) is unpickled automatically only when it lies in the bundled models directory; any other such file needs `--allow-full-pickle` (`run_module_a/b/c/d.py`, `run_recipe.py`, `run_sctranslator_chunked_inference.py`), because unpickling can run arbitrary code.

## Fixed Split Files

Train/validation/test split files are included under `data/splits/`. The data preparation section above shows the regeneration command. Pass these files with `--split-csv` for bulk modules (`--bulk-unknown-split-csv` and `--bulk-known-split-csv` in `run_recipe.py`). For Module D scRibo-seq model v2 (the default), pass one gene split with `--split-csv` in `run_module_d.py` or `--single-cell-split-csv` in `run_recipe.py`; it is used by every phase (default `data/splits/single_cell_split_rs42.csv`). `--phase0-split-csv`, `--phase1-split-csv` and `--phase2-split-csv` apply only to the legacy workflow and need `--scriboseq-model legacy` (`run_recipe.py` stops with an error if they are given for v2). For Module D scRNA-seq, pass the protein split with `--scrnaseq-protein-split-csv`. If a split file is not provided, the runners fall back to generating the train/validation/test partitions from the seed value.

## Custom Bulk Columns

The example bulk data use column names such as `rNC2`, `rKD2`, `NC3`, and `KD3`, but these names are not required. For Modules A-C, pass `--input-col`, `--target-col`, and optionally `--pause-col` to select columns in your own reference CSV. The input column can contain RNA-seq, Ribo-seq, or another transcript-level feature. Use `--no-pause` when no pausing-count column is available.

For the combined runner, use the matching bulk arguments: `--bulk-input-col`, `--bulk-target-col`, `--bulk-pause-col`, and `--no-bulk-pause`.
