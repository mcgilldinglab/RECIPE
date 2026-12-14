# Single-Cell Benchmarks

Baselines for the single-cell Ribo-seq benchmark of the revised manuscript (Figure 7e/f and the single-cell analyses of Figure 6),
evaluated exactly like RECIPE's single-cell module.

There is no single-cell protein measurement: every gene has one bulk protein value y = log2(protein / median + 1), which is the only
label for RECIPE and for the baselines. All methods use RECIPE's gene split (train / validation / test genes), choose their settings on
the validation genes and are evaluated once on the test genes, as the Pearson / Spearman / R2 between the reference-condition (Rich)
cell mean of the prediction and y.

## Gene splits

The revised analyses use the gene splits shipped as `RECIPE/data/splits/single_cell_split_rs<seed>.csv` (split seeds 0, 1, 2, 5, 7, 8,
9, 11, 12, 15, 16, 24, 42 and 1105; 3,044 training / 508 validation / 507 test genes each), and the same rule (genes with y != 0; 25% held out; test = first half)
for any other seed. The same split is used by every phase of RECIPE's single-cell chain (phase 0, fine-tuning and the per-cell graph),
so the test genes are never a training label.

## Baselines: `run_single_cell_baselines.py`

- `--level percell` (main benchmark, like RECIPE): one sample = one (cell, gene) pair; the feature is the gene's log1p expression in
  that cell; trained on reference cells x training genes with label y; predicts every cell x gene (`--save-matrix` writes the cells x
  genes matrix in RECIPE's format, for cell-level tests such as deprivation vs Rich). SVM and KRR are fitted on a random subsample of
  training rows (`--svm-rows`, `--krr-rows`).
- `--level gene` (supplementary): one sample = one gene; features = the gene's log1p expression across all cells; one prediction per gene.
- `--input-normalization libsize` (recommended; default of `run_benchmark_5_splits.sh`): give the raw count matrix
  (`data/single_cell/expression_raw.csv`); each cell is library-size normalised and transformed as log2(x / m + 1), m = median over
  the bulk-reference genes of the Rich pseudo-bulk. This is the input of RECIPE's revised single-cell model (`recipe.single_cell_v2`),
  so RECIPE and the baselines see the same input. `log1p` (default of the script) keeps the first-release behaviour.
- `--method NoModel`: no model; the per-cell input itself is the prediction (reference for what any model adds).
- Methods: RF, XGBoost (`pip install xgboost`), SVM (RBF SVR), KRR (RBF), VanillaNN (MLP 256-64), NoModel. A small grid per method is chosen by
  validation-gene Pearson r, then run with every seed in `--seeds` (default 0 8 12 24 48).

```bash
python run_single_cell_baselines.py --method RF --level percell \
  --expression-csv /path/to/sc11619genes422cell_normalized.csv --cell-meta-csv /path/to/cell_meta.csv \
  --condition-column fraction --reference-condition Rich \
  --protein-csv ../../data/pausing/cds_annotations.csv --protein-id-column transcript_id_x --protein-column NC3 \
  --median-csv ../../data/bulk/human_reference.csv \
  --split-csv ../../data/splits/single_cell_split_rs0.csv --seeds 0 8 12 24 48 --save-matrix --output-dir outputs/benchmarks/RF
```

Outputs: `<method>_<level>_tuning.csv`, `<method>_<level>_best_params.json`, `<method>_<level>_runs.csv` (train / val / test metrics per
seed) and, with `--save-matrix`, `<method>_seed<s>.csv`. `run_benchmark_5_splits.sh` runs every method at both levels on the chosen splits with the package data
(`OUT=outputs/benchmarks SPLITS="0 5 12 1105 1" NORM=libsize bash run_benchmark_5_splits.sh`); report the mean +- SD over splits and compare with
RECIPE split by split.

### Why the earlier KRR / VanillaNN wrappers were removed

The wrappers of the first release did not measure prediction of held-out genes: the KRR wrapper was trained on the gene's own Ribo-seq
signal instead of protein; in the VanillaNN wrapper the output units of test genes never received a gradient; and their split helper
used its own gene universe with validation and test genes swapped relative to RECIPE, so the baseline test genes were not RECIPE's test
genes. `run_single_cell_baselines.py` replaces both.

## scTranslator

`prepare_single_cell_sctranslator_data.py --split-csv ../../data/splits/single_cell_split_rs<seed>.csv` uses RECIPE's unified
gene split: its training genes are exported for fine-tuning and its test genes as the held-out chunks (validation genes are not
used). Without `--split-csv` the script keeps the first-release split of `benchmark_utils.py` (`--seed`, `--gene-test-size`), whose
test genes are not RECIPE's; use `--split-csv` whenever scTranslator is compared with RECIPE. The cells are split by
`--cell-test-size` and `--seed` in both cases.

`run_sctranslator_chunked_inference.py` scores the two chunk groups separately. The headline metrics of `summary_metrics.json`
(`count`, `r2`, `pearson_r`, `spearman_r`, `cosine_similarity`) are computed on the test-gene chunks (`X_testcell_testgene_*`)
only; the training-gene chunks (`X_testcell_traingene_*`), whose targets were used for fine-tuning, are reported separately under
`train_gene_metrics`. Earlier versions pooled both groups into one headline number. `chunk_metrics.csv` and
`combined_gene_means.csv` carry a `gene_group` column.

## Export scTranslator Inputs

```bash
python prepare_single_cell_sctranslator_data.py \
  --expression-csv /path/to/expression_normalized.csv \
  --protein-map-csv /path/to/protein_map.csv \
  --bulk-table-csv /path/to/human_reference.csv \
  --protein-column NC3 \
  --seed 12 \
  --split-csv ../../data/splits/single_cell_split_rs12.csv \
  --export-test-train-gene-chunks \
  --export-test-test-gene-chunks \
  --output-dir outputs/benchmarks/sctranslator_inputs
```

## scTranslator inference

Use the upstream scTranslator fine-tuning command from its own repository, then evaluate chunked test files with:

```bash
python run_sctranslator_chunked_inference.py \
  --repo-root /path/to/scTranslator \
  --checkpoint /path/to/fine_tuned_sctranslator.pt \
  --base-checkpoint /path/to/scTranslator/checkpoint/stage2_single-cell_scTranslator.pt \
  --data-dir outputs/benchmarks/sctranslator_inputs \
  --seed 12 \
  --device cuda:0 \
  --allow-full-pickle \
  --output-dir outputs/benchmarks/sctranslator
```

Use `--base-checkpoint` when the fine-tuned checkpoint contains only a state dictionary, as produced by the upstream fine-tuning script. It is not needed for a checkpoint containing a complete PyTorch model. scTranslator checkpoints that store a complete model are pickled Python objects; loading them requires `--allow-full-pickle`, because unpickling can run arbitrary code (pass it only for files you trust).

The upstream fine-tuning command used in the local benchmark was:

```bash
CUDA_VISIBLE_DEVICES=2 torchrun --nproc_per_node=1 --nnodes=1 --node_rank=0 \
  --master_addr=127.0.0.1 --master_port=23333 \
  code/stage3_fine-tune.py \
  --epoch=100 \
  --frac_finetune_test=0.25 \
  --fix_set \
  --pretrain_checkpoint=/path/to/scTranslator/checkpoint/stage2_single-cell_scTranslator.pt \
  --RNA_path=/path/to/X_train_genes_adatas12.h5ad \
  --Pro_path=/path/to/Y_train_protein_adatas12.h5ad
```

## Figure Note

`c10_best_on_c10_test.pdf`, `svec_best_on_svec_test.pdf`, and the C10/SVEC cross-condition scatter plots were generated from the Module D scRNA-seq branch, not from scTranslator or the scRibo-seq branch. These figures evaluate the nanoSPINS cell-graph checkpoints `phase3_nanospins_best.pth` from the archived C10/SVEC phase3 runs. Use `scripts/run_module_d.py --assay scrnaseq --scrnaseq-reproduction-preset phase3_c10_svec_test_scatter` to recreate them from the archived phase23 artifacts.
