---
orphan: true
---

# Python Code Review (December 2026)

A review of all Python code under `RECIPE/` at commit `53805ab`. It covers logic errors, train/test leakage, random seeds and reproducibility, tensor shape and indexing, and path and argument parsing. It found 7 high-, 9 medium- and 11 low-severity issues. This document only reports them; no code was changed.

## Findings

Severity: **High** means a reported metric is not a held-out estimate, or a documented step silently changes results. **Medium** means a definite bug or a misleading default with a clear trigger. **Low** means an edge case, a latent issue, or a point that needs confirmation. All links point to commit `53805ab`.

### High

**H1. Module D (scRibo-seq): phase-1 and phase-2 test genes were training genes in earlier phases**
- Where: [`single_cell_riboseq_workflow.py` L881](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L881) (phase 1 starts from the phase-0 checkpoint); [L344-L350](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L344-L350), [L432](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L432) (phase-1 split with fixed `random_state=42`); [L1111-L1120](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L1111-L1120) (phase-2 labels and split); [L1395-L1428](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L1395-L1428) (phase chaining).
- Trigger: a default Module D run, either with the split files used in the README / `docs/reproduction.md` command (`single_cell_self_learning_seed12.csv`, `single_cell_module_a_seed42.csv`, `single_cell_graph_seed42.csv`) or with no split files at all.
- Evidence: all three phases are supervised on the same bulk `NC3` target, but each phase draws its own gene split. In the bundled split files, 604 of the 812 phase-1 test genes (74%) are phase-0 training genes. Likewise, 387 of the 507 phase-2 test genes (76%) are phase-0 training genes, and 77 are phase-1 training genes. Phase-2 node features are hidden states of the phase-1 model, which was trained to regress exactly those genes' `NC3`.
- Effect: `test_metrics` for phase 1 and phase 2 are not held-out estimates.
- Suggested fix: use one gene-level split for all phases (later-phase test genes must come from the phase-0 test set), or remove earlier-phase training genes from later test sets.

**H2. Module D (scRNA-seq): the phase-12 test split shares genes and labels with training, and phase-3 test genes were phase-12 targets**
- Where: [`train_phase12_ensmusp_scRNA_bulkprot.py` L183-L209](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/scripts/rnaseq/train_phase12_ensmusp_scRNA_bulkprot.py#L183-L209) (`split_cell_positions`), [L430](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/scripts/rnaseq/train_phase12_ensmusp_scRNA_bulkprot.py#L430) (all labelled genes are supervised), [L434-L463](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/scripts/rnaseq/train_phase12_ensmusp_scRNA_bulkprot.py#L434-L463) (train/val/test graphs hold the same genes with the same `y`); [`train_phase3_ensmusp_nanospins_matched.py` L301-L303](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/scripts/rnaseq/train_phase3_ensmusp_nanospins_matched.py#L301-L303).
- Trigger: any `run_module_d.py --assay scrnaseq` run.
- Evidence: each gene's target is its bulk-protein mean, copied to every cell. The train, val and test graphs contain the same genes with identical labels; only the cells differ. So `test_metrics` in `phase2_summary.json` are scored against labels the model is trained on. Phase 12 trains on every supervised gene, including the phase-0 val/test genes, so no gene is held out after phase 12. Phase 3 does split by gene, but its inputs (`phase2_hidden_all.npy`) for the phase-3 test genes were trained to encode their bulk protein level. That bulk level accounts for most of the between-gene variance a pooled R² measures.
- Suggested fix: split by gene in phase 0 and phase 12, and keep that split in phase 3. Report the phase-12 cell-split numbers only as within-gene consistency.

**H3. Modules A/B: bundled checkpoints are scored on splits they may not have been trained on**
- Where: [`bulk_workflow.py` L297-L322](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/bulk_workflow.py#L297-L322); the Module A/B and `run_recipe.py` commands in the README and `docs/reproduction.md`.
- Trigger: a default run without `--train`, e.g. `run_module_a.py --species mouse --seed 12 --split-csv data/splits/bulk_mouse_known_seed12.csv`, which loads `models/bulk/mouse_known_seed5.pth`.
- Evidence: the runner reports `train/val/test_metrics` for whatever split is passed in. No seed-5 or seed-1 mouse split file exists. If `mouse_known_seed5.pth` was trained on the split that the runner's own fallback produces for seed 5 (`build_labeled_splits(seed=5)`), then 697 of the 949 seed-12 test nodes (73%) were its training nodes. For `mouse_unknown_seed1.pth` against `bulk_mouse_unknown_seed12.csv`, the overlap under the same assumption is 705 of 949. The checkpoints carry no split metadata, so the code cannot detect a mismatch.
- Suggested fix: ship the split each checkpoint was trained on and use it by default. Store a split hash in the checkpoint and warn or refuse on mismatch.

**H4. Regenerating `expression_normalized.csv` silently changes the Module D input**
- Where: [`data_construction.py` L157-L182](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/data_construction.py#L157-L182) (writes CPM); [`build_all_data.py` L41-L44](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/scripts/build_all_data.py#L41-L44) (always overwrites); [`build_single_cell_inputs.py` L18](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/scripts/build_single_cell_inputs.py#L18) (default output is the bundled file); [`prepare_public_data.py` L93-L109](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/scripts/prepare_public_data.py#L93-L109). Consumers: [`single_cell_riboseq_workflow.py` L788-L809](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L788-L809), [L1102](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L1102), [L1143-L1154](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L1143-L1154).
- Trigger: running `build_all_data.py` (listed in `docs/script_index.md`), running `build_single_cell_inputs.py` with defaults, or running `prepare_public_data.py` on a data root that lacks the bundled normalized file.
- Evidence: the bundled file is not CPM of `expression_raw.csv`. For the first cell, the raw column sum is 6695 and the bundled column sum is 2649.3. A raw count of 2 maps to 0.865 for one gene and 0.138 for another, which is gene-specific scaling. CPM gives 298.7 for both. The bulk models use these values directly as node input `x`, so the regenerated file shifts inputs by roughly 2-3 orders of magnitude without any error.
- Suggested fix: implement the normalization that actually produced the bundled file, or write regenerated output to a new path and never overwrite the bundled one.

**H5. scTranslator benchmark summary pools training genes with test genes**
- Where: [`run_sctranslator_chunked_inference.py` L103-L112](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/benchmarks/single_cell/run_sctranslator_chunked_inference.py#L103-L112), [L152-L163](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/benchmarks/single_cell/run_sctranslator_chunked_inference.py#L152-L163); [`prepare_single_cell_sctranslator_data.py` L74-L109](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/benchmarks/single_cell/prepare_single_cell_sctranslator_data.py#L74-L109).
- Trigger: following `benchmarks/single_cell/README.md`, which exports both `--export-test-train-gene-chunks` and `--export-test-test-gene-chunks` into the same directory.
- Evidence: `summary_metrics.json` is computed over every chunk pair found, including the `X_testcell_traingene_*` chunks. Those genes' targets were used to fine-tune the model.
- Suggested fix: report train-gene and test-gene chunks separately, and compute the headline metric on test genes only.

**H6. The KRR benchmark never uses protein labels and includes the target gene as a feature**
- Where: [`run_single_cell_kernel_ridge_benchmark.py` L45-L60](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/benchmarks/single_cell/run_single_cell_kernel_ridge_benchmark.py#L45-L60).
- Evidence: for each gene, `y_train_gene = X_train[:, gene_idx]`, i.e. the gene's own RNA column, which is also a column of `X_train`. The model learns RNA→RNA, and protein `y` is used only for scoring. The train/test gene split has no effect on fitting.
- Suggested fix: if this is meant to be a supervised RNA→protein baseline, fit it on protein labels for the training genes. Otherwise, document it as an RNA-level reference.

**H7. VanillaNN benchmark: the output units for val/test genes are never trained**
- Where: [`run_single_cell_vanillann_benchmark.py` L30-L40](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/benchmarks/single_cell/run_single_cell_vanillann_benchmark.py#L30-L40), [L111-L123](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/benchmarks/single_cell/run_single_cell_vanillann_benchmark.py#L111-L123).
- Evidence: the network has one output per gene, and the loss uses only the `train_genes` columns. Val/test gene outputs keep their random initial weights, apart from drift in the shared hidden layer. Early stopping uses those untrained val outputs, computed on training cells. Test-gene metrics therefore measure the initialization, not the baseline.
- Suggested fix: use a gene-shared head that maps gene features to a prediction, so unseen genes can be predicted.

### Medium

**M1. The notebook-style phase-0 split is not reproducible because it depends on `PYTHONHASHSEED`**
- Where: [`single_cell_riboseq_workflow.py` L122-L129](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L122-L129); [`utils.py` L15](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/utils.py#L15).
- Trigger: `run_single_cell_phase0(notebook_style_data=True)` or `run_single_cell_phase0_seed_sweep()` (default `notebook_style_data=True`) without `split_csv`.
- Evidence: `labeled_idx` is built by iterating a Python `set` of strings, and that iteration order changes between interpreter runs. `set_seed` sets `os.environ["PYTHONHASHSEED"]` at runtime, which has no effect on the interpreter that is already running. Reproduced with seed 12 and `PYTHONHASHSEED=1/2/3`: three different test sets (first test indices `[15, 16, 69, …]`, `[12, 23, 78, …]`, `[10, 76, 104, …]`).
- Suggested fix: iterate `sorted(intersection)`.

**M2. Module C negative edges include positives and are biased toward low node indices**
- Where: [`ppi_inference.py` L170-L192](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/ppi_inference.py#L170-L192).
- Evidence:
  - `negative_sampling` receives only `(min, max)`-oriented positives and is called without `force_undirected`. A sampled `(j, i)` for a known edge `(i, j)` is therefore accepted, then canonicalized into that known positive.
  - `torch.unique` sorts the pairs, and `[:, :num_neg_samples]` then keeps the lexicographically smallest half of the oversampled set.
  - Reproduced on a 400-node random graph with 10% density: 441 of 7809 negatives (5.6%) are known positives. The mean smaller-endpoint index of the negatives is 57, against about 133 for uniform sampling, and its maximum is 123 of 399. So nodes 124 and above are never the smaller endpoint of a negative.
- Effect: the labels are noisy and the classifier learns an index-dependent decision rule. Node order follows the reference CSV.
- Suggested fix: sample against the symmetric edge set (or use `force_undirected=True`), filter out positives explicitly, and shuffle before truncating.

**M3. Pipeline Module C silently reuses a stale `module_a/model.pth`**
- Where: [`pipeline.py` L104-L106](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/pipeline.py#L104-L106).
- Trigger: reusing an `--output-root` that already contains `module_a/model.pth` from an earlier run (different species, condition, seed or columns, or an earlier `--bulk-train` run), when the current run does not retrain Module A or does not run it at all.
- Evidence: Module A writes `model.pth` only when it trains, but Module C uses the file whenever it exists.
- Suggested fix: pass the checkpoint path from the current run's Module A summary; otherwise fall back to the bundled checkpoint.

**M4. Custom-data runs silently use the species-default pretrained checkpoint**
- Where: [`bulk_workflow.py` L297-L317](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/bulk_workflow.py#L297-L317), [L166](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/bulk_workflow.py#L166) (`strict=False`); [`single_cell_riboseq_workflow.py` L52](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L52); the README section "Running On Your Own Data" (its example has no `--train`).
- Trigger: `run_module_a.py --reference-csv my.csv ...` without `--train`.
- Evidence: the runner loads `models/bulk/mouse_known_seed5.pth` (default `--species mouse`) into a model built for the user's data. On the smoke data, the traceback confirms the load at L315. If the embedding width differs, the run crashes. If it matches (9216-d), the run reports the mouse model's predictions as results for the user's data. Missing or unexpected keys only trigger a warning.
- Suggested fix: require `--train` or an explicit `--checkpoint-path` whenever input paths are overridden, and load with `strict=True`.

**M5. `predictions.csv` puts predictions and targets on different scales**
- Where: [`bulk_workflow.py` L201-L221](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/bulk_workflow.py#L201-L221).
- Evidence: `prediction` is in the transformed space `log2(y/median + 1)`, while `target` is raw. Smoke-demo output: `SMOKE_TX_001`, prediction `1.24`, target `210`.
- Suggested fix: write both columns in the same space, e.g. add `target_scaled` or inverse-transform the predictions.

**M6. Module D path handling: `--data-root` is ignored for bundled cell embeddings, and retrained phases are silently bypassed**
- Where: [`config.py` L237-L254](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/config.py#L237-L254); [`single_cell_riboseq_workflow.py` L1126-L1137](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L1126-L1137), [L1400](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L1400), [L1417](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L1417).
- Evidence:
  - With `with_single_cell_input_paths(..., data_root="/my/data")`, `expression_normalized_csv` becomes `/my/data/...`, but `bundled_cell_embeddings_npy` and `bundled_cell_outputs_npy` still point into the package checkout (verified).
  - `--train-phase0` without `--train-phase1`: phase 1 loads the bundled phase-1 checkpoint and discards the new phase 0.
  - `--train-phase1` together with `--use-bundled-cell-embeddings`: phase 2 ignores the new phase-1 model.
  - `--train-phase1` without `--train-phase2`: the bundled phase-2 head runs on embeddings from a different phase-1 model.
- Suggested fix: remap the bundled paths too. When an upstream phase is retrained, retrain the downstream phases or warn.

**M7. PyTorch ≥ 2.6 breaks full-model checkpoint loading, and the test suite fails**
- Where: [`run_sctranslator_chunked_inference.py` L58](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/benchmarks/single_cell/run_sctranslator_chunked_inference.py#L58), [L68](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/benchmarks/single_cell/run_sctranslator_chunked_inference.py#L68); [`bulk_workflow.py` L154-L158](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/bulk_workflow.py#L154-L158) and [`single_cell_riboseq_workflow.py` L43-L47](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L43-L47) (the full-model branch); `requirements.txt` / `pyproject.toml` (`torch>=2.1`, no upper bound).
- Evidence: a fresh install resolves torch 2.8.0. `pytest` gives 7 passed and 2 failed (`tests/test_sctranslator_checkpoint.py`, `UnpicklingError: Weights only load failed`). The bundled `.pth` files could not be inspected (Git LFS objects not pulled). Whether the main loaders are also affected depends on whether those files are plain state dicts.
- Suggested fix: pass `weights_only=False` explicitly where full models are expected (trusted files only), or pin `torch<2.6`.

**M8. `run_recipe.py --single-cell-assay scrnaseq` cannot run**
- Where: [`pipeline.py` L127-L130](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/pipeline.py#L127-L130); [`run_recipe.py` L106-L108](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/scripts/run_recipe.py#L106-L108).
- Evidence: without `--rnaseq-phase*-args`, the phase-0 script exits with `the following arguments are required: --bundle-dir, --ppi-path, --output-dir` (reproduced). Unlike `run_module_d.py`, the pipeline never passes phase-0 outputs on to phase 12 / phase 3.
- Suggested fix: reuse `run_module_d._default_scrnaseq_args`.

**M9. `build_data_aliases` raises `NameError`**
- Where: [`data_construction.py` L13](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/data_construction.py#L13), [L40](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/data_construction.py#L40).
- Evidence: `DATA_ROOT` is used but never imported, so `alias_specs()` raises `NameError: name 'DATA_ROOT' is not defined` (reproduced; pyflakes also flags it). This breaks `scripts/build_data_aliases.py` and `build_all_data.py --rebuild-aliases`.

### Low

- **L1. Self-learning selection.** The "confidence" strategy picks the largest `|prediction|`, not the most confident predictions ([`self_learning.py` L89-L96](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/self_learning.py#L89-L96)). Each round also retrains with early stopping on training loss and never restores a best state ([L30-L60](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/self_learning.py#L30-L60)), which discards the validation-selected pretraining model.
- **L2. `--seed` does not change the phase-1/phase-2 splits.** Both use a hard-coded `random_state=42` ([L349-L350](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L349-L350), [L1119-L1120](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L1119-L1120)), so seed sweeps vary only phase 0.
- **L3. Split CSVs use the first condition's target.** Labelled nodes are defined by `NC3` ([`build_training_splits.py` L56-L59](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/scripts/build_training_splits.py#L56-L59)), while the runners default to `--condition KD` (`KD3`). This has no effect on the bundled data, where `NC3` and `KD3` are non-zero for every row. With custom data, a zero or NaN `KD3` in a labelled row gives a NaN loss.
- **L4. Split CSV loaders check little.** They verify only the row count, not the `transcript_id` order or whether targets are valid ([`bulk_workflow.py` L121-L150](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/bulk_workflow.py#L121-L150), [`single_cell_riboseq_workflow.py` L448-L472](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L448-L472)).
- **L5. The PPI CSV reader assumes a header row** ([`bulk_data.py` L93](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/bulk_data.py#L93)). A header-less adjacency matrix loses its first row and fails with "must be square" (reproduced with a 3×3 file).
- **L6. The edge classifier has no held-out evaluation.** It early-stops on training loss ([`ppi_inference.py` L271-L279](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/ppi_inference.py#L271-L279)). `known_edge_scores.csv` and `mean_positive_edge_score` score the training positives ([`ppi_workflow.py` L184-L189](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/ppi_workflow.py#L184-L189), [L257](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/ppi_workflow.py#L257)).
- **L7. The target-scaling median includes test rows.** It is computed over all labelled rows ([`bulk_workflow.py` L102](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/bulk_workflow.py#L102) → [`bulk_regression.py` L54-L58](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/bulk_regression.py#L54-L58); [`single_cell_riboseq_workflow.py` L131-L132](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L131-L132), [L1111](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell_riboseq_workflow.py#L1111)). It is a single scalar, so the leak is minor.
- **L8. The scRNA phase-0 `align_to_order` check can never fire** ([`train_phase0_ensmusp_pseudobulk_raw_bulkprot.py` L110-L120](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/scripts/rnaseq/train_phase0_ensmusp_pseudobulk_raw_bulkprot.py#L110-L120)). Proteins missing from an input file become NaN rows, which are silently zero-filled. In phase 12 ([L124-L127](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/scripts/rnaseq/train_phase12_ensmusp_scRNA_bulkprot.py#L124-L127), [L340-L346](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/scripts/rnaseq/train_phase12_ensmusp_scRNA_bulkprot.py#L340-L346)), NaN expression would propagate through the SAGEConv sum to PPI neighbours.
- **L9. `run_fsc_epoch` trains on only the first batch of each epoch** ([`single_cell.py` L233-L249](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/single_cell.py#L233-L249)). The helper is currently unused.
- **L10. Pausing coordinates and read filtering (needs confirmation).** The GTF-style 1-based `Start` is passed directly to pysam's 0-based `count()` ([`pausing.py` L109-L111](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/pausing.py#L109-L111)). `count()`'s default filter also counts secondary and duplicate reads. Check both against the original preprocessing.
- **L11. The coexpression matrix includes the protein target columns** (`NC*`, `KD*`) ([`data_construction.py` L100-L116](https://github.com/mcgilldinglab/RECIPE/blob/53805ab19f8e02e2e3e97a0f985acd8c8cf5ae31/RECIPE/src/recipe/data_construction.py#L100-L116)). This affects only the Module C summary.

## How this was checked

- **Scope:** every Python file under `RECIPE/`: `src/recipe/`, `scripts/` (including `scripts/rnaseq/`), `benchmarks/single_cell/`, `tests/` and `docs/conf.py`.
- **Environment:** macOS arm64, Python 3.9.6, torch 2.8.0 (CPU), torch-geometric 2.6.1, pandas 2.3.3, numpy 2.0.2.
- **Git LFS objects were not available.** The sequence `.npy` files, PPI graphs, checkpoints and `cell_embeddings.npy` were pointer files. Modules A–D were therefore not run end-to-end on the bundled data. Findings on those paths come from reading the code plus checks on the CSV data tracked in Git (splits, references, pausing tables, expression matrices).
- **Runs:**
  - `scripts/run_smoke_demo.py --device cpu`: succeeds and writes all expected outputs.
  - `pytest`: 7 passed, 2 failed (M7).
  - `run_module_a.py` on `examples/smoke_data`: with `--train` it succeeds; without it, it loads the default mouse checkpoint (M4).
  - `run_module_c.py` on the smoke data with `--train-edge-classifier` and the full candidate scan: succeeds.
  - `run_recipe.py --modules D --single-cell-assay scrnaseq`: fails (M8).
  - Targeted scripts for M1 (three `PYTHONHASHSEED` values), M2 (synthetic graph), M6 (path remapping), M9 (`alias_specs()`), L5 (header-less CSV), and the split-overlap counts in H1/H3.
  - `pyflakes` over all Python files.
- **Caveats:** H3 depends on which split each bundled checkpoint was actually trained on, and those splits are not recorded in the repository. L10 depends on the coordinate convention of the original preprocessing.
- **No code was changed.** This report lists the problems only.
