# scTranslator single-cell benchmark: author workflow (A) vs our reimplementation (B)

Date: 2026-12-10. Read-only audit. No jobs were run. The only computation was lightweight h5py/pandas inspection of the existing `.h5ad`/CSV files.

Sources read:
- A, export: `from_A_figcode_20261030/2507单细胞banchmark.ipynb` (byte-identical to `benchmark_code/sctranslator_known_scrna_benchmark/notebooks/` copy), cells 6, 8, 66-75, 79-82, 84-93
- A, fine-tune: `scTranslator/code/stage3_fine-tune.py` and `scTranslator/code/model/utils.py`
- A, inference: `scTranslator/code/250731单细胞预测未知已知直接推断{s1105,s0,s1 copy,s8,s12}.ipynb`
- A, docs: `benchmark_code/sctranslator_known_scrna_benchmark/README.md`, `notes/SOURCE_MAP.md`, `prepare_single_cell_sctranslator_data.py`, `benchmark_utils.py`
- B: `revision/server_b/code/fig7_bench/sctranslator_recipe_split.py` and `results/fig7_bench/sctranslator_*/*/result.json`

---

## 1. What the author's workflow (A) actually does

### 1.1 Data and labels (export notebook, cells 68-71; per-seed variants in 72-75 and 79-82)

- **Input expression**: `/mnt/md0/luying/ribo/308code/pausing/data/250429scribonew11619_422.csv`, 11619 transcripts x 421 cells, after dropping the `scribo` (row mean), `transcript_id` and `Unnamed: 0` columns.
  - These are not log-transformed values, e.g. 0.2338 and 0.8655.
  - The values are identical to `github_RECIPE_r3/RECIPE/data/single_cell/expression_normalized.csv`, checked on all values.
  - All 421 cells are used, across all conditions: Rich 64, Arg3h 93, Arg6h 62, Leu3h 110, Leu6h 92.
- **Gene universe and labels**: protein map `/mnt/md2/luying/cTPnet/293triboprotein_enspenstfliternckd4431genequery_protein_ID24.csv`.
  - Per gene, `y = log2(NC3 / median(NC3 of 24077132kdncmergedf.csv) + 1)`. The median is 334.85.
  - Genes without a value get y = 0. "Valid" genes are those with y != 0, which gives **3896 genes**.
- **Split** (cell 68): sklearn `train_test_split` on **cells** (test_size 0.1, giving 378 train / 43 test cells) and separately on the **valid genes** (test_size 0.25, giving **2922 train / 974 test genes**, with no validation set).
  - This is **not** RECIPE's unified split.
  - I reconstructed the seeds from the saved files:

    | files | cell random_state | gene random_state |
    |---|---|---|
    | s0 | 0 | 0 |
    | s1 | 1 | 1 |
    | s8 | 42 | 8 |
    | **s12** | **42** | **12** |
    | no suffix (used by s1105) | 42 | 42 |

  - The cell that wrote `X_train_genes_adatas12.h5ad` / `Y_train_protein_adatas12.h5ad` no longer exists. Cells 68/69 were edited in place to "s1". Cell 71 still has the leftover full-file name `...adatas12.h5ad` while its chunk names say s1.
  - Compared with the unified split rs12, A's s12 **train** genes fall into train 2105, val 355, **test 338** and unlabeled 124. A's s12 **test** genes fall into train 707, test 121, val 103 and unlabeled 43.
- **Matrices**: rows are cells and columns are genes. `var_names` = scTranslator `my_Id` from the protein map.
  - Fine-tune RNA `X_train_genes_adatas12.h5ad`: 378 train cells x **2922 train genes only**, with the RNA values of those genes.
  - Fine-tune protein `Y_train_protein_adatas12.h5ad`: same shape. The label is **the bulk y of each gene tiled across every cell**, so every row is identical (verified). There is no per-cell protein signal.
  - Eval files:
    - `X/y_testcell_traingene_adata000{1,2,3}s12.h5ad`: 43 test cells x train genes, in 1000/1000/922-gene chunks.
    - `X/y_testcell_testgene_adata_01s12.h5ad`: 43 test cells x all 974 test genes.
  - The full file `X_testcell_testgene_adatas12.h5ad` is stale. It came from a different split and shares 721 genes with the s12 train genes. It is **not** used by any inference notebook.

### 1.2 `stage3_fine-tune.py` with `--epoch=100 --frac_finetune_test=0.25 --fix_set`

- `--epoch=100` is an argparse abbreviation of `--epochs`. 100 is also the default (L31).
- **Only the first 100 cells are used**: `sc.read_h5ad(...)[:100]` (L150-151). The rows are in shuffled train-cell order, so this is a random 100 of the 378 training cells, from all conditions; for s12, 17 of them are Rich.
- `--frac_finetune_test 0.25` uses `ShuffleSplit` on **cells**, not genes (L159-166). That leaves 75 cells for training and 25 held-out cells.
  - The held-out cells are **never evaluated**: `test(...)` is commented out (L203-205).
  - The script saves the checkpoint (L212-218) and then crashes at L239 (`test_loss` is undefined).
  - The checkpoint name is hard-coded (L213) and is edited by hand per run; the s12 file is `finetuned_model20250731danxibao已知s12.pt`.
- `--fix_set` is `action='store_false'` (L67), so **passing it sets fix_set=False**, which selects `SCDataset` (L180-182), not `fix_SCDataset`.
  - Proteins: 2922 is more than 1000, so each cell and epoch draws a **random 1000-protein subset** of the train proteins, with values and IDs kept aligned (`utils.py` L151-155).
  - RNA: the 2922 train genes are zero-padded to 20000 positions (L157-161).
  - Values are per-cell min-max scaled to (1e-8, 1) (`utils.py` L100-104, L150).
- Training setup: batch 1, 100 epochs x 75 cells = about 7500 steps, Adam(amsgrad) at lr 2e-4, MSE loss (`utils.py` L20-48). The model starts from `checkpoint/stage2_single-cell_scTranslator.pt` (L115).
- Other quirks: CUDA_VISIBLE_DEVICES="2" is hard-coded (L23), `num_workers=32` (L171), and it requires torchrun/NCCL (L92).

### 1.3 Inference notebook and the reported r (s12 notebook; s0, s1, s8 and s1105 are the same pattern)

- `parse_args([])` leaves fix_set=True, so inference uses `fix_SCDataset`: aligned order, first 1000 genes per chunk.
- The model is loaded from the per-seed fine-tuned state dict (s1105 cell 1 L~65; the s12 notebook uses `...已知s12.pt`).
- Inference runs chunk by chunk on the 43 test cells, which come from all conditions; in s12 only 7 are Rich.
  - The encoder input for a chunk is **only the RNA of the genes in that chunk**.
  - The decoder query is **the same genes**. For the test chunk, the encoder therefore sees only test-gene RNA, which differs from training, where it saw train-gene RNA.
- Metric (s1105 cells 7, 8, 9, 12, 13; s12 cells 8, 10, 11, 16, 17): average the prediction over the 43 cells per gene, then take Pearson against the averaged truth. The truth is the per-cell min-max-scaled y, which is constant across cells.
- The headline number (s1105 cell 13, s12 cell 17) **concatenates the 3 train-gene chunks with the 1 test-gene chunk** and computes one Pearson over about 3896 genes, 75% of which are training genes.

| notebook | train-gene chunks r | **test-gene chunk r** | pooled r (reported) |
|---|---|---|---|
| s12 | 0.998 / 0.958 / 0.959 | **0.045** | 0.752 |
| s0 | 0.998 / 0.996 / 0.995 | **0.124** | 0.787 |
| s1 | 0.999 / 0.999 / 0.999 | **0.138** | 0.806 |
| s8 | 0.998 / 0.998 / 0.997 | **0.076** | 0.768 |
| s1105 | 0.996 / 0.996 / 0.994 | **0.065** | 0.775 |

The s12 notebook also reports r = 0.972 on the train-gene chunks alone (cell 12).

**PR #7 H6 is confirmed.** The reported r of about 0.75-0.81 is dominated by training genes. For those genes the "truth" is exactly the fine-tuning label (y is identical for every cell, so using different test cells does not hold anything out), and r is about 0.99. On held-out genes only, r = 0.045-0.138 (mean about 0.09).

**There is no test-gene leakage into fine-tuning.** For each seed, the intersection of train-gene `var` and test-chunk `var` is 0 for s0, s1, s8, s12 and the unsuffixed files. Test cells and training cells are disjoint.

The s1105 notebook used `finetuned_model20250720已知.pt`, fine-tuned on `X_allcells_train_genes_adata.h5ad`: all 421 cells, including the 43 test cells, x the rs42 train genes (export cells 92-93). That is cell leakage, but it is gene-clean, and with constant labels per gene it is immaterial.

---

## 2. Differences A vs B and why B gets r ≈ 0.04

B's numbers come from `results/fig7_bench/sctranslator_{stage2...,scTranslator_2M}`, 10 runs each:

| checkpoint | fine-tuned test r | zero-shot r | best epoch |
|---|---|---|---|
| stage2 | 0.039 | 0.008 | 15 |
| 2M | 0.042 | 0.006 | 12 |

Coverage is 472 of 507 test genes.

| aspect | A (author) | B (ours) | effect on test-gene r |
|---|---|---|---|
| **Evaluation genes** | pooled train + test genes (75% train) | test genes only | **Main cause of the 0.77 vs 0.04 gap.** A's own test-only r is 0.045-0.14, the same order as B. |
| Gene split | sklearn rs12 on 3896 protein-map genes, no val | unified split rs<S> (3044/508/507), val used for early stopping | different gene sets; not a cause |
| Gene IDs (`my_Id`) | protein_map `my_Id` | Hugo → `query_protein_ID.csv` | identical: 3912 genes agree, 0 differ |
| Labels | log2(NC3/334.85+1) | same formula and values (NC3 identical for 3923 shared transcripts, same median) | none |
| Input values | `expression_normalized` (non-log), per-cell min-max | libsize-normalised log2(x/m+1) of raw counts, per-cell min-max | minor |
| Encoder input | fine-tune: the 2922 train genes; inference: only the queried chunk's genes (test-gene RNA only) | all ~3.9k id-bearing genes in both phases | B is more consistent; not a cause |
| Cells | fine-tune 75 random cells (any condition, `[:100]` + ShuffleSplit); eval 43 random cells (7 Rich) | 64 Rich cells for training and for evaluation | minor; B matches the Fig 7 Rich-mean protocol |
| Protein query | random 1000 of the train proteins per cell (SCDataset), batch 1 | random 1000 of the train proteins per batch, batch 4 | equivalent |
| Training length | fixed 100 epochs, about 7500 steps, no model selection | early stop on val r (patience 15), best epoch 12-15 (about 200-250 steps) | B trains less, but A's longer training still gives only about 0.09 on test genes |
| Zero-shot | not run | r ≈ 0.01 | — |

**Why unseen proteins are essentially unpredictable here:**
- The label is a per-gene constant identical across cells, so fine-tuning only teaches a mapping from protein-query ID to a scalar for the training IDs (memorisation; train-gene r ≈ 0.99).
- For a held-out ID, the decoder query embedding never received any HEK293T label.
- The only signal left is the encoder RNA (Ribo) context, which scTranslator does not turn into a gene-specific abundance. Zero-shot r ≈ 0.01 and A's own test-chunk r ≈ 0.05-0.14 both show this.

**B is not mis-implemented relative to A.** Its result matches A's honest test-gene number. The scRibo pseudo-bulk baseline (r = 0.73) beating it is expected.

---

## 3. Running A's procedure faithfully on the unified split (test genes held out)

### Required inputs

All of these exist locally. **Nothing needs to be fetched from /mnt/md0 or /mnt/md2.**

| item | local path | check |
|---|---|---|
| scTranslator code and model classes | `/lustre10/scratch/luyingsu/recipe/scTranslator/code/{stage3_fine-tune.py,model/}` | present |
| pretrained checkpoint | `scTranslator/checkpoint/stage2_single-cell_scTranslator.pt` (also `scTranslator_2M.pt`) | present |
| sc expression (A's input) | `from_A_round2/pause/data/250429scribonew11619_422.csv`, or the identical `github_RECIPE_r3/RECIPE/data/single_cell/expression_normalized.csv` | values identical |
| protein map with `my_Id` (A's `merged_df2`) | `external/benchmarks/protein_map.csv` | md5 c74abd3d… = `/mnt/md2/luying/cTPnet/...ID24.csv` |
| bulk table for the NC3 median | `revision/from_a/24077132kdncmergedf.csv` | md5 818c7698… = `/mnt/md0/.../data/24077132kdncmergedf.csv` |
| unified split | `revision/server_b/results/sc_unified_split/single_cell_split_rs<S>.csv` | present |
| cell conditions (for Rich-only eval) | `github_RECIPE_r3/RECIPE/data/single_cell/metadata.csv` (`fraction`) | present |
| **A's own s12 files, for an exact replay** | `scTranslator/code/X_train_genes_adatas12.h5ad`, **`Y_train_protein_adatas12.h5ad`**, `X/y_testcell_traingene_adata000{1,2,3}s12.h5ad`, `X/y_testcell_testgene_adata_01s12.h5ad` (all dated 2025-07-31) | **present**; `Y_train_protein_adatas12.h5ad` is *not* missing (378 x 2922, rows identical) |
| A's s12 fine-tuned model | `scTranslator/finetuned_model20250731danxibao已知s12.pt` (also s0, s1, s8, `20250720已知.pt`) | present |

### Procedure

The procedure copies A and changes only the gene split:

1. **Export** (copy of cells 68-71):
   - Genes: unified `train` genes with a `my_Id` become the "train genes", and unified `test` genes become the "test genes". Drop `val` and `unlabeled`, or export `val` as a separate chunk.
   - Labels: y as in cell 68.
   - Cells: either A's protocol (cell rs 42, 10% test cells) or Rich cells for evaluation, to match Fig 7.
   - Write `X_train_genes`/`Y_train_protein` (train cells x train genes, y tiled per row) and test-cell x test-gene chunks of ≤1000 genes. The 507 test genes fit in one chunk.
2. **Fine-tune** with the same flags (`--epoch=100 --frac_finetune_test=0.25 --fix_set`) from the stage2 checkpoint, as a GPU Slurm job.
   - It needs a patched copy of the script because of L23 (`CUDA_VISIBLE_DEVICES`), L171 (`num_workers=32` should match `--cpus-per-task`) and L213 (output name). L239 crashes after the save, which is harmless.
   - Keep `[:100]` (L150) to be faithful to A.
3. **Infer** as in the s12 notebook (`fix_SCDataset`, chunk RNA = the chunk's own genes) and report Pearson of the cell-mean on **test-gene chunks only**. Report the train-gene chunks separately as a sanity check, and never pool them.
4. **Zero-cost check first:** A's own s12 files and checkpoint are local, so the test-only r = 0.045 in s12 cell 16 can be reproduced exactly with a short GPU inference before any new fine-tuning.

---

## 4. Local scTranslator code vs official GitHub (added 2026-12-10)

Official repo: TencentAILabHealthcare/scTranslator, commit c2187015 (2025-08-24), shallow clone in the session scratchpad.

- `code/model/{performer_enc_dec,performer_pytorch,reversible,utils}.py`: **byte-identical** to GitHub.
- `code/stage3_inference_without_finetune.py`: identical to `main_scripts/` on GitHub.
- `code/stage3_fine-tune.py` differs in 4 places only: hard-coded `CUDA_VISIBLE_DEVICES="2"`; `--seed` default 1105 → 1; final `test(...)` on held-out cells commented out; added a `torch.save` of the fine-tuned state dict (hard-coded name). `[:100]`, `--fix_set` = store_false, per-cell min-max and random 1000-protein sampling are all upstream behaviour.
- Gene IDs: the protein map's `my_Id` agrees with the official `ID_dic` route (HUGO → Entrez → myID) for 4115/4115 genes.
- Deviations are in *usage*, not code: (1) protein label is bulk y tiled per cell (official use is per-cell paired CITE-seq protein); (2) at inference the encoder sees only the queried chunk's RNA (official: the cell's whole transcriptome, same as at fine-tune); (3) the reported r pools train-gene and test-gene chunks (H6); chunks are min-max scaled separately before pooling. README uses `scTranslator_2M.pt` and `frac_finetune_test 0.1`; stage2 checkpoint and 0.25 are legitimate choices.
