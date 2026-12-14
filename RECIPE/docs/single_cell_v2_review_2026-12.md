# Review of the single-cell Ribo-seq module v2 (December 2026)

Reviewed commit: `ae48caf` (`main`, 2026-12-05). Re-checked at `1014145` (`main`, 2026-12-10). **No code changes.**

Findings fixed at `1014145` were removed; the remaining findings keep their IDs:

- H1 (cell-level outputs neither supervised nor evaluated): `docs/reproduction.md` and the run summary now state that only the Rich-cell
  mean is supervised and that the reported metrics are pseudo-bulk metrics. By default (`--head-mode gene`) the cell-graph head is
  collapsed to one value per gene.
- M2 (hard-coded defaults, selection bias on split 42): split 42 is marked as a development split. Figures 6 a and 7 f use ten new
  splits × ten phase-2 seeds with a summary fixed in advance (`revision/FIGURE_INDEX.md`).
- L2 (scTranslator on the old split): the Figure 7 f scTranslator run uses the unified splits and scores test genes only.

This is a methodological review. It asks whether the revised scRibo-seq branch of Module D (`--assay scriboseq --scriboseq-model v2`) and the
single-cell benchmark support the claims made from their outputs. It complements #5, a code review at `53805ab`, which predates v2.

Files reviewed:

- `src/recipe/single_cell_v2.py`, `src/recipe/single_cell_v2_workflow.py`
- `scripts/run_module_d.py` (v2 arguments)
- `benchmarks/single_cell/run_single_cell_baselines.py`
- `revision/code/round2/build_unified_sc_split.py` and `data/splits/single_cell_split_rs42.csv`

Line links point to `ae48caf`. The "Status at `1014145`" notes describe what has changed since.

## Summary

As a model of **pseudo-bulk** protein abundance from single-cell Ribo-seq, evaluated on held-out genes, v2 is sound and much more
rigorous than the first release, and the documentation now says that only the pseudo-bulk is supervised. The cell-to-cell and
between-condition structure of the outputs still comes from design choices: a fixed Ribo-seq deviation term and, with the condition
module, a constant shift per gene. Statistics built on per-cell outputs should be read with that in mind.

| ID | Severity | Finding |
|----|----------|---------|
| H2 | High | The Ribo-seq deviation term is fixed, not learned (λ = 1, no training signal) |
| H3 | High | With the condition module, a condition's effect is one constant per gene, and tests that treat cells as samples are pseudo-replicated |
| M1 | Medium | The benchmark cannot separate RECIPE's extra inputs from the model, and the key ablation (gene-level base alone) is missing |
| L1 | Low | Matching the scale does not address the sparsity of single-cell input (71% zeros per cell vs 11% in the pseudo-bulk) |

## What is sound (checked)

- **One gene split for every phase.** `build_unified_sc_split.py`
  ([L4–L5](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/revision/code/round2/build_unified_sc_split.py#L4-L5))
  records that, under the previous split files, 387 of the 507 stage-2 test genes were phase-0 training genes. v2 removes this, which
  addresses #5 H1 for the v2 path. This review does not re-check the legacy path (`--scriboseq-model legacy`).
- **No transcript of a test gene is in training.** In `single_cell_split_rs42.csv`, the 4,059 labelled nodes map to 4,059 distinct gene
  names in `data/pausing/cds_annotations.csv`. No gene has transcripts in both train and test.
- **Model selection uses validation genes only.** This covers early stopping in phases 0, 1 and 2 and the restart rule. `a530dbba` removed
  selection on test metrics.
- **Features and targets derived from labels use training genes only.** This holds for the PPI-neighbour mean label in the gene-level base
  ([L263–L275](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/src/recipe/single_cell_v2.py#L263-L275)).
  It also holds for the condition module's PPI-neighbour translatome feature and its targets
  ([L429–L459](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/src/recipe/single_cell_v2.py#L429-L459)).
  The proteins used for downstream tests are held out of the targets.
- **The cell graph** is built within each condition, on unsupervised PCA coordinates.
- **Batches are balanced across conditions.** The batch is the prefix of each cell name in `data/single_cell/metadata.csv`:

  | Batch | Arg3h | Arg6h | Leu3h | Leu6h | Rich | All |
  |-------|------:|------:|------:|------:|-----:|----:|
  | HEK293T-Starv1 | 45 | 29 | 45 | 44 | 30 | 193 |
  | HEK293T-Starv2 | 48 | 33 | 65 | 48 | 34 | 228 |

- **Removing the first-release KRR and VanillaNN wrappers** was correct (#5 H6, H7).

## Findings

### H2 — The Ribo-seq deviation term is fixed, not learned

Where: `smoothed_deviation`
[L253–L260](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/src/recipe/single_cell_v2.py#L253-L260),
its use in `Phase2Model.cell_values`
[L306–L311](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/src/recipe/single_cell_v2.py#L306-L311),
and the default λ
([L341](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/src/recipe/single_cell_v2.py#L341);
`--deviation-lambda`,
[`run_module_d.py` L291](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/scripts/run_module_d.py#L291)).

The deviation term is each cell's input averaged over its graph neighbours, minus the Rich-cell mean. Rich cells have only Rich
neighbours, so the term's mean over Rich cells is exactly zero.

- It therefore adds nothing to the loss, which sees only the Rich-cell mean of each gene.
- It gets no fitted weight: λ = 1 is a fixed default.
- The model thereby assumes that a cell's protein deviation in log2 space equals its smoothed Ribo-seq deviation, 1:1.

**Impact:** the per-cell and between-condition differences in `prediction_seed*.csv` are the smoothed input copied into the output.
Cell-level analyses of these outputs, such as clustering or deprivation vs Rich without the condition module, risk re-discovering the
Ribo-seq differences they started from.

**Suggestion:** report results with `--deviation-lambda 0` and `0.5` alongside `1`.

**Status at `1014145`:** `docs/reproduction.md` and the run summary now state that λ is a fixed assumption, not a fitted weight. With the
new default `--head-mode gene`, the cell-to-cell variation of the output is exactly λ × the deviation. No result with another λ is
reported.

### H3 — With the condition module, a condition's effect is one constant per gene, and tests that treat cells as samples are pseudo-replicated

Where: `apply_condition_module`
[L462–L487](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/src/recipe/single_cell_v2.py#L462-L487),
the default `condition_map`
([workflow L144](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/src/recipe/single_cell_v2_workflow.py#L144)),
and the default `--condition-centring all`
([`run_module_d.py` L295](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/scripts/run_module_d.py#L295)).

With `centring="all"` (the default), the module works in two steps:

1. Each non-Rich condition is mean-matched to Rich, gene by gene. This erases the model's own between-condition differences.
2. The cells of Arg3h and Leu3h are then multiplied by `2**shift`. The shift is one value per gene, predicted by the ridge regression on
   the bulk translatome.

Consequences:

1. **Pseudo-replication.** For a given gene, every cell of the condition differs from Rich by the same shift. A test that uses cells as
   samples, such as a Welch t-test of Arg3h vs Rich cells, treats one gene-level prediction as about 100 independent observations. Its
   p-values are inflated.
2. **No 6 h effect by construction.** Arg6h and Leu6h are mean-matched to Rich but get no shift by default. In
   `prediction_condition_seed*.csv`, their mean for each gene therefore equals the Rich mean.
3. **Two different quantities are compared.** Rich cells stay on the steady-state abundance scale. Arg3h and Leu3h become abundance times
   the change in synthesis, as the docstring notes
   ([L29](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/src/recipe/single_cell_v2.py#L29)).
   After 3 h, how far abundance has moved depends on each protein's half-life, not only on the change in synthesis. Comparisons should be
   framed that way.

**Suggestion:**

- Test condition effects at the gene level, or on pseudo-bulks with the two batches (HEK293T-Starv1 and Starv2) as replicates.
- Leave Arg6h and Leu6h out of analyses that use the condition module, or document that their difference from Rich is zero by design.

**Status at `1014145`:** the condition module now reports a held-out `val_r` on the validation genes, so the earlier point that only
the training fit was reported is removed. Supplementary Figure S6 c, d (`revision/code/round2/fig6_redraw.py`, unchanged and marked
pending in `revision/FIGURE_INDEX.md`) still tests Arg and Leu cells against Rich cells with cells as samples.

### M1 — The benchmark cannot separate the effect of RECIPE's extra inputs from the effect of the model, and the gene-level-base ablation is missing

Where:

- `run_single_cell_baselines.py`
  [L9](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/benchmarks/single_cell/run_single_cell_baselines.py#L9)
  and [L113–L114](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/benchmarks/single_cell/run_single_cell_baselines.py#L113-L114);
- `gene_level_base`
  [L263–L275](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/src/recipe/single_cell_v2.py#L263-L275);
- `benchmarks/single_cell/README.md`
  [L25–L28](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/benchmarks/single_cell/README.md?plain=1#L25-L28).

- **The baselines see one feature:** the gene's expression in the cell.
- **RECIPE sees much more.** Phase 2 starts from a least-squares gene-level base fitted on three gene features:
  - the Rich pseudo-bulk input;
  - the detection fraction;
  - the mean label of the gene's PPI neighbours among the training genes.

  The encoder adds sequence embeddings, the PPI graph and pausing.
- **The PPI-neighbour label is strong on its own.** Interacting proteins tend to have similar abundance, so this one feature already
  predicts abundance well.

Using these extra inputs is part of what RECIPE contributes. The benchmark is therefore a valid comparison with methods that use
expression only, and the baselines do not need RECIPE's inputs for that. It cannot show, however, how much of the gap comes from the
extra inputs and how much from the model (the GraphSAGE head and the deviation term). In addition, the benchmark README says that with
`--input-normalization libsize` "RECIPE and the baselines see the same input". That is true of the expression input only.

**Suggestion:** on the same splits, report:

- (a) the gene-level base alone, which is itself a linear fit on the three gene features. It is constant across cells, so
  `r(base[test], y[test])` needs no training.
- (b) the base plus the deviation term, without the GraphSAGE head.
- (c) the full model without the PPI-neighbour feature.

Base claims that the model itself adds accuracy on (a)–(c). In the README, list the inputs RECIPE uses beyond expression.

**Status at `1014145`:** the ablations are running for Figure 7 f, which `revision/FIGURE_INDEX.md` marks as pending. The no-head
ablation (`revision/code/round2/nohead_condition_ablation.py`) covers (a) and (b): its held-out-gene r equals that of the base alone by
construction, because the deviation has zero Rich mean. (c) is `--base-features no_ppi`. The benchmark README sentence is unchanged.

### L1 — Matching the scale does not address single-cell sparsity

`libsize_log_median_input`
([L109–L122](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/src/recipe/single_cell_v2.py#L109-L122))
aligns the median scale of the Rich pseudo-bulk with that of the bulk input. Sparsity is a separate problem:

- In `data/single_cell/expression_raw.csv`, the median cell has 71% zero genes (IQR 64–80%; median library size 8,102).
- The Rich pseudo-bulk has 11% zero genes.

`encode_cells`
([L198–L224](https://github.com/mcgilldinglab/RECIPE/blob/ae48caf777f67e7a5cbee17e72dfbfc7f126ea00/RECIPE/src/recipe/single_cell_v2.py#L198-L224))
applies the encoder from phases 0 and 1, trained on dense vectors, to each sparse cell. The cells are therefore out of distribution for
the encoder in terms of sparsity.

**Suggestion:** check how stable the embeddings `z` are on pseudo-bulks downsampled to single-cell depth.

## Recommended additional analyses (priority order)

1. **Ablations (M1).** The base-only result needs no training.
2. **λ sensitivity (H2):** `--deviation-lambda 0 / 0.5 / 1`.
3. **Gene-level or batch-replicate tests for condition effects (H3).**

## How this was checked

- Read the files listed above at `ae48caf`.
- Re-checked at `1014145` by reading the diff since `ae48caf`, `revision/FIGURE_INDEX.md` and the Figure 6 and 7 scripts it names for
  these findings. The rest of the revision code added in that diff was not reviewed.
- Ran data checks on files tracked in Git:
  - `single_cell_split_rs42.csv`: split sizes and labelled nodes;
  - `pausing/cds_annotations.csv`: gene names of the labelled nodes;
  - `single_cell/metadata.csv`: cells per condition and per batch;
  - `single_cell/expression_raw.csv`: 11,619 genes × 421 cells, and zeros per cell.
- No model was trained or run, so the effect of the suggested ablations is not known.
