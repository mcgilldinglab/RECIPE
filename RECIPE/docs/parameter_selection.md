# Parameter selection

RECIPE has four user-facing parameters whose values are not learned. This page gives the value of each used in the revised
manuscript, the range that was tested, and the recommended range. Details are in the Methods section "Parameter selection" and in
Supplementary Figs. S12 and S13 of the manuscript.

| Parameter | What it controls | Value in the revised manuscript | Tested | Recommended |
|---|---|---|---|---|
| τ (pausing threshold) | which positions count as ribosome-pausing events, and thus the pausing feature of each transcript | 3.3 | 2.5, 3.0, 3.3, 4.0, 5.0 | 2.5–5.0 |
| Addition threshold | refinement score above which an interaction absent from the input network is added | 0.97 | 0.80–0.995 | 0.97–0.98 |
| Removal threshold | refinement score below which an interaction of the input network is removed | 0.2 | 0.05–0.5 | 0.1–0.3 |
| k (single-cell Ribo-seq) | number of neighbours of each gene in the gene–gene kNN graph built for each cell | 3 | 3, 5, 7, 10, 15 | 3–7 |

## Pausing threshold τ

A position is a pausing event when its pause score (reads at the codon divided by the mean reads per codon of the coding
sequence) exceeds τ (`scripts/compute_pausing.py`, `--threshold`). Over 2.5–5.0, validation Pearson r of the held-out-protein model varied from 0.745
to 0.754 in human and from 0.750 to 0.754 in mouse, which is smaller than the variation between random seeds (Supplementary
Fig. S12). τ = 3.3 lies within this stable range.

### Coordinates and read filter of the pause scores

The original preprocessing, which produced the bundled pausing files, passes the CDS `Start` of the annotation (1-based, from the GTF
through featureCounts) directly to pysam's 0-based `count()`. As a result, every 3-nt counting window is shifted by 1 nt. It also
uses pysam's default read filter, which keeps secondary and duplicate reads. `scripts/compute_pausing.py` keeps this behaviour by
default, so it reproduces the bundled files.

We checked the effect on a Ribo-seq BAM (Ribo-WT1: 1,000 random genes with at least 50 CDS reads, 640,436 codon positions, about 30
high-pause positions per gene at τ = 3.3):

| Variant | Per-gene high-pause counts vs default | Per-position pause score vs default |
|---|---|---|
| Correct 1-based conversion (`--one-based-start`) | Pearson r 0.998, Spearman 0.989; mean absolute difference 1.5 positions | r 0.979 |
| Skip secondary / duplicate / QC-failed reads (`--read-filter all`) | identical | identical |

The read filter changes nothing for these BAMs: the input BAMs are duplicate-removed (`rmDup`) and contain no secondary alignments
(samtools flagstat: 0 secondary, 0 duplicates). The 1-nt shift changes the pausing feature only marginally, so the bundled files
and all results are kept. Use `--one-based-start --read-filter all` for new data.

## Refinement thresholds (PPI refinement, Module C)

In the revised Figure 5 procedure every protein pair is scored symmetrically (the score of (i, j) equals that of (j, i)) and
pairs are counted as unordered pairs. There is no ground truth for refined interactions, so the thresholds were compared on the refinement
models of the revised Figure 5 (20 random seeds) by the number and the co-expression of the changed interactions:

- **Addition.** The co-expression of the added interactions rises with the threshold and reaches a plateau at 0.97 (median |r|
  0.693 in human and 0.744 in mouse, against 0.592 and 0.573 for random protein pairs), while the number of added interactions
  keeps falling (11,922 and 15,861 at 0.97; 4,049 and 5,445 at 0.98; 595 and 813 at 0.99) and the variation between seeds grows.
  0.97 is the lowest threshold on the plateau and keeps the most interactions.
- **Removal.** Removed interactions have the lowest co-expression at 0.2 (median |r| 0.556 in human and 0.538 in mouse, below
  that of random pairs); 3.4% of the input interactions are removed. At every threshold the retained interactions are more
  co-expressed than the removed ones.

## Single-cell graph k

For single-cell Ribo-seq, the procedure of Figure 6 builds a gene–gene kNN graph for each cell with k = 3. Over k = 3–15 the
agreement of the Rich-cell pseudo-bulk with bulk proteomics on the held-out genes changed by at most 0.018 (R² 0.846–0.862,
Pearson r 0.920–0.929, Spearman r 0.875–0.892, cosine similarity 0.970–0.973) and was highest at k = 3 (Supplementary Fig. S13a). The cell–cell kNN graph with k = 7 on 20 principal components is used only by the scRNA-seq
workflow (Figure 6e) and is a different parameter.

## Where these settings are implemented

The revised manuscript was produced with the scripts in the repository folder `revision/` (see `revision/README.md` and
`revision/FIGURE_INDEX.md`); the package implements the same procedure for the refinement thresholds. Specifically:

- τ: package and revision use the same pausing scores. Change it with
  `python scripts/compute_pausing.py run --threshold 3.3 ...` (absolute pause score: reads at a codon divided by the mean reads
  per codon of the trimmed coding sequence).
- Refinement thresholds and symmetric scores (revised Figure 5): `revision/code/rebuttal/moduleC_pair_encoding_oldppi_orig.py`
  (edge classifier with additive pair encoding; negatives never include a known interaction) and
  `revision/code/rebuttal/fig5_refine_thr_oldppi_orig.py` (addition > 0.97, removal < 0.2). The package script
  `scripts/run_module_c.py` uses the same encoder, scores and thresholds (`--add-threshold 0.97`, `--remove-threshold 0.2`;
  `src/recipe/ppi_inference.py`). It computes the node embeddings with the package known-protein model, so its counts differ
  from those of Figure 5.
- Single-cell k (revised Figure 6): `revision/code/round2/b2_sc_stage2.py` (per-cell gene–gene kNN graph, k = 3) driven by
  `revision/code/round2/b2_fig6_chain_v3.py`. The package script `scripts/run_module_d.py --assay scriboseq` builds a shared
  cell–cell kNN graph (`--phase2-k`, `--phase2-n-pcs`), which is a different graph.
