# Replicate-level predictions and differential analysis

One prediction per Ribo-seq replicate (NC1, NC2, KD1, KD2), produced by applying the frozen model to each replicate's Ribo-seq
counts (scaled as `log2(x / median + 1)`) with the pausing counts of its condition, and the limma results computed from them.
Rows are protein-coding transcripts (ENST; one protein each).

| Folder | Model | Figure |
|---|---|---|
| `fig2_known_protein_model/` | known-protein model (package Module A), human seed 12, mouse seed 7 | Figure 2 c–j |
| `fig3_heldout_protein_model/` | held-out-protein model (package Module B), human published checkpoint (seed 15), mouse seed 32 | Figure 3 c–j |
| `median_aligned/` | same models; every predicted sample median-aligned (`x − median(x) + 1`) before limma | sensitivity analysis (Supplementary Fig. S26) |

The research scripts call the known-protein model "Module B" and the held-out-protein model "Module A"; file names keep that
naming (`*_limma_B_fig2*` = Figure 2, `*_limma_A_fig3*` = Figure 3).

Files per species:

- `<species>_limma_<model>.input.csv`: replicate-level predictions (columns NC1, NC2, KD1, KD2).
- `<species>_limma_<model>.csv`: limma table (`logFC`, `AveExpr`, `t`, `P.Value`, `adj.P.Val`, `B`).
- `<species>_limma_measured{.input,}.csv`: the same analysis of the MS proteome (three replicates per condition).
- `<species>_limma_riboseq{.input,}.csv`: the same analysis of the Ribo-seq input.

limma design: `model.matrix(~0 + condition)`, contrast KD − NC (`makeContrasts`), `lmFit`, `eBayes`, `topTable` with
Benjamini–Hochberg adjustment. DEPs: unadjusted P < 0.05 and |log2 fold change| > 0.25 (adjusted P values are reported too).

Code (in `revision/code/`):

- Figure 2 model: `rebuttal/oldppi_moduleB_predict_nbsl.py` (replicate predictions, raw and median-aligned).
- Figure 3 model: `rebuttal/published_moduleA_predict.py` (human) and `rebuttal/moduleA_retrain_orig_predict.py` (mouse).
- limma: `rebuttal/r5c2_limma2.R`, called by the scripts above (`Rscript r5c2_limma2.R input.csv A,A,B,B output.csv`; A = NC, B = KD).
- Measured MS and Ribo-seq: `figs_v2/log2fc_concordance_Bfull.py`.
