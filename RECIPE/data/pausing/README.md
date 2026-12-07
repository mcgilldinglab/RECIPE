# Ribosome-pausing inputs

Per-transcript ribosome-pausing counts used as a node feature by RECIPE. Each file has one row per protein-coding transcript
(ENST, matched to the node order through `cds_annotations.csv`) and the number of pausing positions called with the default
threshold τ = 3.3 (see `docs/parameter_selection.md`). Files are produced by `scripts/compute_pausing.py`.

| File | Sample | Used by |
|---|---|---|
| `human_nc1_pause.csv` | HEK293T DDX20 control (NC), Ribo-seq replicate 1 | provided for completeness |
| `human_nc2_pause.csv` | HEK293T DDX20 control (NC), Ribo-seq replicate 2 | single-cell module, phase 0 (`config.phase0_pause_csv`) |
| `human_kd1_pause.csv` | HEK293T DDX20 knockdown (KD), Ribo-seq replicate 1 | provided for completeness |
| `human_kd2_pause.csv` | HEK293T DDX20 knockdown (KD), Ribo-seq replicate 2 | provided for completeness |
| `human_scribo_pause.csv` | HEK293T single-cell Ribo-seq | single-cell module |
| `fraction_rich_pause.csv` | HEK293T single-cell Ribo-seq, Rich fraction | single-cell module, phase 1 |
| `fraction_arg3h_pause.csv`, `fraction_arg6h_pause.csv`, `fraction_leu3h_pause.csv`, `fraction_leu6h_pause.csv` | HEK293T single-cell Ribo-seq, pseudo-bulk of the Arg / Leu withdrawal fractions (3 h, 6 h) | single-cell module v2: per-condition pausing of the cell encoding |

The bulk modules do not read these files: their pausing counts are the `High_Pause_Counts*` columns of
`data/bulk/<species>_reference.csv`.

## Correction in the revised release

In the first release the file named `human_nc2_pause.csv` (the NC input of phase 0 of the single-cell module) contained the
KD replicate 2 counts. The bulk table `human_reference.csv` was not affected. In this release:

- `human_kd2_pause.csv` holds the KD replicate 2 counts (md5 `598d6ac16be8fc17c984ebd482014738`, the former `human_nc2_pause.csv`);
- `human_nc2_pause.csv` now holds the true NC replicate 2 counts (md5 `904fd9e473013e467a296b80ddcb475d`);
- `human_nc1_pause.csv` (md5 `879616a6be49751cd05b57b66f42b72f`) and `human_kd1_pause.csv` (md5 `23f599c6b13200f11add62db43fd0f41`) are added for the
  replicate-level analysis.

The code is unchanged; the default NC input (`config.phase0_pause_csv = human_nc2_pause.csv`) now matches the NC Ribo-seq
column (`rNC2`) and the NC proteomics target. All analyses of the revised manuscript use the corrected files.

## Mouse KD pausing column of the bulk table (revised release)

In `data/bulk/mouse_reference.csv` the KD pausing column `High_Pause_Countsc18ko` of the first release came from a different Ribo-seq
experiment (Ribo-KO), not from the C18-4 DDX20 knockdown. It now holds the C18-4 knockdown pausing counts: the mean of the KD1 and KD2
replicates at τ = 3.3 (`scripts/compute_pausing.py` definition), matched row by row on `protein_id_x`. The first-release values agree
with the corrected ones for 2% of the proteins (Pearson r 0.55). All other columns are unchanged, and the human table was not affected.
The mouse known-protein model `models/bulk/mouse_known_seed7.pth` was trained with the corrected column.
