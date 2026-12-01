# Reproducing the revised manuscript

The figures of the revised manuscript were produced with the scripts in the repository folder
[`revision/`](https://github.com/mcgilldinglab/RECIPE/tree/main/revision), which are verbatim copies of the scripts run on the
analysis cluster. The package workflow in `RECIPE/` is unchanged.

- [`revision/README.md`](https://github.com/mcgilldinglab/RECIPE/blob/main/revision/README.md): layout, environment variables,
  path mapping and how to run.
- [`revision/FIGURE_INDEX.md`](https://github.com/mcgilldinglab/RECIPE/blob/main/revision/FIGURE_INDEX.md): for every figure,
  its input data, analysis population, seeds and scripts.
- [`revision/environment/`](https://github.com/mcgilldinglab/RECIPE/tree/main/revision/environment): exact Python and R versions.
- Replicate-level predictions and differential analysis (limma: `~0 + condition`, contrast KD − NC, `eBayes`,
  Benjamini–Hochberg): tables and the scripts that produced them are described in `revision/replicate_level/README.md`.
- Parameter choices: [Parameter selection](parameter_selection.md).
- Corrected pausing inputs: `RECIPE/data/pausing/README.md`.
