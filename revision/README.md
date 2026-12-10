# RECIPE revision: reproduction folder

This folder holds the exact scripts used to produce every figure of the manuscript revision (main Figures 2–7, the revised
supplementary figures and the figures of the response letter, including the Figure 6 procedure and Figure 6e). It also holds a
figure–input–population–script index (`FIGURE_INDEX.md`) and the software environment (`environment/`). The `RECIPE/` package in this
repository is **not** modified by the revision. Use it for new analyses. This folder documents how the revision results were made.

| Path | Content |
|---|---|
| `FIGURE_INDEX.md` | One row per figure/panel group: inputs, analysis population (n, split), seeds, research script, package module, job wrapper, status |
| `code/` | Verbatim copies of the research scripts. The layout matches the analysis cluster's `revision/server_b/code/` |
| `code/jobs/` | The Slurm job wrappers that produced the final figures (exact commands, arguments and environment variables) |
| `code/_external/` | Helper modules and evaluation scripts that lived outside `server_b/code` (original locations below) |
| `replicate_level/` | Replicate-level prediction and limma tables behind Figures 2 and 3 (see its README) |
| `environment/` | Python `pip freeze`, R / Bioconductor versions and install notes (see its README) |

## Verbatim copies, absolute paths

Every file under `code/` is a byte-identical copy (`cp -p`, timestamps kept) of the file that ran on the analysis cluster
(Alliance/Nibi, Slurm). Nothing was edited, so the scripts still contain the cluster's **absolute paths**. Their `sys.path.insert(...)`
lines also still point at the original locations. To rerun them elsewhere, remap the roots below. One way is to recreate the same
paths with symlinks. Another is to replace the prefixes in a scratch copy of `code/`, for example
`grep -rl /scratch/luyingsu/recipe code | xargs sed -i 's#/scratch/luyingsu/recipe#/your/root#g'`. Many scripts build paths as
`Path("/scratch/luyingsu/recipe") / "..."`, so replacing the prefix covers them.

| Absolute root used in the scripts | What it contains | Kind |
|---|---|---|
| `/lustre10/scratch/luyingsu/recipe` | Root on the Rorqual cluster used by the Figure 6 / Figure 7 single-cell scripts added on 10 Dec 2026 (`code/tissue/`, `code/scrna_split/`, `code/fig7_bench/`, `code/rebuttal/fig6_*.py`, the `*_r4L1*` and `*confirm*` job wrappers). Same layout as `/scratch/luyingsu/recipe`; `github_RECIPE_r4/RECIPE` there is this repository's `RECIPE/` package at the commit that added these scripts | code and results (Rorqual) |
| `/scratch/luyingsu/recipe/revision/server_b/code` | The research scripts, which are `code/` here. Scripts call each other and import modules from here | code |
| `/scratch/luyingsu/recipe/revision/server_b/results` | Intermediate results written by the scripts: trained checkpoints, per-replicate predictions, limma / RRHO tables, metrics | intermediate results |
| `/scratch/luyingsu/recipe/revision/server_b/deliverables_round2` | Figure outputs (PDF/PNG/CSV). Includes `figures/oldfigure/` (published figure PDFs used for the side-by-side `*_old_vs_new.pdf`) and `rebuttal_v8/`, `rebuttal_v9/` (letter figures and their runs) | outputs |
| `/scratch/luyingsu/recipe/revision/common` | Shared helper `recipe_bulk_core.py` used by the `round2/` and `fig3_ppi_swap/` scripts (copied to `code/_external/revision/common/`) | code |
| `/scratch/luyingsu/recipe/revision/from_a` | `9606ppi_matrix.csv` (strict STRING human network, author's original data) | author's original data |
| `/scratch/luyingsu/recipe/RECIPE` | Working checkout of this repository's `RECIPE/` package: `data/bulk`, `data/networks`, `data/pausing`, `data/splits`, `scripts/run_module_d.py`, `src/recipe`. `src/recipe` and `scripts/run_module_d.py` are identical to this repository (checked with `diff`), and `data/pausing/human_nc2_pause.csv` has the md5 that the Figure 6 job checks | repository `RECIPE/` |
| `/scratch/luyingsu/recipe/from_A_rebuttal_final/my_project` | The author's original project. `data/` holds the input tables (`24077132kdncmergedf.csv`, `24msc18allmergedDF7594.csv`, …), sequence embeddings, PPI matrices and `ppi_small_20261023/` networks. `model/` holds the published checkpoints. This is `PROJECT_ROOT` / `DATA_DIR` / `MODEL_DIR` of `common/recipe_bulk_core.py` | author's original data and checkpoints |
| `/scratch/luyingsu/recipe/from_A_rebuttal_final/recipe_revision_data` | Revision inputs prepared on the author's server: `pause_tau_sweep_20261021/` (pausing counts per threshold tau, used by `RECIPE_PAUSE`), `public_data_20261021/`, `isoform_feasibility_20261021/` | author's data |
| `/scratch/luyingsu/recipe/from_A_round2` | The author's single-cell project: `proj/data`, `proj/model` (single-cell checkpoints) and `pause/` (single-cell pausing scores) | author's original data and checkpoints |
| `/scratch/luyingsu/recipe/from_A_fig5_20261029` | The author's Figure 5 inputs (`data/`) | author's original data |
| `/scratch/luyingsu/recipe/from_A_figcode_20261030` | The author's original figure and benchmark code and data (`benchmark_code/`, `data/`), read by the Figure 7 / baseline scripts | author's original code and data |
| `/scratch/luyingsu/recipe/from_A_scRNA_knn_20261030` | nanoSPINS C10/SVEC scRNA kit: data plus the plotting/model helpers imported by the Figure 6 d/e script (helpers copied to `code/_external/`) | author's data and code |
| `/scratch/luyingsu/recipe/external` | External Ribo-seq/proteome datasets processed for the letter (S27/S33, S31/S32 …), `annotation/`, per-dataset results, and the evaluation code (copied to `code/_external/external/`) | public datasets (processed) and code |
| `/scratch/luyingsu/recipe/public` | Downloaded public datasets: reference annotation, STRING, CCLE, ProCan, OpenCell / HEK293T, mESC, Eef2 liver, Battle LCL, `sc_downstream` (An et al. 2020 table), tissues, mouse PPI databases, … | public datasets |
| `/scratch/luyingsu/recipe/recipe_main.pdf`, `recipe_supplementary.pdf` | Published main and supplementary PDFs, used as the page base when composing the revised figure pages | published figures |
| `/scratch/luyingsu/recipe/venv`, `/scratch/luyingsu/recipe/rlib` | Python virtual environment and R user library (RRHO), described in `environment/` | environment |
| `/scratch/luyingsu/from_A_nckd_fix_20261108/data/pausing` | Relabelled human NC/KD pausing files from the author's server. Read only by `RECIPE_PAUSE=recomputed_nckd`, which no final figure uses | author's data |
| `/scratch/luyingsu/from_A_ribo_WT_20261031` | Lab mouse WT Ribo-seq (the `labwt` step of S27/S33, `bench_inhouse.py`) | author's data |
| `/scratch/luyingsu/from_A_S2S3_S6_20261130` | Single-cell cell-cycle inputs of S6 a/b. Not read by any script in this folder, because the S6 a/b panels are still being revised | author's data |
| `/cvmfs/soft.computecanada.ca/gentoo/2023/.../liberation-fonts` | Liberation Sans fonts (metric-compatible with Arial) registered for matplotlib. Any local Liberation Sans or Arial works | system fonts |
| `/cvmfs/soft.computecanada.ca/easybuild/software/2023/.../r/4.4.0/bin/Rscript` | R 4.4.0 (with Bioconductor 3.20 limma, RRHO). Replace it with `Rscript` on your `PATH` | system software |

`code/_external/` mirrors each file's path relative to `/scratch/luyingsu/recipe`. The original locations are:

| Copy | Original absolute path | Used by |
|---|---|---|
| `_external/revision/common/recipe_bulk_core.py` | `/scratch/luyingsu/recipe/revision/common/recipe_bulk_core.py` | `round2/b1_external_mouse.py`, `b2_sc_stage2.py`, `b3_scalability_orig.py`, `b4_battle.py`, `fig3_ppi_swap/train_eval.py` (these use only its model/training functions with explicit paths; its own `DATA_DIR` is derived from its location and is not used) |
| `_external/from_A_scRNA_knn_20261030/codex_runs/plot_c10_svec_phase3_test_scatter_20260405.py` | `/scratch/luyingsu/recipe/from_A_scRNA_knn_20261030/codex_runs/…` | `figs_v2/fig6de_panels_fixedseed_oldppi.py` |
| `_external/from_A_scRNA_knn_20261030/train_phase3_ensmusp_nanospins_matched.py` | `/scratch/luyingsu/recipe/from_A_scRNA_knn_20261030/…` | the plotting helper above |
| `_external/external/recipe_infer_common.py` | `/scratch/luyingsu/recipe/external/recipe_infer_common.py` | `rebuttal/r5c1_overview/infer_cl2.py`, `infer_deep.py`, `bench_human.py`, `eval_tissue_more.py`, `infer_celllines.py` |
| `_external/external/benchmark_baselines/{baselines,bench_human,bench_mouse_battle,bench_inhouse}.py` | `/scratch/luyingsu/recipe/external/benchmark_baselines/` | S27/S33 (`jobs/cpu_t18_s27s33_orig.sh` via `capture_run_orig.py`) |
| `_external/external/celllines_ribo_20261102/code/infer_celllines.py` | `/scratch/luyingsu/recipe/external/celllines_ribo_20261102/code/` | executed in part (`exec`) by `bench_human.py` |
| `_external/external/mouse_celllines_ribo_20261102/code/infer_mouse_panel.py` | `/scratch/luyingsu/recipe/external/mouse_celllines_ribo_20261102/code/` | S27/S33 |
| `_external/external/tissue_more_20261103/code/eval_tissue_more.py` | `/scratch/luyingsu/recipe/external/tissue_more_20261103/code/` | S27/S33 |
| `_external/external/mouse_tissue_unpaired_20261105/code/eval_mouse_tissue_unpaired.py` | `/scratch/luyingsu/recipe/external/mouse_tissue_unpaired_20261105/code/` | S27/S33 |
| `_external/external/rbpms_32d_hsc_20261107/code/eval_rbpms_32d_v9.py` | `/scratch/luyingsu/recipe/external/rbpms_32d_hsc_20261107/code/` | S27/S33 (`jobs/cpu_t18_letterv9_s14_s27_s33_s34.sh`) |
| `_external/external/neocortex_harnett_20261107/code/eval_neocortex_v9.py` | `/scratch/luyingsu/recipe/external/neocortex_harnett_20261107/code/` | S27/S33 (same job) |

`import recipe` in the research scripts loads the package from `/scratch/luyingsu/recipe/RECIPE/src`, which is this repository's
`RECIPE/src`. The package is not copied here.

### Exceptions: seed-selection steps removed (3 Dec 2026)

Every model in the revision is run with pre-specified seeds; no step chooses a seed, run or checkpoint by its results. Accordingly
two files differ from the copies that ran on the cluster: `code/scrna_t16/run_scrna_oldppi.sh` and `code/scrna_t16/job_scrna_oldppi.sh`
(the former `pick` step chose the phase-0 seed with the best validation R² per condition; phase 0 now uses one seed, `P0_SEED`,
default 0, for both conditions), and the ranking script of the single-cell runs was removed. Benchmarks use one fixed set of seeds
for every method (stated in `FIGURE_INDEX.md`).

## Module naming: research scripts and package use opposite A/B labels

| Manuscript | Package `RECIPE/` | Research scripts in `code/` |
|---|---|---|
| Fig. 2, known-protein model | **Module A** | "Module B" (`moduleB_*`, `*_B_fig2`, `limma_B_*`) |
| Fig. 3, held-out-protein model | **Module B** | "Module A" (`moduleA_*`, `published_moduleA_*`, `*_A_fig3`) |
| Fig. 5, PPI refinement | Module C | "Module C" (`moduleC_*`) |
| Fig. 6 / 7e–f, single cell | Module D | `round2/b2_*`, `run_module_d.py` |

`FIGURE_INDEX.md` gives both labels: the research script and the package module.

## Environment variables

The common helper (`common/recipe_bulk_core.py` + `pause_recomputed.py`) selects the network and the pausing input from two
environment variables. Some scripts set them in their own code, and the rest take them from the job wrappers in `code/jobs/`. The
final figures use:

* `RECIPE_PPI=published`: the original (published) protein–protein interaction network. Human:
  `ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_p.csv`. Mouse: `msppi_matrixppiebilr2BIOGRID_corum_uniport.csv`.
* `RECIPE_PAUSE=original_mousekd`: corrected pausing input. Human uses the published NC and KD pausing columns unchanged. For mouse,
  NC is the published column. KD is replaced by the mean of the C18-4 KD1/KD2 high-pause counts at tau = 3.3 (from
  `pause_tau_sweep_20261021`), because the published mouse KD column came from a different experiment.

The generic CPU wrapper `jobs/cpu_py.sbatch` exports `RECIPE_PPI=string_v2 RECIPE_PAUSE=recomputed` as defaults. Each figure's job
wrapper or script overrides them where the model input matters, so the wrapper listed in `FIGURE_INDEX.md` gives the setting that
applies. The S27/S33 wrappers export `RECIPE_PAUSE=recomputed` for the external datasets. They run frozen checkpoints that were trained
on the original network (`ORIG_MODE`, `orig_hook.py`).

## How to run

1. Create the environment described in `environment/README.md`: Python 3.11 venv from `environment/requirements-revision-python311.txt`,
   R 4.4.0 with limma and RRHO. The GO scripts (`fig23_go_matchedN.py`, `fig3_ppi_swap/go_gprofiler.py`) query the g:Profiler web API
   and need internet access.
2. Remap the absolute roots (see above) and provide the inputs. The `RECIPE/data` files ship with this repository. The author's
   original data, checkpoints and public datasets must be obtained separately.
3. Run a script directly with `python -u code/<path>.py <args>` (R: `Rscript code/<path>.R <args>`), using the arguments in the
   corresponding wrapper. On the cluster, the wrappers ran through two generic Slurm scripts that take the job from environment
   variables. `jobs/gpu_t18_array.sbatch` runs `bash $SCRIPT` (GPU, array jobs; `$SLURM_ARRAY_TASK_ID` selects species and seed).
   `jobs/cpu_py.sbatch` runs `$CMD`, or `python -u $SCRIPT $ARGS` if `CMD` is unset (CPU). An example call is
   `sbatch --array=0-19 --export=ALL,SCRIPT=code/jobs/gpu_t18_mB_nbsl10.sh code/jobs/gpu_t18_array.sbatch`. Account, partition
   and resource lines (`#SBATCH`) are cluster-specific.
4. Order: training scripts write checkpoints and predictions to `results/`. The figure scripts read those and write to
   `deliverables_round2/`.

Some scripts are copied because a wrapper or a copied script calls them, even though no final panel depends on them. Examples are
`v2_pausefix/moduleB_full_oldppi.py` and `rebuttal/oldppi_moduleB_predict.py` (the `TASK=mB` branch of
`gpu_t18_oldppi_orig_arr.sh`), `figs_v2/fig23_go_matchedN_ortho.py`, `figs_v2/fig7_panels_v9.py` and `rebuttal/s13a_knn_scold.py`.
They are kept so that every wrapper is complete.

## Single-cell analyses (Figure 6, Figure 7f, Supplementary Fig. S6)

The single-cell chain was rerun after the audit found that its three phases (phase-0 bulk self-learning, stage-1 fine-tuning, stage-2
per-cell gene–gene kNN graph) used three different gene splits and that stage 2 early-stopped on the test genes, so most "held-out"
genes had been training labels. In the revision:

* one gene split is used by all three phases and by every baseline: `RECIPE/data/splits/single_cell_split_rs{0,5,12,1105,1}.csv`
  (3,044 train / 508 validation / 507 test genes; `code/round2/build_unified_sc_split.py`, env `SPLIT_SEED`);
* stage 2 early-stops on the validation genes and keeps the best-validation weights (`code/round2/b2_fig6_chain_v4_usplit.py`); test genes
  are evaluated once;
* the single-cell baselines of the first submission were replaced: they did not predict held-out genes (see
  `RECIPE/benchmarks/single_cell/README.md`). The new baselines (`code/round2/sc_percell_baselines.py`, `code/round2/sc_fair_baselines.py`;
  package CLI `RECIPE/benchmarks/single_cell/run_single_cell_baselines.py`) use the same label, genes and split as RECIPE and are tuned on
  the validation genes.

Inputs that are not package data are in `inputs/single_cell/` (per-fraction pausing, ID mappings, the original Figure 6 notebook with the
cell-cycle marker lists; the An et al. 2020 bulk proteomics table must be downloaded, see its README).

## Missing or not included

* **MISSING:** `independent_ppi_validation` (imported inside `main()` of `v2_reruns/heldout_ppi_recovery_20261021/heldout_ppi_recovery.py`
  and of `v2_pausefix/heldout_ppi_recovery_20261021/heldout_ppi_recovery.py`, human only, through
  `sys.path` entry `…/server_b/code/<v2_reruns|v2_pausefix>/independent_ppi_validation_20261021`). That directory does not exist on
  the analysis cluster. The import runs only when `heldout_ppi_recovery.py` is executed as a script. The Fig. 5 / S18 scripts import
  the module only for its functions.
* Fig. 6 d/e: training runner and evaluation are in `code/scrna_t16/` (`run_scrna_oldppi.sh`, `job_scrna_oldppi.sh`,
  `eval_fig6de_pairs.py`) with the author's training scripts in `code/_external/from_A_scRNA_knn_20261030/`; the PDFs in the
  deliverable folder were copied from an identical earlier run, hence "pending" until regenerated.
* Not included yet: the updated S7 seed set, the S23 stability rerun on the new single-cell chain, scTranslator on the new gene
  splits, and the result tables of the five-split single-cell runs. These panels are marked "pending" in `FIGURE_INDEX.md`.
* Files generated at run time are not shipped: `limma.R` in the results folders is written by `log2fc_concordance*.py` from an
  embedded string, and `supp_s23_cf_oldstyle_v3.py` writes its own `limma.R` the same way.
