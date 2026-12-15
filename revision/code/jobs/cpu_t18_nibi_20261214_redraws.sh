# T18 (14 Dec 2026, Nibi): record of the figure redraws of 14 Dec. They were run interactively on the login node (each takes seconds
# to ~2 min); this file lists the exact commands so that they can be rerun as one CPU job (jobs/cpu_py.sbatch style).
# Every output goes to a new folder (the scripts refuse to overwrite). Data and statistics are unchanged unless stated.
set -euo pipefail; cd /scratch/luyingsu/recipe/revision/server_b
source /scratch/luyingsu/recipe/venv/bin/activate
export RECIPE_PPI=published RECIPE_PAUSE=original_mousekd
D=deliverables_round2; V=$D/rebuttal_v9/figs; R8=$D/rebuttal_v8/result; S=$D/revised_supplementary_seed15

# Fig. 7 (final): a-d as fig7_oldstyle.py with "Held-out Proteins" titles; former e removed; former f -> e (final single-cell benchmark)
python -u code/figs_v2/fig7_oldstyle_v3_final.py $D/revised_figures_seed15/Fig7_final_20261214

# S7: panels from cpu_t18_s7_v3_sctseeds.sh, then the panel-b title "Unmeasured" -> "Held-out" (text-only PDF edit)
python -u code/figs_v2/supp_s7_heldout_title.py $S/S7_ab_v3_sctseeds/S7.pdf $S/S7_heldout_20261214

# S6 (italic P): Rorqual figS6_panels.py with sci() -> $P$ and the Nibi data root; statistics byte-identical to the Rorqual FigS6_stats.csv.
# M = prediction matrix of the Fig. 6a model (split 6, seed 15, k 3), extracted from the Rorqual Fig. 6 transfer (fig6_rorqual_20261210.tar)
M=/scratch/luyingsu/recipe/_extract_rorqual_fig6_20261210_s6pred/revision/server_b/results/confirm_new_splits_r4L1/s6/single_cell_v2/prediction_condition_seed15.csv
S6_CD_H=3.3 SPLIT_SEED=6 python -u code/rebuttal/figS6_panels_italicP.py $S/S6_italicP_20261214/panels $M
python -u code/rebuttal/compose_figS6_letter.py $S/S6_italicP_20261214/panels $S/S6_italicP_20261214/FigS6_letter.pdf

# S9: OpenCell panel only (former b; same run, seed fixed in advance)
S9B_SEED=0 python -u code/rebuttal/figS9_opencell_only.py \
  --b $R8/S9b_opencell_runs/opencell_low50hide10_oldppi_orig $R8/S9b_opencell_runs/opencell_low50hide10_oldppi_orig_extraseeds --out $V/S9_opencell_only

# S13 a: k sensitivity of the final single-cell model (r4L1); the _italicP copy is the letter version (italic P, Liberation Sans mathtext)
python -u code/rebuttal/figS13a_ksens_r4L1.py $V/S13_v10_ksens
python -u code/rebuttal/figS13a_ksens_r4L1_italicP.py $V/S13_v10_ksens_italicP

# S15: predictions median-normalised on the linear scale (log2(x/median+1), as the MS data). The former additive log-scale shift
# (P - median + 1) made raw predictions < 0.25 negative; the "predicted difference > 0.1" counts change to 158/158 and 155/155
python -u code/rebuttal/r2c1_isoform_fig_v10_linnorm.py $V/S15_v10_linnorm

# S16 / S17: panel titles without the seed number
python -u code/figs_v2/s16_rrho_stats_v9_noseed.py $V/S16_noseed
python -u code/figs_v2/figR2C3_dep_scatter_reg_v9_noseed.py $V/S17_noseed

# S23: stability over the 100 runs of Fig. 6a (10 splits x 10 seeds); _noid = panel a labelled 1-10 instead of the split IDs
PR=/scratch/luyingsu/recipe/_extract_rorqual_20261210/fig7/revision/server_b/results/confirm_new_splits_r4L1/summary/per_run.csv
python -u code/rebuttal/fig_s23_stability_v10.py $PR $V/S23_v10_newfig6
python -u code/rebuttal/fig_s23_stability_v10_noid.py $PR $V/S23_v10_noid
python -u code/rebuttal/fig_s23_stability_v10_noid_italicP.py $PR $V/S23_v10_noid_italicP   # 15 Dec: italic P in the b label (letter version)

# S30: Figure 2a style (scatter, regression line, marginal histograms); same proteins and statistics as figs_v5_v9.py R9
python -u code/rebuttal/figS30_fig2a_style.py $V/S30_fig2a_style
