# T18 (30 Nov, letter v9): CPU redraws with the final Figure 2 / 3 / 5 settings (fork task). Outputs deliverables_round2/rebuttal_v9/figs/<Sxx>.
set -euo pipefail; export RECIPE_PPI=published RECIPE_PAUSE=original_mousekd
B=/scratch/luyingsu/recipe/revision/server_b; V=$B/deliverables_round2/rebuttal_v9/figs; cd $B
python -u code/rebuttal/r2c1_isoform_fig_v9.py $V/S15
python -u code/figs_v2/s16_rrho_stats_v9.py $V/S16
python -u code/figs_v2/figR2C3_dep_scatter_reg_v9.py $V/S17
python -u code/rebuttal/r3c1_dep_within_protein_updown_v9.py $V/S19
python -u code/figs_v2/go_topk_venn_v9.py
R8=$B/deliverables_round2/rebuttal_v8/result
S9_SEEDS=human:15,mouse:0 S9B_SEED=0 python -u code/rebuttal/figS9_ab_scatter.py --a $R8/S9_hide10_runs/low50hide10_withrandomtest_oldppi_orig $R8/S9_hide10_runs/low50hide10_withrandomtest_oldppi_orig_extraseeds \
  --b $R8/S9b_opencell_runs/opencell_low50hide10_oldppi_orig $R8/S9b_opencell_runs/opencell_low50hide10_oldppi_orig_extraseeds --out $V/S9
mkdir -p $V/S21 $V/RevFig5
python - <<PY
import fitz
for src, dst in (("$B/deliverables_round2/revised_figures_fig3_h15pub_m32_oldstyle/Fig3.pdf", "$V/S21/FigS21_revised_Figure3.png"),
                 ("$B/deliverables_round2/revised_figures_seed15/Fig5_oldstyle_v5/Fig5.pdf", "$V/RevFig5/RevFig5_letter.png")):
    fitz.open(src)[0].get_pixmap(dpi=300).save(dst); print("->", dst)
PY
