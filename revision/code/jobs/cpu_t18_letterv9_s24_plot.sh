# T18 letter v9: S24 (R22) plot from results/fig3_ppi_swap_oldppi_orig (after dep_rrho.R + go_gprofiler.py)
set -e
export RECIPE_PPI=published RECIPE_PAUSE=original_mousekd
source /scratch/luyingsu/recipe/venv/bin/activate
python -u /scratch/luyingsu/recipe/revision/server_b/code/rebuttal/figR12_R22_v9.py /scratch/luyingsu/recipe/revision/server_b/deliverables_round2/rebuttal_v9/figs/S24
