# T18 letter v9 part 3: S8, S12, S22, S30, S31, S32 on the original network (published PPI) + corrected pausing (original_mousekd)
set -e
export RECIPE_PPI=published RECIPE_PAUSE=original_mousekd FIG_BASE=/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix
source /scratch/luyingsu/recipe/venv/bin/activate
echo "== S8"; python -u /scratch/luyingsu/recipe/revision/server_b/code/rebuttal/s8_check/fig_s8_v9.py /scratch/luyingsu/recipe/revision/server_b/deliverables_round2/rebuttal_v9/figs/S8
echo "== S22 baselines"; python -u /scratch/luyingsu/recipe/revision/server_b/code/v2_pausefix/baselines_four_metrics_v9.py
echo "== S12 S30 S22 figs"; python -u /scratch/luyingsu/recipe/revision/server_b/code/rebuttal/figs_v5_v9.py /scratch/luyingsu/recipe/revision/server_b/deliverables_round2/rebuttal_v9/figs/S12 R5; python -u /scratch/luyingsu/recipe/revision/server_b/code/rebuttal/figs_v5_v9.py /scratch/luyingsu/recipe/revision/server_b/deliverables_round2/rebuttal_v9/figs/S30 R9; python -u /scratch/luyingsu/recipe/revision/server_b/code/rebuttal/figs_v5_v9.py /scratch/luyingsu/recipe/revision/server_b/deliverables_round2/rebuttal_v9/figs/S22 R16noRNA
echo "== S31 S32"; python -u /scratch/luyingsu/recipe/revision/server_b/code/rebuttal/figR5_liver_mesc_v9.py /scratch/luyingsu/recipe/revision/server_b/deliverables_round2/rebuttal_v9/figs/S31_S32
echo done
