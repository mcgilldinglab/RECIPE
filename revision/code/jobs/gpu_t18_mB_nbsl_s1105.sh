# T18 (30 Nov, user): Fig. 7a/c RECIPE seeds = 0 5 12 1105 1 -> Module B (nbsl, original network, corrected pausing) seed 1105, the only one
# missing. Array 0 = human, 1 = mouse; same scripts/settings as gpu_t18_fig7_missing.sh tasks 0-1.
set -euo pipefail; B=/scratch/luyingsu/recipe/revision/server_b; i=$SLURM_ARRAY_TASK_ID; SP=$([ $i -eq 0 ] && echo human || echo mouse)
export RECIPE_PAUSE=original_mousekd OUT_NAME=moduleB_oldppi_nbsl_10seeds
cd $B/code/v2_pausefix; python -u moduleB_full_oldppi_nbsl.py $SP 1105
cd $B/code/rebuttal; python -u oldppi_moduleB_predict_nbsl.py $SP 1105 $B/results/fig2_oldppi_nbsl_10seeds/$SP/seed1105
