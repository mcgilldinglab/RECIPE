# T18 (28 Nov, user: Fig. 2 also 20 seeds): the remaining 10 seeds per species (7 9 10 11 13-18) of the notebook-self-loop Module B run,
# identical to gpu_t18_mB_nbsl10.sh (unknown PPI, RECIPE_PAUSE=original_mousekd); same output folders (new seed subfolders; existing seeds are skipped).
set -euo pipefail
export RECIPE_PAUSE=original_mousekd OUT_NAME=moduleB_oldppi_nbsl_10seeds
S=(7 9 10 11 13 14 15 16 17 18); i=$SLURM_ARRAY_TASK_ID
SP=$([ $i -lt 10 ] && echo human || echo mouse); s=${S[$((i % 10))]}; echo "task $i: $SP seed $s"
B=/scratch/luyingsu/recipe/revision/server_b
cd $B/code/v2_pausefix; python -u moduleB_full_oldppi_nbsl.py $SP $s
cd $B/code/rebuttal; python -u oldppi_moduleB_predict_nbsl.py $SP $s $B/results/fig2_oldppi_nbsl_10seeds/$SP/seed$s
