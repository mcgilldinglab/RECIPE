# T18 (8 Nov, user: back to the published pausing columns; mouse KD = C18-KD): RECIPE_PAUSE=original_mousekd, old unknown PPI, 20 seeds,
# array 0-4 human, 5-9 mouse. TASK=mB: Module B Fig. 2 + replicate predictions + limma -> results/fig2_oldppi_20seeds_orig/<sp>; TASK=mC: Module C add -> ppi_pair_encoding_oldppi_orig
export RECIPE_PAUSE=original_mousekd OUT_NAME=moduleB_oldppi_full20_orig; set -e
G=("0 1 8 12" "48 2 3 4" "5 6 7 9" "10 11 13 14" "15 16 17 18"); i=$SLURM_ARRAY_TASK_ID
SP=$([ $i -lt 5 ] && echo human || echo mouse); SEEDS=${G[$((i % 5))]}; echo "task $TASK $SP seeds $SEEDS"
if [ "$TASK" = mB ]; then
  cd /scratch/luyingsu/recipe/revision/server_b/code/v2_pausefix; python -u moduleB_full_oldppi.py $SP $SEEDS
  cd /scratch/luyingsu/recipe/revision/server_b/code/rebuttal
  for s in $SEEDS; do python -u oldppi_moduleB_predict.py $SP $s /scratch/luyingsu/recipe/revision/server_b/results/fig2_oldppi_20seeds_orig/$SP/seed$s; done
else
  cd /scratch/luyingsu/recipe/revision/server_b/code/rebuttal; ENCS=add python -u moduleC_pair_encoding_oldppi_orig.py $SP full $SEEDS
fi
