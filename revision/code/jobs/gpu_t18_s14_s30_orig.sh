# T18 (30 Nov, user: letter figures on the original network). Array 0 = S14 OpenCell-only held-out model (opencell_heldout_model.py, unchanged;
# RECIPE_PPI=published, RECIPE_PAUSE=original_mousekd, seeds 0 1 8 12 48), 1 = S30 MS-undetected proteins on the original 11,619-node network
# (undetected_public_validation_orig.py; seeds 0 1 8 12 48).
set -euo pipefail; B=/scratch/luyingsu/recipe/revision/server_b
if [ $SLURM_ARRAY_TASK_ID -eq 0 ]; then
  export RECIPE_PPI=published RECIPE_PAUSE=original_mousekd; cd $B/code/rebuttal; python -u opencell_heldout_model.py $B/results/figR7_opencell_heldout_oldppi_orig
else
  cd $B/code/v2_reruns/undetected_public_validation_20261021; python -u undetected_public_validation_orig.py cuda
fi
