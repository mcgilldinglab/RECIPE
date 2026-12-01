# T18 (30 Nov, user: letter figures on the original network): S12 pausing threshold tau (2.5 3.0 3.3 4.0 5.0) x seeds 0 1 8 12 48, original
# network (RECIPE_PPI=published); pausing recomputed per tau by the script itself (pause_tau_sensitivity.py, unchanged). Array 0 human, 1 mouse.
set -euo pipefail; export RECIPE_PPI=published TAU_OUT=/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/base/pause_tau_sensitivity_oldppi_20261130
SP=$([ $SLURM_ARRAY_TASK_ID -eq 0 ] && echo human || echo mouse)
cd /scratch/luyingsu/recipe/revision/server_b/code/v2_reruns/pause_tau_sensitivity_20261021; python -u pause_tau_sensitivity.py $SP cuda
