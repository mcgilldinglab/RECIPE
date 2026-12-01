# T18 (30 Nov, user: letter figures on the original network): S8 PPI robustness, original network + corrected pausing, seeds 0 1 8 12 48.
# Array 0-11 = species (human 0-5, mouse 6-11) x arm (none, remove 10/25 %, add 10/25 %, degree-preserving rewiring).
set -euo pipefail; export RECIPE_PPI=published RECIPE_PAUSE=original_mousekd
i=$SLURM_ARRAY_TASK_ID; SP=$([ $i -lt 6 ] && echo human || echo mouse)
ARMS=("--kinds none" "--kinds remove --fractions 0.10" "--kinds remove --fractions 0.25" "--kinds add --fractions 0.10" "--kinds add --fractions 0.25" "--kinds degree_rand")
cd /scratch/luyingsu/recipe/revision/server_b/code/v2_pausefix/ppi_robustness_20261021
python -u run_ppi_robustness_orig.py --species $SP ${ARMS[$((i % 6))]} --seeds 0 1 8 12 48 --device cuda
