#!/bin/bash
#SBATCH --account=def-junding_cpu
#SBATCH --job-name=s10_trainall_fig
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/luyingsu/recipe/revision/server_b/logs/s10_trainall_fig_%j.out
# 18 Dec: figure + stats (paired t over seeds, protein-level paired bootstrap) for gpu_s10_trainall_orig.sh
set -euo pipefail
module load StdEnv/2023 python/3.11.5; source /scratch/luyingsu/recipe/venv/bin/activate
export OMP_NUM_THREADS=1
D=/scratch/luyingsu/recipe/revision/server_b/deliverables_round2/rebuttal_v8/result/S10_trainall_lostonly_20261218
python -u /scratch/luyingsu/recipe/revision/server_b/code/rebuttal/figS10_trainall_lost_paired.py $D/runs $D/fig
