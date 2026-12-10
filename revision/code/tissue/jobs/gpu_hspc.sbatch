#!/bin/bash
#SBATCH --account=rrg-junding_gpu
#SBATCH --gpus=h100_2g.20gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/lustre10/scratch/luyingsu/recipe/revision/server_b/code/figs_v2/logs/%x_%j.out
# 7 Dec: external validation B = RECIPE on Wang 2025 HSPC low-input Ribo-seq (5-fold CV, pooled Zaro 2020 label) + stage evaluation
set -euo pipefail
module load StdEnv/2023 python/3.11.5
source /lustre10/scratch/luyingsu/recipe/venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi -L
O=/lustre10/scratch/luyingsu/recipe/revision/server_b/results/hspc_wang2025/${OUT_TAG:-cv5}
cd /lustre10/scratch/luyingsu/recipe/revision/server_b
python -u code/tissue/hspc_recipe.py $O
python -u code/tissue/hspc_eval.py $O
