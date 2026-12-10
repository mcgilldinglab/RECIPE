#!/bin/bash
#SBATCH --account=rrg-junding_gpu
#SBATCH --gpus=h100_2g.20gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/lustre10/scratch/luyingsu/recipe/revision/server_b/code/figs_v2/logs/%x_%j.out
# 10 Dec: RECIPE on mouse-tissue scRibo-seq (DATASET=epidermis|ee), 5-fold CV + level evaluation
set -euo pipefail
module load StdEnv/2023 python/3.11.5
source /lustre10/scratch/luyingsu/recipe/venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK RECIPE_SRC=/lustre10/scratch/luyingsu/recipe/github_RECIPE_r4/RECIPE/src
nvidia-smi -L
O=/lustre10/scratch/luyingsu/recipe/revision/server_b/results/scribo_tissue/${DATASET}_cv5
cd /lustre10/scratch/luyingsu/recipe/revision/server_b
python -u code/tissue/scribo_tissue_recipe.py $O
python -u code/tissue/scribo_tissue_eval.py $O
