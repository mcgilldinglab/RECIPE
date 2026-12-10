#!/bin/bash
#SBATCH --account=rrg-junding_gpu
#SBATCH --gpus=h100_2g.20gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=/lustre10/scratch/luyingsu/recipe/revision/server_b/code/figs_v2/logs/%x_%j.out
# 7 Dec: RECIPE on Ribo-ITP mouse oocytes / embryos (5-fold CV, stage-pooled proteome label) + stage evaluation (Kakihara 2025)
set -euo pipefail
module load StdEnv/2023 python/3.11.5
source /lustre10/scratch/luyingsu/recipe/venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi -L
O=/lustre10/scratch/luyingsu/recipe/revision/server_b/results/tissue_riboitp_embryo/${OUT_TAG:-cv5}
cd /lustre10/scratch/luyingsu/recipe/revision/server_b
python -u code/tissue/embryo_riboitp_recipe.py $O
python -u code/tissue/embryo_riboitp_eval.py $O
