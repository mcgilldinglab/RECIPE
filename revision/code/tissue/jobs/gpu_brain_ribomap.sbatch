#!/bin/bash
#SBATCH --account=rrg-junding_gpu
#SBATCH --gpus=h100_2g.20gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/lustre10/scratch/luyingsu/recipe/revision/server_b/code/figs_v2/logs/%x_%j.out
# 7 Dec: RECIPE on RIBOmap mouse brain (whole-brain proteome label) + cell-type evaluation (Sharma 2015 isolated / cultured cells)
set -euo pipefail
module load StdEnv/2023 python/3.11.5
source /lustre10/scratch/luyingsu/recipe/venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi -L
O=/lustre10/scratch/luyingsu/recipe/revision/server_b/results/tissue_ribomap/${OUT_TAG:-s${SPLIT_SEED:-0}}
cd /lustre10/scratch/luyingsu/recipe/revision/server_b
python -u code/tissue/brain_ribomap_recipe.py $O
python -u code/tissue/brain_ribomap_eval.py $O
