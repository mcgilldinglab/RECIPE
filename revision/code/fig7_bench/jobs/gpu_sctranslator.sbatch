#!/bin/bash
#SBATCH --account=rrg-junding_gpu
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --job-name=sctr_f7
#SBATCH --output=/lustre10/scratch/luyingsu/recipe/revision/server_b/logs/fig7_bench/%x_%A_%a.out
# Array task -> (split, seed): SPLITS x SEEDS, row-major. env: SPLITS, SEEDS, EPOCHS, OUT
set -euo pipefail
ROOT=/lustre10/scratch/luyingsu/recipe
module load StdEnv/2023 python/3.11.5
source $ROOT/venv/bin/activate
export PYTHONPATH=$ROOT/pylib_bench:${PYTHONPATH:-}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
read -ra SP <<< "${SPLITS:-0 5 12 1105 1}"; read -ra SD <<< "${SEEDS:-0 8 12 24 48}"
i=${SLURM_ARRAY_TASK_ID:-0}; export SPLIT=${SP[$((i / ${#SD[@]}))]} SEED=${SD[$((i % ${#SD[@]}))]}
echo "split $SPLIT seed $SEED host $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv
python -u $ROOT/revision/server_b/code/fig7_bench/sctranslator_recipe_split.py
