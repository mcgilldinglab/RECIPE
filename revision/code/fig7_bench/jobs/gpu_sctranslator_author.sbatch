#!/bin/bash
#SBATCH --account=rrg-junding_gpu
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --job-name=sctr_auth
#SBATCH --output=/lustre10/scratch/luyingsu/recipe/revision/server_b/logs/fig7_bench/%x_%A_%a.out
# 10 Dec: scTranslator, user's fine-tune protocol on the unified split; array i -> split SL[i/10], seed SD[i%10] (same 10 seeds as RECIPE)
set -euo pipefail
ROOT=/lustre10/scratch/luyingsu/recipe
module load StdEnv/2023 python/3.11.5
source $ROOT/venv/bin/activate
export PYTHONPATH=$ROOT/pylib_bench:${PYTHONPATH:-}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
SL=(3 4 6 10 13 14 17 18 19 20); SD=(0 6 7 8 12 15 24 42 48 123)
i=${SLURM_ARRAY_TASK_ID:-0}; export SPLIT=${SL[$((i / 10))]} SEED=${SD[$((i % 10))]}
echo "split $SPLIT seed $SEED host $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv
python -u $ROOT/revision/server_b/code/fig7_bench/sctranslator_author_protocol.py
