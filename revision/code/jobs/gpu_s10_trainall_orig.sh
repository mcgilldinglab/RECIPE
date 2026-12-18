#!/bin/bash
#SBATCH --account=def-junding_gpu
#SBATCH --job-name=s10_trainall
#SBATCH --array=0-2
#SBATCH --gpus=h100_1g.10gb:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/luyingsu/recipe/revision/server_b/logs/s10_trainall_%A_%a.out
# 18 Dec (user, S10 retry): train on every non-lost protein of our HEK293T table (val 16.7% for early stopping, no random test),
# predict only the proteins lost at 100 / 20 / 4 ng; current models (published PPI, original_mousekd pausing), edge-only, 20 seeds.
set -euo pipefail
module load StdEnv/2023 python/3.11.5; source /scratch/luyingsu/recipe/venv/bin/activate
export RECIPE_PPI=published RECIPE_PAUSE=original_mousekd EDGE_ONLY=1 POOL=nonlost OMP_NUM_THREADS=1
cd /scratch/luyingsu/recipe/revision/server_b/code/rebuttal
R=/scratch/luyingsu/recipe/revision/server_b/deliverables_round2/rebuttal_v8/result/S10_trainall_lostonly_20261218/runs; mkdir -p $R
DS=(100 20 4); export DEPTHS=${DS[$SLURM_ARRAY_TASK_ID]}
python -u partial_depth_within_dilution_trainall_orig.py $R/${DEPTHS}ng
