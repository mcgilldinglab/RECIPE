#!/bin/bash
#SBATCH --account=rrg-junding_gpu
#SBATCH --gpus=h100_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/lustre10/scratch/luyingsu/recipe/revision/server_b/logs/r2_%x_%A_%a.out
# 10 Dec: generic GPU array wrapper (MIG 2g.20gb); runs $SCRIPT with the project venv
module load StdEnv/2023 python/3.11.5
source /lustre10/scratch/luyingsu/recipe/venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi -L
bash $SCRIPT
