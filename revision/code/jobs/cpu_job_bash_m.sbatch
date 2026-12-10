#!/bin/bash
#SBATCH --account=def-junding_cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/lustre10/scratch/luyingsu/recipe/revision/server_b/logs/r2_%x_%A_%a.out
# 10 Dec: generic CPU array wrapper; runs $SCRIPT with the project venv
module load StdEnv/2023 python/3.11.5
source /lustre10/scratch/luyingsu/recipe/venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
bash $SCRIPT
