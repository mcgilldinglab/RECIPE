#!/bin/bash
#SBATCH --account=def-junding_gpu
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/luyingsu/recipe/revision/server_b/code/figs_v2/logs/%x_%A_%a.out
# T18: array wrapper (copy of gpu_job_bash.sbatch with 1 CPU / 8G and def-junding_gpu); runs $SCRIPT
module load StdEnv/2023 python/3.11.5 r/4.4.0
source /scratch/luyingsu/recipe/venv/bin/activate
export R_LIBS_USER=/scratch/luyingsu/recipe/rlib
nvidia-smi -L
bash $SCRIPT
