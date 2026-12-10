#!/bin/bash
#SBATCH --account=rrg-junding_gpu
#SBATCH --gpus=h100_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/luyingsu/recipe/revision/server_b/code/figs_v2/logs/%x_%A_%a.out
# 4 Dec: scRNA-seq (Fig. 6d/e) shared-split runs; runs $SCRIPT
module load StdEnv/2023 python/3.11.5 r/4.4.0
source /scratch/luyingsu/recipe/venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi -L
bash $SCRIPT
