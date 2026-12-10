#!/bin/bash
#SBATCH --account=rrg-junding_gpu
#SBATCH --gpus=h100_2g.20gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/lustre10/scratch/luyingsu/recipe/revision/server_b/code/figs_v2/logs/%x_%j.out
# 7 Dec: same-tissue phase 0 = bulk RECIPE trained from scratch on P42 mouse brain Ribo-seq (GSE94982) -> P42 brain proteome (PXD025201)
set -euo pipefail
module load StdEnv/2023 python/3.11.5
source /lustre10/scratch/luyingsu/recipe/venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi -L
cd /lustre10/scratch/luyingsu/recipe/revision/server_b
python -u code/tissue/train_brain_bulk_phase0.py results/tissue_ribomap/phase0_p42brain
