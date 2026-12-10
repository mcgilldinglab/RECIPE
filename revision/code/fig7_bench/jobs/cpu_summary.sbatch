#!/bin/bash
#SBATCH --account=def-junding_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --job-name=f7_summary
#SBATCH --output=/lustre10/scratch/luyingsu/recipe/revision/server_b/logs/fig7_bench/%x_%j.out
set -euo pipefail
module load StdEnv/2023 python/3.11.5
source /lustre10/scratch/luyingsu/recipe/venv/bin/activate
python -u /lustre10/scratch/luyingsu/recipe/revision/server_b/code/fig7_bench/summarize_fig7_bench.py
