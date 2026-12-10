#!/bin/bash
#SBATCH --account=rrg-junding_gpu
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=ribonn_f7
#SBATCH --output=/lustre10/scratch/luyingsu/recipe/revision/server_b/logs/fig7_bench/%x_%j.out
set -euo pipefail
ROOT=/lustre10/scratch/luyingsu/recipe
module load StdEnv/2023 python/3.11.5
source $ROOT/venv/bin/activate
export PYTHONPATH=$ROOT/pylib_bench:${PYTHONPATH:-}
[ -s $ROOT/revision/server_b/results/fig7_bench/ribonn/prediction_input.txt ] || python -u $ROOT/revision/server_b/code/fig7_bench/ribonn_build_input.py
python -u $ROOT/revision/server_b/code/fig7_bench/ribonn_predict.py
