#!/bin/bash
#SBATCH --account=def-junding_cpu
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --job-name=fig6_k5
#SBATCH --output=logs/fig6_k5_%j.out
# 12 Dec (user: show Fig 6 with the k-sensitivity choice k = 5): Fig 6 letter + S6 from results/ksens_r4L1/k5/s6 seed 15 (293T only; brain b/c and scRNA d/e unchanged).
set -euo pipefail
cd /lustre10/scratch/luyingsu/recipe/revision/server_b
source /lustre10/scratch/luyingsu/recipe/venv/bin/activate
export OMP_NUM_THREADS=1
set -x
RF=deliverables_round2/revised_figures; M=results/ksens_r4L1/k5/s6/single_cell_v2/prediction_condition_seed15.csv
mkdir -p $RF/assembled_fig6_letter_k5
FIG6A_PRED=$M python -u code/rebuttal/fig6_letter.py $RF/assembled_fig6_letter_k5/Fig6_letter_k5.pdf
SPLIT_SEED=6 python -u code/rebuttal/figS6_panels.py $RF/FigS6_k5_split6_seed15 $M
