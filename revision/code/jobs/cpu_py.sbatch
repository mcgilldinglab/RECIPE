#!/bin/bash
#SBATCH --account=def-junding_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/luyingsu/recipe/revision/server_b/code/figs_v2/logs/%x_%j.out
# generic small CPU job for T17 figure scripts: python $SCRIPT $ARGS (project venv, R 4.4 + Bioconductor 3.20 + rlib for R steps)
module load StdEnv/2023 python/3.11.5
[[ -n ${WITH_R:-} ]] && module load gcc/12.3 r/4.4.0 r-bundle-bioconductor/3.20   # R steps only (its python packages clash with pandas)
source /scratch/luyingsu/recipe/venv/bin/activate
export R_LIBS_USER=/scratch/luyingsu/recipe/rlib RECIPE_PPI=string_v2 RECIPE_PAUSE=recomputed
${CMD:-python -u $SCRIPT $ARGS}
