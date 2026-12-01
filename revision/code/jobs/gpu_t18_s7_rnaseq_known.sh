# T18 (30 Nov, user): RNA-seq RECIPE, original network. Array 0-4 = known-protein model (2511RNASEQ预测已知.ipynb cell 2, PPI changed to
# ppi_ebi_string as Figure 2), seeds 0 8 12 24 48 (S7a; seed 12 = S2c-f); array 5 = unknown-protein model seed 15 (S3c-f, = Figure 3 human seed).
set -euo pipefail; B=/scratch/luyingsu/recipe/revision/server_b; i=$SLURM_ARRAY_TASK_ID
if [ $i -le 4 ]; then S=(0 8 12 24 48); s=${S[$i]}; python -u $B/code/rebuttal/s7_rnaseq_recipe_known.py $s $B/results/s7_rnaseq_recipe_known_oldppi/seed$s
else python -u $B/code/rebuttal/s7_rnaseq_recipe.py 15 $B/results/s7_rnaseq_recipe_oldppi/seed15; fi
