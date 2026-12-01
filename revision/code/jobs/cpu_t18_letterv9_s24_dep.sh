# T18 letter v9: S24 downstream (limma DEP + RRHO) for the original-network Fig 3 PPI-swap runs (results/fig3_ppi_swap_oldppi_orig)
set -e
for tag in ppi_orig ppi9606 ppi9606v2; do for s in 8 12 0 1 48; do d=/scratch/luyingsu/recipe/revision/server_b/results/fig3_ppi_swap_oldppi_orig/$tag
Rscript /scratch/luyingsu/recipe/revision/server_b/code/fig3_ppi_swap/dep_rrho.R $d/pred_seed$s.csv $d/downstream_seed$s; done; done
echo done
