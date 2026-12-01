# T18 (9 Nov, user): Fig. 5, Module C with the published pausing columns, thresholds 0.97 / 0.2, drawn seeds human 8 / mouse 7 (= Fig. 2)
set -euo pipefail; cd /scratch/luyingsu/recipe/revision/server_b/code/rebuttal
for sp in human mouse; do python -u fig5_refine_thr_oldppi_orig.py $sp 0.97 0.2 /scratch/luyingsu/recipe/revision/server_b/results/ppi_pair_encoding_oldppi_orig_refined_t0.97_d0.2/add/$sp/full; done
python -u fig5_user_panels_oldppi_orig_thr.py human add 8
python -u fig5_user_panels_oldppi_orig_thr.py mouse add 7
