# T18 (10 Nov, user): S10 on the current models (old unknown PPI, published pausing), 10% of the lost proteins withheld, + random test,
# edge-only, 20 seeds (as S9) over two array tasks. Output under rebuttal_v8/result.
set -e
export RECIPE_PPI=published RECIPE_PAUSE=original_mousekd; cd /scratch/luyingsu/recipe/revision/server_b/code/rebuttal
R=/scratch/luyingsu/recipe/revision/server_b/deliverables_round2/rebuttal_v8/result/S10_hide10_runs/depth_within_dilution_edgeonly_hide10_oldppi_orig
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then O=$R; S="0 1 8 12 48 2 3 4 5 6"; else O=${R}_extraseeds; S="7 9 10 11 13 14 15 16 17 18"; fi
[ -e $O ] && { echo "$O exists, stop"; exit 1; }
EDGE_ONLY=1 HIDE=0.10 SEEDS="$S" python -u partial_depth_within_dilution_seeds_hide_orig.py $O
