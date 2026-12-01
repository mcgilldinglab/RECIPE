# T18 (9 Nov, user): S9 rerun on the current models (old unknown PPI, published pausing columns / mouse KD = C18 sweep).
# Same design as figR2_low50_{a,b}.sh: bottom 50% by abundance, 30% withheld, + 8.33% random test; 20 seeds over two array tasks.
# Variant (user 10 Nov): as version 1 (random validation set) but 10% of the bottom-50% set withheld instead of 30%.
set -e
export RECIPE_PPI=published RECIPE_PAUSE=original_mousekd; cd /scratch/luyingsu/recipe/revision/server_b/code/rebuttal
R=/scratch/luyingsu/recipe/revision/server_b/deliverables_round2/rebuttal_v8/result/S9_hide10_runs/low50hide10_withrandomtest_oldppi_orig
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then O=$R; S="0 1 8 12 48 2 3 4 5 6"; else O=${R}_extraseeds; S="7 9 10 11 13 14 15 16 17 18"; fi
[ -e $O ] && { echo "$O exists, stop"; exit 1; }
python -u partial_lowabund_missingness.py $O --low 0.50 --hide 0.10 --random-test 0.0833 --seeds $S --species human mouse
