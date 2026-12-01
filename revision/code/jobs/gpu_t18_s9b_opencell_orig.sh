# T18 (10 Nov, user): S9b = OpenCell deep HEK293T proteome as label, bottom 50% by its own abundance, 10% withheld, + random test,
# current models (old unknown PPI, published pausing columns), 20 seeds over two array tasks. Same script as cpu_r1c2_pub_opencell*.sh.
set -e
export RECIPE_PPI=published RECIPE_PAUSE=original_mousekd; cd /scratch/luyingsu/recipe/revision/server_b/code/rebuttal
R=/scratch/luyingsu/recipe/revision/server_b/deliverables_round2/rebuttal_v8/result/S9b_opencell_runs/opencell_low50hide10_oldppi_orig
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then O=$R; S="0 1 8 12 48 2 3 4 5 6"; else O=${R}_extraseeds; S="7 9 10 11 13 14 15 16 17 18"; fi
[ -e $O ] && { echo "$O exists, stop"; exit 1; }
python -u partial_lowabund_public293t.py $O --dataset opencell --low 0.50 --hide 0.10 --random-test 0.0833 --seeds $S
