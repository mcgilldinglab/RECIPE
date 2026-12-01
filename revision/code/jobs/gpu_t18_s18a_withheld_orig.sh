# T18 (10 Nov, user): S18a (withheld-interaction recovery) on the current models: old unknown PPI, RECIPE_PAUSE=original_mousekd, add encoder,
# withheld 5/10/25%, seeds 0 1 8 12 48 (as S8). Array 0-5 = (human, mouse) x (q05, q10, q25).
set -e; export RECIPE_PAUSE=original_mousekd
SPS=(human human human mouse mouse mouse); MS=(q05 q10 q25 q05 q10 q25); i=$SLURM_ARRAY_TASK_ID
O=/scratch/luyingsu/recipe/revision/server_b/deliverables_round2/rebuttal_v8/result/S18a_withheld_runs/add/${SPS[$i]}/${MS[$i]}
[ -e $O ] && { echo "$O exists, stop"; exit 1; }
cd /scratch/luyingsu/recipe/revision/server_b/code/rebuttal; ENCS=add python -u moduleC_pair_encoding_oldppi_orig_s18a.py ${SPS[$i]} ${MS[$i]} 0 1 8 12 48
