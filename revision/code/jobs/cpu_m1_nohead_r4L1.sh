# 10 Dec r4L1 version. 8 Dec (review PR #6 M1, ablation b): base + smoothed deviation, no head, same condition module -> Fig. 6 / S6 stats, fold change, top panels.
set -euo pipefail; SL=(3 4 6 10 13 14 17 18 19 20); S=${SL[$SLURM_ARRAY_TASK_ID]}; export SPLIT_SEED=$S RUN_TAG=confirm_new_splits_r4L1
R=/scratch/luyingsu/recipe; SB=$R/revision/server_b; O=$SB/results/confirm_new_splits_r4L1/ablation_nohead/s$S; cd $SB
python -u code/round2/nohead_condition_ablation.py $S $O; f=$O/prediction_condition_nohead.csv
python -u code/round2/fig6_redraw.py $O/fig6_stats nohead_s$S $f; python -u code/rebuttal/fig6_fc_panels.py $O/fc $f; python -u code/rebuttal/fig6_top_panels.py $O/top $f
