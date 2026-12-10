# 10 Dec r4L1 no-PPI eval. 8 Dec (r4 rerun, copy of cpu_confirm_eval.sh): Fig. 6 / S6 statistics for one new split (10 seeds, condition matrices) + fold-change and top-protein statistics for every seed.
set -euo pipefail; SL=(3 4 6 10 13 14 17 18 19 20); S=${SL[$SLURM_ARRAY_TASK_ID]}; export SPLIT_SEED=$S
R=/scratch/luyingsu/recipe; SB=$R/revision/server_b; M=$SB/results/confirm_new_splits_r4L1_noppi/s$S/single_cell_v2; E=$SB/results/confirm_new_splits_r4L1_noppi/eval/s$S
cd $SB; python -u code/round2/fig6_redraw.py $E/fig6_stats conf_noppi_s$S $(ls $M/prediction_condition_seed*.csv | sort -V)
for f in $(ls $M/prediction_condition_seed*.csv | sort -V); do sd=$(basename $f .csv | sed 's/prediction_condition_seed//')
  python -u code/rebuttal/fig6_fc_panels.py $E/fc_seed$sd $f; python -u code/rebuttal/fig6_top_panels.py $E/top_seed$sd $f; done
