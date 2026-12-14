# 12 Dec: eval of the k-sensitivity runs (copy of cpu_m1_noppi_r4L1_eval.sh). Array i: k KL[i / 10], split SL[i % 10].
set -euo pipefail; KL=(5 10 15 20 30 50); SL=(3 4 6 10 13 14 17 18 19 20)
K=${KL[$((SLURM_ARRAY_TASK_ID / 10))]}; S=${SL[$((SLURM_ARRAY_TASK_ID % 10))]}; export SPLIT_SEED=$S
R=/scratch/luyingsu/recipe; SB=$R/revision/server_b; M=$SB/results/ksens_r4L1/k$K/s$S/single_cell_v2; E=$SB/results/ksens_r4L1/k$K/eval/s$S
cd $SB; python -u code/round2/fig6_redraw.py $E/fig6_stats ksens_k${K}_s$S $(ls $M/prediction_condition_seed*.csv | sort -V)
for f in $(ls $M/prediction_condition_seed*.csv | sort -V); do sd=$(basename $f .csv | sed 's/prediction_condition_seed//')
  python -u code/rebuttal/fig6_fc_panels.py $E/fc_seed$sd $f; python -u code/rebuttal/fig6_top_panels.py $E/top_seed$sd $f; done
