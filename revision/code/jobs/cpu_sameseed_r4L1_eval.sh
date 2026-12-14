# 12 Dec: eval of the same-seed runs (Fig 6 / S6 stats, fold change, top proteins) + S6 panels. Array i as gpu_sameseed_r4L1.sh.
set -euo pipefail; KL=(3 5); SL=(0 5 15 12 8)
K=${KL[$((SLURM_ARRAY_TASK_ID / 5))]}; S=${SL[$((SLURM_ARRAY_TASK_ID % 5))]}; export SPLIT_SEED=$S
R=/scratch/luyingsu/recipe; SB=$R/revision/server_b; M=$SB/results/sameseed_r4L1/k$K/s$S/single_cell_v2/prediction_condition_seed$S.csv; E=$SB/results/sameseed_r4L1/k$K/eval/s$S
cd $SB; python -u code/round2/fig6_redraw.py $E/fig6_stats sameseed_k${K}_s$S $M
python -u code/rebuttal/fig6_fc_panels.py $E/fc_seed$S $M; python -u code/rebuttal/fig6_top_panels.py $E/top_seed$S $M
python -u code/rebuttal/figS6_panels.py $E/FigS6 $M
