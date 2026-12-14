# 12 Dec: eval of gpu_sameseed12_ksweep.sh. Array i: k KL[i].
set -euo pipefail; KL=(10 15 20 30 50); SL=(12)
K=${KL[$SLURM_ARRAY_TASK_ID]}; S=12; export SPLIT_SEED=$S
R=/scratch/luyingsu/recipe; SB=$R/revision/server_b; M=$SB/results/sameseed_r4L1/k$K/s$S/single_cell_v2/prediction_condition_seed$S.csv; E=$SB/results/sameseed_r4L1/k$K/eval/s$S
cd $SB; python -u code/round2/fig6_redraw.py $E/fig6_stats sameseed_k${K}_s$S $M
python -u code/rebuttal/fig6_fc_panels.py $E/fc_seed$S $M; python -u code/rebuttal/fig6_top_panels.py $E/top_seed$S $M
python -u code/rebuttal/figS6_panels.py $E/FigS6 $M
