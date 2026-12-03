# 3 Dec: Fig. 6a (held-out = test genes of THIS split), 6b/c, S6 for each split run (fig6_redraw.py with SPLIT_SEED).
set -euo pipefail; SL=(0 5 12 1105 1); S=${SL[$SLURM_ARRAY_TASK_ID]}; export SPLIT_SEED=$S
D=/scratch/luyingsu/recipe/revision/server_b/results/round2_b2/fig6_chain_v4_usplit/split_s$S
ls $D/seed*.csv >/dev/null || { echo "no matrices for split $S"; exit 1; }
cd /scratch/luyingsu/recipe/revision/server_b
python -u code/round2/fig6_redraw.py results/fig6_split_s6/split_s$S split_s$S $(ls $D/seed*.csv | sort -V)
