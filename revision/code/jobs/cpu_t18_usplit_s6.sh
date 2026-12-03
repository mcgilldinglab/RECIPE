# T18 (3 Dec): Fig. 6a-c + S6a-d statistics (fig6_redraw.py, unchanged) for every unified-split run; one array task per phase-0 seed.
# Figures are drawn for the first matrix of each tag (s14: seed7 first = candidate run).
set -euo pipefail; SL=(6 7 8 9 10 11 12 13 14 15 16 17 18 19); S=${SL[$SLURM_ARRAY_TASK_ID]}
D=/scratch/luyingsu/recipe/revision/server_b/results/round2_b2/fig6_chain_v4_usplit/scu_s$S
F=$(ls $D/seed*.csv | sort -V); [ "$S" = 14 ] && F="$D/seed7.csv $(echo "$F" | grep -v '/seed7.csv$')"
cd /scratch/luyingsu/recipe/revision/server_b
python -u code/round2/fig6_redraw.py results/fig6_usplit_s6/scu_s$S scu_s$S $F
