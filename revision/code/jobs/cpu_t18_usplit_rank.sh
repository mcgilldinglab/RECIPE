# T18 (2 Dec): downstream statistics of every unified-split run (fig6_predp_scan.py) + both rankings (rank_usplit_runs.py).
set -euo pipefail; cd /scratch/luyingsu/recipe/revision/server_b; O=results/fig6_usplit_stats; mkdir -p $O
python -u code/round2/fig6_predp_scan.py $O/usplit_predp.csv $(ls results/round2_b2/fig6_chain_v4_usplit/scu_s*/seed*.csv | sort -V)
python -u code/round2/rank_usplit_runs.py $O/usplit_predp.csv $O
