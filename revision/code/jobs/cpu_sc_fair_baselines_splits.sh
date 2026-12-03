# 3 Dec: gene-level baselines (sc_fair_baselines.py) on split seeds 0 5 12 1105 1 (supplementary).
set -euo pipefail; cd /scratch/luyingsu/recipe/revision/server_b
for S in 0 5 12 1105 1; do SPLIT_SEED=$S python -u code/round2/sc_fair_baselines.py results/sc_fair_baselines_splits/split_s$S; done
