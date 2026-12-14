# 12 Dec: per-k summary (summarize_confirm_new_splits.py with CONFIRM_DIR=results/ksens_r4L1/k<K>), then the k table.
set -euo pipefail; cd /lustre10/scratch/luyingsu/recipe/revision/server_b
for K in 5 10 15 20 30 50; do CONFIRM_DIR=results/ksens_r4L1/k$K python -u code/round2/summarize_confirm_new_splits.py > /dev/null; done
python -u code/v2_pausefix/ksens_r4L1_table.py
