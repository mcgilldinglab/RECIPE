# T18 (30 Nov): S13a k sweep with the four letter metrics (scold_s15 chain). New output folder.
set -euo pipefail; export RECIPE_PPI=published RECIPE_PAUSE=original_mousekd
python -u /scratch/luyingsu/recipe/revision/server_b/code/rebuttal/s13a_knn_scold_4m.py /scratch/luyingsu/recipe/revision/server_b/results/s13a_knn_scold_s15_4metrics
