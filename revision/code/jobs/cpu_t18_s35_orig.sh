# T18 (30 Nov): S35 partner abundance on the original network (CPU), separate from S18b.
set -euo pipefail; export RECIPE_PPI=published; cd /scratch/luyingsu/recipe/revision/server_b/code/v2_reruns; python -u partner_abundance_orig.py
