# T18 (30 Nov, user): S11 runtime / GPU memory on the original networks (PPI_SET=big), one full H100 as in the published legend.
set -euo pipefail; export PPI_SET=big; cd /scratch/luyingsu/recipe/revision/server_b/code/round2; python -u b3_scalability_orig.py
