# T18 (9 Nov, user: pick the best seed, especially mouse Fig. 3): every published Module A checkpoint with the published pausing columns
set -euo pipefail; cd /scratch/luyingsu/recipe/revision/server_b/code/rebuttal; source /scratch/luyingsu/recipe/venv/bin/activate; unset PYTHONPATH
for s in 1 18 48 52; do python -u published_moduleA_predict.py mouse $s; done
for s in 1 7 10 15 18 42 48 123; do python -u published_moduleA_predict.py human $s; done
