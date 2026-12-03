# 3 Dec: per-cell baselines (sc_percell_baselines.py), one array task per method; then fig6_redraw.py (6a, 6b/c, S6) on the 5 seed matrices.
set -euo pipefail; ML=(RF XGBoost SVM KRR VanillaNN); M=${ML[$SLURM_ARRAY_TASK_ID]}
cd /scratch/luyingsu/recipe/revision/server_b; O=results/sc_percell_baselines_expr_20261203; export FEATS=expr
python -u code/round2/sc_percell_baselines.py $M $O
python -u code/round2/fig6_redraw.py $O/fig6stats_$M $M $(ls $O/${M}_seed*.csv | sort -V)
