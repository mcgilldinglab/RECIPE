# 3 Dec (user): expression-only per-cell baselines on the SAME gene splits as the RECIPE split runs (split seeds 0 5 12 1105 1).
# Array index i: method = ML[i % 5], split = SL[i / 5]. Then fig6_redraw.py with this split's held-out genes.
set -euo pipefail; ML=(RF XGBoost SVM KRR VanillaNN); SL=(0 5 12 1105 1)
M=${ML[$((SLURM_ARRAY_TASK_ID % 5))]}; S=${SL[$((SLURM_ARRAY_TASK_ID / 5))]}; export SPLIT_SEED=$S FEATS=expr
cd /scratch/luyingsu/recipe/revision/server_b; O=results/sc_percell_baselines_expr_splits/split_s$S
python -u code/round2/sc_percell_baselines.py $M $O
python -u code/round2/fig6_redraw.py $O/fig6stats_$M $M $(ls $O/${M}_seed*.csv | sort -V)
