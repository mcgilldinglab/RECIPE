# T18 (30 Nov, letter v9): S14 (OpenCell-only, original network), S34 (LCL, original network ensemble), S27/S33 (frozen original-network models:
# single = Figure 3 models, ensemble = five seeds) incl. the 32D Rbpms and neocortex datasets re-inferred through orig_hook. CPU.
set -euo pipefail; export RECIPE_PPI=published RECIPE_PAUSE=recomputed
B=/scratch/luyingsu/recipe/revision/server_b; X=/scratch/luyingsu/recipe/external; C=$B/code/rebuttal/r5c1_overview; V=$B/deliverables_round2/rebuttal_v9/figs
source /scratch/luyingsu/recipe/venv/bin/activate
for MODE in single ensemble; do
  export ORIG_MODE=$MODE
  python -u $C/run_with_orig_hook.py $X/rbpms_32d_hsc_20261107/code/eval_rbpms_32d_v9.py
  python -u $C/run_with_orig_hook.py $X/neocortex_harnett_20261107/code/eval_neocortex_v9.py
  CAP=$B/results/r5c1_capture_oldppi_${MODE}_20261130
  python -u $C/fig_r5c1_v7_split_v9.py $V/S27_S33/$MODE $V/S27_S33/$MODE/stats $CAP $CAP/deep $CAP/cl2
done
unset ORIG_MODE
cd $B/code/rebuttal; FIG_SUFFIX=_oldppi_orig python -u fig_four_metrics.py R7 $V/S14
python -u figR5_battle_v9.py $V/S34
