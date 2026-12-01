# T18 (30 Nov): Fig. 7 a-f with RECIPE seeds 0 8 12 24 48 on the original network (fig7_panels_v9.py, fig7_benchmark_panels_v9.py). CPU.
set -euo pipefail; cd /scratch/luyingsu/recipe/revision/server_b; source /scratch/luyingsu/recipe/venv/bin/activate
python -u code/figs_v2/fig7_panels_v9.py deliverables_round2/revised_figures_seed15/Fig7
python -u code/rebuttal/fig7_benchmark_panels_v9.py
