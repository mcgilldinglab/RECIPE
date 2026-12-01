# T18 (28 Nov, user): Fig. 4 / S5 unified on the 27 challenging proteins: all original and reproduced protein lists + S5 pathway panel on the 27
# (published Module A checkpoints 8/0/12, notebook inputs). See code/figs_v2/fig4_lists_s5pathway.py.
set -euo pipefail; cd /scratch/luyingsu/recipe/revision/server_b; O=deliverables_round2/revised_figures_fig4_unified27
mkdir $O  # new folder; fails if it exists
source /scratch/luyingsu/recipe/venv/bin/activate
python -u code/figs_v2/fig4_lists_s5pathway.py $O
