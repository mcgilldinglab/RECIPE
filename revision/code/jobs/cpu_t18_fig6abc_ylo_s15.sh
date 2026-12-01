# T18 (29 Nov, user): Fig. 6a-c, seed 15 (scold_s15/seed15), all three b/c columns incl. bulk proteomics (An et al. 2020 table copied to Nibi),
# y axis of b/c starting slightly below 0 (fig6_abc_panels_ylo.py); into revised_figures_seed15/Fig6, page recomposed.
set -euo pipefail; cd /scratch/luyingsu/recipe/revision/server_b; source /scratch/luyingsu/recipe/venv/bin/activate
test -s /scratch/luyingsu/recipe/public/sc_downstream/41586_2020_2446_MOESM9_ESM.xlsx
python -u code/rebuttal/fig6_abc_panels_ylo.py deliverables_round2/revised_figures_seed15/Fig6 results/round2_b2/fig6_chain_v3/scold_s15/seed15.csv
python -u code/figs_v2/compose_fig_only.py deliverables_round2/revised_figures_seed15 deliverables_round2/revised_figures_seed15/Fig6 6
