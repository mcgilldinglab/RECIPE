# T18 (8 Nov, user): Fig. 6d/e on the old PPI, fixed seed 72 for all four panels (as before: the seed with the highest minimum r over the panels)
set -euo pipefail; cd /scratch/luyingsu/recipe/revision/server_b; source /scratch/luyingsu/recipe/venv/bin/activate
FIX_SEED=72 python -u code/figs_v2/fig6de_panels_fixedseed_oldppi.py deliverables_round2/revised_figures_oldppi_nckd_m10/Fig6
