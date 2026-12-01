# T18 (29 Nov, user: Figs 3-6 with seed 15): Figure 4 on the published 39 (unchanged b-e), 4a / 4f from the published Module A checkpoint seed 15,
# f = under-predicted half (as the seed-0 version); 4a highlight = this seed's 70 largest deviations (recomputed, identity rule).
set -euo pipefail; cd /scratch/luyingsu/recipe/revision/server_b; source /scratch/luyingsu/recipe/venv/bin/activate
D=deliverables_round2/revised_figures_seed15/Fig4; mkdir $D
A_SEED=15 F_HALF=under python -u code/figs_v2/fig4_oldstyle_39_anyseed.py $D/Fig4.pdf deliverables_round2/revised_figures_fig4_unified27/lists deliverables_round2/revised_figures_fig4_39
python - <<PY
import fitz
o = fitz.open("deliverables_round2/figures/oldfigure/riboseq_figure4.pdf"); n = fitz.open("$D/Fig4.pdf")
out = fitz.open(); p = out.new_page(width=1244, height=570); p.show_pdf_page(fitz.Rect(0, 0, 612, 569.4), o, 0); p.show_pdf_page(fitz.Rect(632, 0, 1244, 569.4), n, 0)
out.save("$D/Fig4_old_vs_new.pdf")
PY
