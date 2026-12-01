# T18 (29 Nov, user: Figure 4 / S5 on the published 39 challenging proteins, released list read by the code): build the tables (supplementary list,
# well-predicted sets, GO, STRING edges, S5 pathway and cutoff panels), then draw Figure 4 in the style of riboseq_figure4.pdf.
set -euo pipefail; cd /scratch/luyingsu/recipe/revision/server_b; D=deliverables_round2/revised_figures_fig4_39
mkdir $D  # new folder; fails if it exists
source /scratch/luyingsu/recipe/venv/bin/activate
python -u code/figs_v2/fig4_39_build.py $D deliverables_round2/revised_figures_fig4_unified27/lists
python -u code/figs_v2/fig4_oldstyle_39.py $D/Fig4_oldstyle/Fig4.pdf deliverables_round2/revised_figures_fig4_unified27/lists $D
python - <<PY
import fitz
o = fitz.open("deliverables_round2/figures/oldfigure/riboseq_figure4.pdf"); n = fitz.open("$D/Fig4_oldstyle/Fig4.pdf")
out = fitz.open(); p = out.new_page(width=1244, height=570); p.show_pdf_page(fitz.Rect(0, 0, 612, 569.4), o, 0); p.show_pdf_page(fitz.Rect(632, 0, 1244, 569.4), n, 0)
out.save("$D/Fig4_oldstyle/Fig4_old_vs_new.pdf")
PY
