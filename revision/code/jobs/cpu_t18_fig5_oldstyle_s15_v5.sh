# T18 (29 Nov, user: Fig. 5 in the style of riboseq_figure5new2.pdf, compared panel by panel): Module C add, seed 15 (fig5_oldstyle.py); (v5: area-proportional Venn c/h with labels clear of each other + symmetric matrix display a/b/f/g, user 29 Nov)
# output deliverables_round2/revised_figures_seed15/Fig5_oldstyle/{Fig5.pdf, Fig5.png, Fig5_stats.csv, Fig5_old_vs_new.pdf}
set -euo pipefail; cd /scratch/luyingsu/recipe/revision/server_b; source /scratch/luyingsu/recipe/venv/bin/activate
D=deliverables_round2/revised_figures_seed15/Fig5_oldstyle_v5; mkdir $D
python -u code/figs_v2/fig5_oldstyle.py $D/Fig5.pdf 15
python - <<PY
import fitz
o = fitz.open("deliverables_round2/figures/oldfigure/riboseq_figure5new2.pdf"); n = fitz.open("$D/Fig5.pdf")
out = fitz.open(); p = out.new_page(width=1244, height=675); p.show_pdf_page(fitz.Rect(0, 0, 612, 674.7), o, 0); p.show_pdf_page(fitz.Rect(632, 0, 1244, 674.7), n, 0)
out.save("$D/Fig5_old_vs_new.pdf")
PY
