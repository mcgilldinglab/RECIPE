# T18 (29 Nov, user: mouse GO with Mus musculus annotations, Methods sentence to be changed accordingly): Figure 2, original style, human seed 12 /
# mouse seed 7; GO matched N, g:SCS, organism = mmusculus for mouse (fig23_go_matchedN.py, no ortholog mapping). Limma tables and the
# NC-origin RRHO of the h12m7 run are reused unchanged.
set -euo pipefail; cd /scratch/luyingsu/recipe/revision/server_b
P=results/v2_reruns/pausefix; T=nbsl20_h12m7; L=$P/log2fc_concordance_oldppi_$T; RR=results/r2c2_rrho_oldppi_${T}_oldorient
D=deliverables_round2/revised_figures_oldppi_${T}_mouseGO_oldstyle
mkdir $D  # new folder; fails if it exists
source /scratch/luyingsu/recipe/venv/bin/activate
python -u code/figs_v2/fig23_go_matchedN.py $D/Fig2 2 $L B_fig2 human,mouse
python -u code/figs_v2/fig2_oldstyle.py $D/Fig2.pdf $L $D/Fig2 $RR
python - <<PY
import fitz
o = fitz.open("deliverables_round2/figures/oldfigure/riboseq_figure2.pdf"); n = fitz.open("$D/Fig2.pdf")
out = fitz.open(); p = out.new_page(width=1244, height=619); p.show_pdf_page(fitz.Rect(0, 0, 612, 619), o, 0); p.show_pdf_page(fitz.Rect(632, 0, 1244, 619), n, 0)
out.save("$D/Fig2_old_vs_new.pdf")
PY
