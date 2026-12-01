# T18 (29 Nov, user: human Fig. 3 = published checkpoint seed 15, best on d/e/h of 31 human candidates, results/seed_rank_fig3_human): Figure 3 in the
# style of riboseq_figure3.pdf; mouse = retrained seed 32 (pending the user's final choice); GO matched N, g:SCS, mouse with Mus musculus GO;
# RRHO in the original orientation (NC at the origin), 100 permutations. Otherwise identical to cpu_t18_fig3_oldstyle_h8m32.sh.
set -euo pipefail; cd /scratch/luyingsu/recipe/revision/server_b
P=results/v2_reruns/pausefix; O=$P/log2fc_concordance_oldppi_orig3; T=fig3_h15pub_m32
L=$P/log2fc_concordance_$T; M=$P/topn_overlap_venn_medianaligned_$T; RR=results/r2c2_rrho_${T}_oldorient; D=deliverables_round2/revised_figures_${T}_oldstyle
mkdir $L $M $RR $D  # new folders; fail if they exist
for x in "human results/fig3_published_orig/human/seed15 A_pub" "mouse results/fig3_retrain_orig/mouse/seed32 A_oldppi"; do set -- $x; sp=$1; S=$2; tag=$3
  for f in ${sp}_limma_measured ${sp}_limma_riboseq; do cp -p $O/$f.csv $O/$f.input.csv $L/; done
  cp -p $S/${sp}_limma_$tag.csv $L/${sp}_limma_A_fig3.csv; cp -p $S/${sp}_limma_$tag.input.csv $L/${sp}_limma_A_fig3.input.csv
  cp -p $S/${sp}_limma_${tag}_medianaligned.csv $M/${sp}_limma_A_fig3_medianaligned.csv
  cp -p $S/${sp}_limma_${tag}_medianaligned.input.csv $M/${sp}_limma_A_fig3_medianaligned.input.csv
done
module load gcc/12.3 r/4.4.0 r-bundle-bioconductor/3.20; unset PYTHONPATH
Rscript code/figs_v2/rrho_hypermat_oldorient.R $RR $L $M 100 A_fig3
source /scratch/luyingsu/recipe/venv/bin/activate
python -u code/figs_v2/fig23_go_matchedN.py $D/Fig3 3 $L A_fig3 human,mouse
python -u code/figs_v2/fig3_oldstyle.py $D/Fig3.pdf $P/moduleA_published_orig/human/seed15/predictions.csv $P/moduleA_retrain_orig/mouse/seed32/predictions.csv $D/Fig3 $RR
python - <<PY
import fitz
o = fitz.open("deliverables_round2/figures/oldfigure/riboseq_figure3.pdf"); n = fitz.open("$D/Fig3.pdf")
out = fitz.open(); p = out.new_page(width=1244, height=617); p.show_pdf_page(fitz.Rect(0, 0, 612, 616.2), o, 0); p.show_pdf_page(fitz.Rect(632, 0, 1244, 616.2), n, 0)
out.save("$D/Fig3_old_vs_new.pdf")
PY
