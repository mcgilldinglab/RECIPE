# T18 (29 Nov, user): Figure 2 in the style of the original riboseq_figure2.pdf: Module B (notebook self loops, unknown PPI, original_mousekd),
# human seed 12, mouse seed 7 (best of 20 seeds for h/i/j, results/seed_rank_fig2_20seeds); GO as the Methods: matched N, g:SCS, mouse DEPs
# mapped to human ortholog gene symbols (g:Orth) and enriched against human GO:MF. RRHO in the original orientation (NC at the origin), 100 perm.
set -euo pipefail; cd /scratch/luyingsu/recipe/revision/server_b
P=results/v2_reruns/pausefix; R=results/fig2_oldppi_nbsl_10seeds; O=$P/log2fc_concordance_oldppi_orig3; T=nbsl20_h12m7
L=$P/log2fc_concordance_oldppi_$T; M=$P/topn_overlap_venn_medianaligned_oldppi_$T; RR=results/r2c2_rrho_oldppi_${T}_oldorient
D=deliverables_round2/revised_figures_oldppi_${T}_oldstyle
mkdir $L $M $RR $D  # new folders; fail if they exist
for x in "human 12" "mouse 7"; do set -- $x; sp=$1; S=$R/$sp/seed$2
  for f in ${sp}_limma_measured ${sp}_limma_riboseq; do cp -p $O/$f.csv $O/$f.input.csv $L/; done
  cp -p $S/${sp}_limma_B_oldppi.csv $L/${sp}_limma_B_fig2.csv; cp -p $S/${sp}_limma_B_oldppi.input.csv $L/${sp}_limma_B_fig2.input.csv
  cp -p $S/${sp}_limma_B_oldppi_medianaligned.csv $M/${sp}_limma_B_fig2_medianaligned.csv
  cp -p $S/${sp}_limma_B_oldppi_medianaligned.input.csv $M/${sp}_limma_B_fig2_medianaligned.input.csv
done
module load gcc/12.3 r/4.4.0 r-bundle-bioconductor/3.20; unset PYTHONPATH
Rscript code/figs_v2/rrho_hypermat_oldorient.R $RR $L $M 100
source /scratch/luyingsu/recipe/venv/bin/activate
python -u code/figs_v2/fig23_go_matchedN_ortho.py $D/Fig2 2 $L B_fig2 human,mouse
python -u code/figs_v2/fig2_oldstyle.py $D/Fig2.pdf $L $D/Fig2 $RR
python - <<PY
import fitz
o = fitz.open("deliverables_round2/figures/oldfigure/riboseq_figure2.pdf"); n = fitz.open("$D/Fig2.pdf")
out = fitz.open(); p = out.new_page(width=1244, height=619); p.show_pdf_page(fitz.Rect(0, 0, 612, 619), o, 0); p.show_pdf_page(fitz.Rect(632, 0, 1244, 619), n, 0)
out.save("$D/Fig2_old_vs_new.pdf")
PY
