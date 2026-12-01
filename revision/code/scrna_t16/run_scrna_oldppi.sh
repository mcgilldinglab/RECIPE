#!/bin/bash
# T18 copy (8 Nov, user): Fig. 6d/e on the old PPI (author's msppi_matrix_scbulk_BIOGRID_corum_uniport.csv); output results/scrna_oldppi. Otherwise identical to run_t16.sh.
# T16 (31 Oct): Figure 6d/e (nanoSPINS C10 / SVEC) rerun with the AUTHOR'S scripts (from_A_scRNA_knn_20261030, README_REPRODUCE.md)
# on our PPI network (STRING v12 v2, dense CSV in the 8,353-node bundle order). Same seeds for both conditions.
# Why: the RECIPE package copy of train_phase12 (split by cells, "split-safe" export) writes zero phase-2 hidden states for the cells
# of the other condition, so every cross-condition prediction collapsed (r ~ 0). The author's pipeline splits phase 2 by genes and
# exports the hidden states of ALL cells with train_phase3_ensmusp_from_phase2hidden_unpaired.py --only-export-hidden.
# Usage (from recipe/):  bash revision/server_b/code/scrna_t16/run_t16.sh phase0 COND SEED
#                        bash revision/server_b/code/scrna_t16/run_t16.sh pick                 (choose phase 0 per condition)
#                        bash revision/server_b/code/scrna_t16/run_t16.sh run COND SEED        (phases 1-3 for one run)
#                        bash revision/server_b/code/scrna_t16/run_t16.sh eval SEED [SEED ...]
set -euo pipefail
R=${RECIPE_ROOT:-$PWD}
P=$R/from_A_scRNA_knn_20261030
E=$P/_external_mnt_md0_luying
B=$P/data/ms_scbulk_bundle_8353_phase123_20260331/ENSMUSP
PPI=$B/msppi_matrix_scbulk_BIOGRID_corum_uniport.csv   # T18: author's original (old) PPI, as README_REPRODUCE.md
O=$R/revision/server_b/results/scrna_oldppi
TRUTH=$E/nanospins_protein_input_impute_to_ENSMUSP_20260329/sorted_by_training_bundle_order/protein_input_impute_by_ENSMUSP_full_order_with_NA.csv
MAP=$P/scproteomics/nanospins/d5lc01008j2.xlsx
DEV=${DEV:-cuda:0}
cd "$P"   # the author's scripts import each other from this folder

case "$1" in
phase0)  # phase 0 as README (bulk/pseudobulk, PPI graph); seeds 0 12 8 42 per condition
  C=$2; S=$3; out=$O/phase0/${C}_seed$S; test ! -e $out/summary.json
  python -u train_phase0_ensmusp_pseudobulk_raw_bulkprot.py --bundle-dir $P/data/ms_scbulk_bundle_8353_phase0 \
    --ppi-path $PPI --output-dir $out --seed $S --condition $C --device $DEV ;;
pick)    # as the author: best phase-0 val R2 among seeds 0/12/8/42, per condition -> $O/phase0/selected_<COND>
  for C in C10 SVEC; do
    best=$(grep -o '"best_val_r2": [-0-9.e]*' $O/phase0/${C}_seed*/summary.json | sort -t: -k3 -g | tail -1 | cut -d: -f1)
    ln -sfn "$(dirname $best)" $O/phase0/selected_$C; echo "$C -> $(dirname $best)"; done ;;
run)     # phases 1+2, hidden-cache export (all cells), phase 3; k = 7, 20 PCs as in the figure runs
  C=$2; S=$3; d=$O/phase23/$C/seed$S; test ! -e $d/phase3/reports/phase3_nanospins_summary.json
  p0=$O/phase0/selected_$C
  python -u train_phase12_ensmusp_scRNA_bulkprot.py --bundle-dir $B --phase0-summary $p0/summary.json --phase0-model $p0/best_model.pth \
    --ppi-path $PPI --output-root $d/phase12 --device $DEV --seed $S --condition $C --phase2-k-neighbors 7 --phase2-n-pcs 20
  python -u train_phase3_ensmusp_from_phase2hidden_unpaired.py --bundle-dir $B \
    --phase2-summary $d/phase12/phase2/phase2_summary.json --phase2-model $d/phase12/phase2/phase2_cell_graph_best.pth \
    --phase1-z $d/phase12/phase1/arrays_phase1_all_gene_z.npy --phase1-cell-names $d/phase12/phase1/phase1_cell_names.csv \
    --phase1-gene-names $d/phase12/phase1/phase1_all_gene_names.csv \
    --hidden-cache-root $d/phase2_hidden_cache --output-root $d/phase2_hidden_cache/noop_output \
    --device $DEV --seed $S --phase2-k-neighbors 7 --only-export-hidden
  python -u train_phase3_ensmusp_nanospins_matched.py --bundle-dir $B --hidden-cache-root $d/phase2_hidden_cache \
    --truth-csv $TRUTH --mapping-xlsx $MAP --output-root $d/phase3 --device $DEV --seed $S --condition $C \
    --phase3-k-neighbors 7 --phase3-n-pcs 20 ;;
eval)    # within- and cross-condition, seed-paired, all and unseen-by-source proteins
  shift; python -u $R/revision/server_b/code/scrna_t16/eval_fig6de_pairs.py $P $O/phase23 $O/fig6de_pairs "$@" ;;
*) echo "unknown step $1"; exit 1 ;;
esac
