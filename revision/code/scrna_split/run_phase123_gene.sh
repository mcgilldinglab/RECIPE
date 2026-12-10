# array index i: split = SPLITS[i / 5], training seed = TSEEDS[i % 5]. Phases 1/2 + hidden export + phase 3 for C10 and SVEC,
# leak check, Fig. 6d/e evaluation (within + cross condition), then the two large intermediate arrays are removed.
set -euo pipefail; source /scratch/luyingsu/recipe/revision/server_b/code/scrna_split/common_gene.sh
NT=${#TSEEDS[@]}; S=${SPLITS[$((SLURM_ARRAY_TASK_ID / NT))]}; T=${TSEEDS[$((SLURM_ARRAY_TASK_ID % NT))]}; SPL=$O/splits/protein_split_rs$S.csv
echo "split $S training seed $T"; cd $P
for CO in C10 SVEC; do
  p0=$O/split_s$S/phase0/$CO; test -f $p0/summary.json; d=$O/split_s$S/phase23/$CO/seed$T
  if [ -f $d/phase3/reports/phase3_nanospins_summary.json ] && [ -f $d/phase2_hidden_cache/phase2_hidden_all.npy ]; then
    echo "$CO seed $T already done, skipped"
  else
  python -u $C/train_phase12_ensmusp_scRNA_bulkprot.py --bundle-dir $B --phase0-summary $p0/summary.json --phase0-model $p0/best_model.pth \
    --ppi-path $PPI --output-root $d/phase12 --device $DEV --seed $T --condition $CO --phase2-k-neighbors 7 --phase2-n-pcs 20 --protein-split-csv $SPL
  python -u $P/train_phase3_ensmusp_from_phase2hidden_unpaired.py --bundle-dir $B \
    --phase2-summary $d/phase12/phase2/phase2_summary.json --phase2-model $d/phase12/phase2/phase2_cell_graph_best.pth \
    --phase1-z $d/phase12/phase1/arrays_phase1_all_gene_z.npy --phase1-cell-names $d/phase12/phase1/phase1_cell_names.csv \
    --phase1-gene-names $d/phase12/phase1/phase1_all_gene_names.csv \
    --hidden-cache-root $d/phase2_hidden_cache --output-root $d/phase2_hidden_cache/noop_output \
    --device $DEV --seed $T --phase2-k-neighbors 7 --only-export-hidden
  python -u $C/train_phase3_ensmusp_nanospins_matched.py --bundle-dir $B --hidden-cache-root $d/phase2_hidden_cache \
    --truth-csv $TRUTH --mapping-xlsx $MAP --output-root $d/phase3 --device $DEV --seed $T --condition $CO \
    --phase3-k-neighbors 7 --phase3-n-pcs 20 --protein-split-csv $SPL
  fi
  python -u $C/check_leak.py $SPL $p0/protein_split.csv $d/phase12/phase2/phase2_supervision_targets.csv $d/phase3/tables/phase3_nanospins_targets.csv
done; python -u $C/check_leak_gene.py $SPL
python -u $R/revision/server_b/code/scrna_t16/eval_fig6de_pairs.py $P $O/split_s$S/phase23 $O/split_s$S/fig6de_pairs/seed$T $T
for CO in C10 SVEC; do d=$O/split_s$S/phase23/$CO/seed$T
  rm -f $d/phase12/phase1/arrays_phase1_all_gene_z.npy $d/phase2_hidden_cache/phase2_hidden_all.npy; done
