# array index = split; phase 0 for C10 and SVEC, phase-0 seed = split seed, shared protein split (no seed picking)
set -euo pipefail; source /scratch/luyingsu/recipe/revision/server_b/code/scrna_split/common_gene.sh
S=${SPLITS[$SLURM_ARRAY_TASK_ID]}; SPL=$O/splits/protein_split_rs$S.csv
if [ ! -f $SPL ]; then  # 9 Dec: new split seed (e.g. 6) made here, same rule as the 9 Dec splits
  python -u $C/make_gene_splits.py $B/bulk_pseudobulk_intersection_order_by_ENSMUSP.csv $TRUTH $B/bulkProteomics_by_ENSMUSP.bulk_intersection.csv /lustre10/scratch/luyingsu/recipe/public/tissue_validation/orthologs/mouse_gene_tx_ensp_uniprot.tsv $O/splits $S
  python -u $C/check_leak_gene.py $SPL; fi
test -f $SPL; cd $P
for CO in C10 SVEC; do out=$O/split_s$S/phase0/$CO; if [ -f $out/summary.json ]; then echo "phase 0 $CO done, skipped"; continue; fi
  python -u $C/train_phase0_ensmusp_pseudobulk_raw_bulkprot.py --bundle-dir $B0 --ppi-path $PPI --output-dir $out --seed $S \
    --condition $CO --device $DEV --protein-split-csv $SPL
done
