# array index = split; phase 0 for C10 and SVEC, phase-0 seed = split seed, shared protein split (no seed picking)
set -euo pipefail; source /scratch/luyingsu/recipe/revision/server_b/code/scrna_split/common.sh
S=${SPLITS[$SLURM_ARRAY_TASK_ID]}; SPL=$O/splits/protein_split_rs$S.csv; test -f $SPL; cd $P
for CO in C10 SVEC; do out=$O/split_s$S/phase0/$CO; if [ -f $out/summary.json ]; then echo "phase 0 $CO done, skipped"; continue; fi
  python -u $C/train_phase0_ensmusp_pseudobulk_raw_bulkprot.py --bundle-dir $B0 --ppi-path $PPI --output-dir $out --seed $S \
    --condition $CO --device $DEV --protein-split-csv $SPL
done
