# 10 Dec: SVM percell timed out (3 h, ~29 min/seed) in 28994133 tasks i%11==2. Rerun only the seeds missing from s$S/percell (per-seed files kept) into s$S/percell_svmrest; merge runs.csv afterwards. Array i: split SL[i].
set -euo pipefail; SL=(3 4 6 10 13 14 17 18 19 20); S=${SL[$SLURM_ARRAY_TASK_ID]}
R=/scratch/luyingsu/recipe; G=$R/github_RECIPE_r3/RECIPE; D=$G/data; B=$R/revision/server_b/results/confirm_new_splits/baselines_10seeds/s$S
MISS=""; for sd in 0 6 7 8 12 15 24 42 48 123; do [ -f $B/percell/SVM_seed$sd.csv ] || MISS="$MISS $sd"; done; echo "split $S missing:$MISS"
[ -z "$MISS" ] && exit 0
python -u $G/benchmarks/single_cell/run_single_cell_baselines.py --method SVM --level percell --input-normalization libsize \
  --expression-csv $D/single_cell/expression_raw.csv --cell-meta-csv $D/single_cell/metadata.csv --condition-column fraction --reference-condition Rich \
  --protein-csv $D/pausing/cds_annotations.csv --protein-id-column transcript_id_x --protein-column NC3 --median-csv $D/bulk/human_reference.csv \
  --split-csv $R/revision/server_b/results/sc_unified_split/single_cell_split_rs$S.csv --seeds $MISS --save-matrix --output-dir $B/percell_svmrest
