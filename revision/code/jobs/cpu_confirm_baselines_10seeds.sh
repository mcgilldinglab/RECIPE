# 10 Dec (user: same 10 seeds as RECIPE for every method): copy of cpu_confirm_baselines.sh. 6 Dec: baselines on the 10 new splits with the v2 input (--input-normalization libsize), package script. Array i: split SL[i / 11], method/level CFG[i % 11].
set -euo pipefail; SL=(3 4 6 10 13 14 17 18 19 20); CFG=(RF:percell XGBoost:percell SVM:percell KRR:percell VanillaNN:percell NoModel:percell RF:gene XGBoost:gene SVM:gene KRR:gene VanillaNN:gene)
S=${SL[$((SLURM_ARRAY_TASK_ID / 11))]}; C=${CFG[$((SLURM_ARRAY_TASK_ID % 11))]}; M=${C%%:*}; LV=${C##*:}
R=/scratch/luyingsu/recipe; G=$R/github_RECIPE_r3/RECIPE; D=$G/data; O=$R/revision/server_b/results/confirm_new_splits/baselines_10seeds/s$S/$LV
python -u $G/benchmarks/single_cell/run_single_cell_baselines.py --method $M --level $LV --input-normalization libsize \
  --expression-csv $D/single_cell/expression_raw.csv --cell-meta-csv $D/single_cell/metadata.csv --condition-column fraction --reference-condition Rich \
  --protein-csv $D/pausing/cds_annotations.csv --protein-id-column transcript_id_x --protein-column NC3 --median-csv $D/bulk/human_reference.csv \
  --split-csv $R/revision/server_b/results/sc_unified_split/single_cell_split_rs$S.csv --seeds 0 6 7 8 12 15 24 42 48 123 $( [ $LV = percell ] && echo --save-matrix ) --output-dir $O
