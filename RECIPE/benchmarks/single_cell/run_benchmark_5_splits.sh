#!/usr/bin/env bash
# Single-cell benchmark on the five gene splits used for RECIPE (split seeds 0 5 12 1105 1): all methods, per-cell (main) and gene level.
# Usage: DATA=/path/to/inputs OUT=outputs/benchmarks bash run_benchmark_5_splits.sh
#   $DATA must contain sc11619genes422cell_normalized.csv, brforepridictmeta_dataall.csv, cds_annotations.csv, human_reference.csv
#   and the split files single_cell_split_rs{0,5,12,1105,1}.csv (RECIPE split format).
set -euo pipefail; HERE=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:-outputs/benchmarks}
for S in 0 5 12 1105 1; do
  for M in RF XGBoost SVM KRR VanillaNN; do
    for L in percell gene; do
      python -u "$HERE/run_single_cell_baselines.py" --method $M --level $L \
        --expression-csv "$DATA/sc11619genes422cell_normalized.csv" --cell-meta-csv "$DATA/brforepridictmeta_dataall.csv" \
        --condition-column fraction --reference-condition Rich \
        --protein-csv "$DATA/cds_annotations.csv" --protein-id-column transcript_id_x --protein-column NC3 \
        --median-csv "$DATA/human_reference.csv" --split-csv "$DATA/single_cell_split_rs$S.csv" \
        --seeds 0 8 12 24 48 $( [ $L = percell ] && echo --save-matrix ) --output-dir "$OUT/split_s$S/$L"
    done
  done
done
