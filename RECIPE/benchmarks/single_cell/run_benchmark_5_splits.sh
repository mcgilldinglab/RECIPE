#!/usr/bin/env bash
# Single-cell benchmark on RECIPE's gene splits: all methods + NoModel, per-cell (main) and gene level, with the input of RECIPE's
# revised single-cell model (library-size normalisation, --input-normalization libsize) and the package data.
# Usage: OUT=outputs/benchmarks [SPLITS="0 5 12 1105 1"] [NORM=libsize|log1p] bash run_benchmark_5_splits.sh
#   Split files: RECIPE/data/splits/single_cell_split_rs<seed>.csv (seeds 0 1 2 5 7 8 9 11 12 15 16 24 42 1105 shipped).
set -euo pipefail; HERE=$(cd "$(dirname "$0")" && pwd); D="$HERE/../../data"; OUT=${OUT:-outputs/benchmarks}
SPLITS=${SPLITS:-"0 5 12 1105 1"}; NORM=${NORM:-libsize}
EXPR="$D/single_cell/expression_raw.csv"; [ "$NORM" = log1p ] && EXPR="$D/single_cell/expression_normalized.csv"
for S in $SPLITS; do
  for M in RF XGBoost SVM KRR VanillaNN NoModel; do
    for L in percell gene; do
      [ $M = NoModel ] && [ $L = gene ] && continue
      python -u "$HERE/run_single_cell_baselines.py" --method $M --level $L --input-normalization "$NORM" \
        --expression-csv "$EXPR" --cell-meta-csv "$D/single_cell/metadata.csv" --condition-column fraction --reference-condition Rich \
        --protein-csv "$D/pausing/cds_annotations.csv" --protein-id-column transcript_id_x --protein-column NC3 \
        --median-csv "$D/bulk/human_reference.csv" --split-csv "$D/splits/single_cell_split_rs$S.csv" \
        --seeds 0 8 12 24 48 $( [ $L = percell ] && echo --save-matrix ) --output-dir "$OUT/split_s$S/$L"
    done
  done
done
