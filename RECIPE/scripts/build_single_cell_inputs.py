from __future__ import annotations

import argparse
import json
from pathlib import Path

from _bootstrap import add_src_to_path

add_src_to_path()

from recipe.config import SINGLE_CELL_TRANSFER_CONFIG
from recipe.data_construction import normalize_gene_by_cell_matrix


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CPM-normalise the packaged single-cell expression matrix. This is not the normalisation of the "
        "bundled expression_normalized.csv (original gene-specific scaling expected by the legacy single-cell model), "
        "which is never overwritten."
    )
    parser.add_argument("--expression-csv", default=str(SINGLE_CELL_TRANSFER_CONFIG.expression_csv))
    parser.add_argument(
        "--output-csv",
        default=str(Path(SINGLE_CELL_TRANSFER_CONFIG.expression_csv).with_name("expression_cpm.csv")),
    )
    parser.add_argument("--target-sum", type=float, default=1e6)
    parser.add_argument("--log1p", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing, different --output-csv.")
    args = parser.parse_args()
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    summary = normalize_gene_by_cell_matrix(
        expression_csv=args.expression_csv,
        output_csv=args.output_csv,
        target_sum=args.target_sum,
        log1p=args.log1p,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
