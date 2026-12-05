# RECIPE Data Layout

This directory contains runtime inputs used by the RECIPE command-line workflows:

- `bulk/`: reference tables and sequence embeddings for bulk prediction.
- `networks/`: known and unknown protein-interaction graphs.
- `pausing/`: CDS annotations and pausing features.
- `single_cell/`: expression matrices, metadata, embeddings, and targets; `gene_cds_features.csv` (CDS length, Arg/Leu codon content; `scripts/build_gene_cds_features.py`) and `uniprot_transcript_map.csv` for the v2 condition module; `translatome_an2020.csv` is written by `scripts/prepare_translatome_an2020.py` (not shipped).
- `splits/`: fixed train/validation/test assignments.

See [`docs/data.md`](../docs/data.md) for the complete data inventory, Git LFS information, and external data downloads. See [`docs/reproduction.md`](../docs/reproduction.md) for data preparation and workflow-specific commands.
