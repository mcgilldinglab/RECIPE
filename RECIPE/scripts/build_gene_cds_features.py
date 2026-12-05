"""Rebuild data/single_cell/gene_cds_features.csv (CDS codon features of the single-cell genes used by the condition module).

For every transcript of the single-cell expression matrix: CDS sequence from GENCODE v38 CDS coordinates on GRCh38 (exons joined in
genomic order, reverse-complemented on the minus strand), then log CDS length, Arg (CGN, AGA, AGG) and Leu (CTN, TTA, TTG) codon
fraction and log(1 + count).

Usage: python scripts/build_gene_cds_features.py --cds-csv gencode38_cds.csv --genome GRCh38.primary_assembly.genome.fa
       (gencode38_cds.csv: transcript_id, seqnames, Strand, Start, End with ';'-separated exon coordinates)
"""
import argparse
from pathlib import Path

import pandas as pd
import pysam

from recipe.single_cell_v2 import cds_codon_features, strip_version

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cds-csv", required=True)
    ap.add_argument("--genome", required=True)
    ap.add_argument("--expression-csv", default=str(ROOT / "data/single_cell/expression_raw.csv"))
    ap.add_argument("--output", default=str(ROOT / "data/single_cell/gene_cds_features.csv"))
    args = ap.parse_args()
    genes = strip_version(pd.read_csv(args.expression_csv, index_col=0, usecols=[0]).index)
    cds = pd.read_csv(args.cds_csv)
    cds["tx"] = strip_version(cds.transcript_id)
    cds = cds[cds.tx.isin(set(genes))].drop_duplicates("tx")
    fasta = pysam.FastaFile(args.genome)
    comp = str.maketrans("ACGTN", "TGCAN")
    seqs = {}
    for r in cds.itertuples():
        starts = [int(x) for x in str(r.Start).split(";")]
        ends = [int(x) for x in str(r.End).split(";")]
        s = "".join(fasta.fetch(r.seqnames, a - 1, b) for a, b in sorted(zip(starts, ends))).upper()
        seqs[r.tx] = s.translate(comp)[::-1] if r.Strand == "-" else s
    feats = cds_codon_features(seqs, genes).dropna()
    feats.index.name = "transcript_id"
    feats.round(6).to_csv(args.output)
    print(f"wrote {args.output}: {len(feats)} transcripts")


if __name__ == "__main__":
    main()
