"""Download and process the HEK293T AHA translatome of An et al. (2020) used by the single-cell condition module.

Source: An, H. et al. Systematic quantitative analysis of ribosome inventory during nutrient stress. Nature 583, 303-309 (2020),
Supplementary Table 6, sheet 'Fig.4d': TMT-MS3 of AHA-labelled (newly synthesised) proteins after 3 h of Torin1 or single amino-acid
withdrawal (UT, Tor, Arg, Lys, Leu; 3 replicates each). The '_sc' values (scaled after subtraction of the negative-control channel,
no loading normalisation, as published) are kept. UniProt accessions are mapped to Ensembl transcripts with
data/single_cell/uniprot_transcript_map.csv (first mapping per accession, first accession per transcript).

Usage: python scripts/prepare_translatome_an2020.py [--xlsx LOCAL_FILE] [--output data/single_cell/translatome_an2020.csv]
"""
import argparse
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-020-2446-y/MediaObjects/41586_2020_2446_MOESM9_ESM.xlsx"
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--xlsx", default=None, help="local copy of 41586_2020_2446_MOESM9_ESM.xlsx (downloaded if omitted)")
    ap.add_argument("--output", default=str(ROOT / "data/single_cell/translatome_an2020.csv"))
    ap.add_argument("--map", default=str(ROOT / "data/single_cell/uniprot_transcript_map.csv"))
    args = ap.parse_args()
    xlsx = Path(args.xlsx) if args.xlsx else Path(args.output).with_name("41586_2020_2446_MOESM9_ESM.xlsx")
    if not xlsx.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, xlsx)
    raw = pd.read_excel(xlsx, sheet_name="Fig.4d", header=None)
    hdr = next(i for i in range(15) if raw.iloc[i].astype(str).str.contains("Gene Symbol").any())
    table = raw.iloc[hdr + 1:].copy()
    table.columns = raw.iloc[hdr].astype(str)
    mapping = pd.read_csv(args.map).drop_duplicates("uniprot").set_index("uniprot")
    table["transcript_id"] = table["UniProt ID"].astype(str).map(mapping["transcript_id"].astype(str).str.split(".").str[0])
    table = table.dropna(subset=["transcript_id"]).drop_duplicates("transcript_id")
    keep = [c for c in table.columns if c.endswith("_sc")]
    out = table[["transcript_id", "UniProt ID", "Gene Symbol"] + keep].rename(columns={"UniProt ID": "uniprot", "Gene Symbol": "symbol"})
    out.columns = [c[:-3] if c.endswith("_sc") else c for c in out.columns]
    out.to_csv(args.output, index=False)
    print(f"wrote {args.output}: {len(out)} proteins, columns {list(out.columns)}")


if __name__ == "__main__":
    main()
