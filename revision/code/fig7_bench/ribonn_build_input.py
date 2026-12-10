"""Build RiboNN prediction input (tx_id, utr5_sequence, cds_sequence, utr3_sequence) for the transcripts of the single-cell
universe (RECIPE/data/splits/single_cell_split_rs0.csv order) from GENCODE v38 pc_transcripts.fa (header gives UTR5/CDS/UTR3).
Transcripts beyond RiboNN's training limits (5'UTR > 1,381 nt or CDS + 3'UTR > 11,937 nt) or without a CDS are listed as excluded."""
import gzip
from pathlib import Path
import pandas as pd

ROOT = Path("/lustre10/scratch/luyingsu/recipe")
FA = ROOT / "public/reference/human_gencode38/gencode.v38.pc_transcripts.fa.gz"
OUT = ROOT / "revision/server_b/results/fig7_bench/ribonn"; OUT.mkdir(parents=True, exist_ok=True)
want = pd.read_csv(ROOT / "github_RECIPE_r3/RECIPE/data/splits/single_cell_split_rs0.csv").transcript_id.astype(str).str.split(".").str[0]
wantset = set(want)

recs, hdr, seq = {}, None, []
def flush():
    if hdr is None: return
    f = hdr[1:].split("|"); tx = f[0].split(".")[0]
    if tx not in wantset: return
    reg = {p.split(":")[0]: tuple(map(int, p.split(":")[1].split("-"))) for p in f[7:] if ":" in p and p.split(":")[0] in ("UTR5", "CDS", "UTR3")}
    recs[tx] = ("".join(seq), reg)
with gzip.open(FA, "rt") as fh:
    for line in fh:
        if line.startswith(">"):
            flush(); hdr, seq = line.strip(), []
        else:
            seq.append(line.strip())
    flush()

rows, excl = [], []
for tx in want:
    if tx not in recs: excl.append((tx, "not in pc_transcripts")); continue
    s, reg = recs[tx]
    if "CDS" not in reg: excl.append((tx, "no CDS")); continue
    c0, c1 = reg["CDS"]; u5 = s[:c0 - 1]; cds = s[c0 - 1:c1]; u3 = s[c1:]
    if len(u5) > 1381 or len(cds) + len(u3) > 11937: excl.append((tx, "length limit")); continue
    if len(cds) % 3 != 0 or not cds.startswith("ATG") or cds[-3:] not in ("TAA", "TGA", "TAG"): excl.append((tx, "incomplete CDS")); continue
    if not u5 or not u3: excl.append((tx, "missing UTR")); continue  # empty fields are read as NaN by RiboNN
    rows.append((tx, u5, cds, u3))
df = pd.DataFrame(rows, columns=["tx_id", "utr5_sequence", "cds_sequence", "utr3_sequence"])
df.to_csv(OUT / "prediction_input.txt", sep="\t", index=False)
pd.DataFrame(excl, columns=["tx_id", "reason"]).to_csv(OUT / "excluded.csv", index=False)
print("universe", len(want), "input", len(df), "excluded", len(excl), pd.Series([r for _, r in excl]).value_counts().to_dict())
