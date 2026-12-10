"""9 Dec 2026 (user: gene-level split for the scRNA-seq / nanoSPINS Fig. 6 panels). The truth tables copy one gene's values onto several
ENSMUSP rows, and the 4 Dec protein split (make_protein_splits.py) split ENSMUSP rows independently: ~53% of test proteins had an identical
truth row among train/val proteins. Here proteins are grouped (union-find) by (1) Ensembl gene (BioMart ENSMUSP -> ENSMUSG), (2) identical
nanoSPINS truth rows, (3) identical bulk proteomics rows; whole groups are assigned to train / val / test (shuffled with the split seed,
cumulative 70% / 15% / 15% of proteins). Same file format as make_protein_splits.py (protein_id, split, seed) plus 'group'.
Usage: make_gene_splits.py ORDER_CSV TRUTH_CSV BULK_CSV GENE_MAP_TSV OUT_DIR SEED [SEED ...]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
order_f, truth_f, bulk_f, map_f, out = sys.argv[1:6]; seeds = list(map(int, sys.argv[6:])); out = Path(out); out.mkdir(parents=True, exist_ok=True)
prot = pd.read_csv(order_f)["protein_id"].astype(str).to_numpy(); n = len(prot); pos = {p: i for i, p in enumerate(prot)}
par = list(range(n))
def find(a):
    while par[a] != a:
        par[a] = par[par[a]]; a = par[a]
    return a
def union_by(keys):
    first = {}
    for i, k in keys:
        if k is None: continue
        if k in first: par[find(i)] = find(first[k])
        else: first[k] = i
bm = pd.read_csv(map_f, sep="\t", dtype=str); bm.columns = ["gene", "tx", "prot", "symbol", "uniprot"]
p2g = bm.dropna(subset=["prot"]).drop_duplicates("prot").set_index("prot").gene
union_by((pos[p], p2g.get(p.split(".")[0])) for p in prot)
for f in (truth_f, bulk_f):
    t = pd.read_csv(f, index_col=0); t.index = t.index.astype(str); t = t[t.index.isin(pos)]
    keys = []
    for p, row in zip(t.index, t.round(6).to_numpy()):
        keys.append((pos[p], None if np.isnan(row).all() else tuple(np.nan_to_num(row, nan=-999.0))))
    union_by(keys)
root = np.array([find(i) for i in range(n)]); groups = pd.Series(root).groupby(root).groups
print("proteins", n, "groups", len(groups), "multi-protein groups", sum(len(v) > 1 for v in groups.values()), flush=True)
for s in seeds:
    f = out / f"protein_split_rs{s}.csv"
    if f.exists():
        print("exists, kept:", f); continue
    keys = np.array(list(groups)); np.random.default_rng(s).shuffle(keys)
    lab = np.full(n, "", dtype=object); cum = 0
    for k in keys:
        idx = np.asarray(groups[k]); frac = cum / n
        lab[idx] = "train" if frac < 0.70 else ("val" if frac < 0.85 else "test"); cum += len(idx)
    pd.DataFrame({"protein_id": prot, "split": lab, "seed": s, "group": root}).to_csv(f, index=False); print(f.name, pd.Series(lab).value_counts().to_dict())
