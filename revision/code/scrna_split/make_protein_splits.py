"""4 Dec 2026: one protein split per split seed for the scRNA-seq (nanoSPINS, Fig. 6d/e) pipeline, shared by phase 0, phase 1/2 and phase 3
and by both conditions (C10, SVEC). All 8,353 bundle proteins: 70% train / 15% val / 15% test (train_test_split; test = first output of the
second split, as in RECIPE's single-cell splits). Same split seeds as the scRibo-seq runs.
Usage: make_protein_splits.py ORDER_CSV OUT_DIR SEED [SEED ...]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
order = pd.read_csv(sys.argv[1])["protein_id"].astype(str); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
idx = np.arange(len(order))
for s in map(int, sys.argv[3:]):
    f = out / f"protein_split_rs{s}.csv"
    if f.exists():
        print("exists, kept:", f); continue
    tr, tmp = train_test_split(idx, test_size=0.30, random_state=s); te, va = train_test_split(tmp, test_size=0.5, random_state=s)
    lab = np.full(len(idx), "", dtype=object); lab[tr] = "train"; lab[va] = "val"; lab[te] = "test"
    pd.DataFrame({"protein_id": order, "split": lab, "seed": s}).to_csv(f, index=False); print(f.name, pd.Series(lab).value_counts().to_dict())
