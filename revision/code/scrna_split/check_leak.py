"""Fail if any phase-3 test protein was a training/validation protein in phase 0 or phase 2, or is not a test protein of the shared split."""
import sys
import pandas as pd
spl, p0, p2, p3 = (pd.read_csv(f) for f in sys.argv[1:5])
S = dict(zip(spl.protein_id, spl.split)); te3 = set(p3.loc[p3.split == "test", "protein_id"])
tr0 = set(p0.loc[p0.split.isin(["train", "val"]), "protein_id"]) if "split" in p0 else set()
tr2 = set(p2.loc[p2.split.isin(["train", "val"]) & (p2.is_supervised == 1), "protein_id"])
bad = {"not_test_in_shared_split": sum(S[p] != "test" for p in te3), "in_phase0_train_val": len(te3 & tr0), "in_phase2_train_val": len(te3 & tr2)}
print("leak check:", len(te3), "phase-3 test proteins", bad, flush=True)
assert len(te3) > 0 and not any(bad.values()), bad
