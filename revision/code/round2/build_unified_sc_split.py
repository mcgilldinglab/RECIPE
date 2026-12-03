"""T18 (2 Dec, user: "按你说的合理的方法重跑"): one gene split for the whole single-cell chain (phase 0, stage-1 fine-tuning, stage 2).
The split is the stage-2 split of the Figure 6 notebook (b2_sc_stage2: genes with bulk NC3 != 0; train_test_split 0.25, random_state 42;
then 0.5 / 0.5 -> 3,044 train / 507 test / 508 val). Written in the package split-CSV format (node order and columns of
RECIPE/data/splits/single_cell_self_learning_seed12.csv, which phase 0 previously used and whose partition differed: 387 of the 507
stage-2 test genes were phase-0 training genes). Unlabelled nodes are unchanged.
Usage: build_unified_sc_split.py OUT_CSV"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/round2")
import b2_sc_stage2 as b2  # noqa: E402  (genes, train_g, val_g, test_g)

out = Path(sys.argv[1]); assert not out.exists(); out.parent.mkdir(parents=True, exist_ok=True)
ref = pd.read_csv(b2.ROOT / "RECIPE/data/splits/single_cell_self_learning_seed12.csv")
tx = ref.transcript_id.astype(str).str.split(".").str[0]
assert len(ref) == len(b2.genes) and (tx.to_numpy() == np.asarray(b2.genes)).all(), "node order differs from the stage-2 gene order"
lab = {**{i: "train" for i in b2.train_g}, **{i: "val" for i in b2.val_g}, **{i: "test" for i in b2.test_g}}
new = ref.copy()
assert set(np.where(ref.is_labeled)[0]) == set(lab), "labelled nodes differ"
new["split"] = [lab.get(i, "unlabeled") for i in range(len(new))]
new["seed"] = b2.SPLIT_SEED; new["workflow"] = "single_cell_unified_split"
new.to_csv(out, index=False)
print(new.split.value_counts().to_dict(), "->", out)
print("changed assignments vs seed12 file:", int((new.split != ref.split).sum()))
