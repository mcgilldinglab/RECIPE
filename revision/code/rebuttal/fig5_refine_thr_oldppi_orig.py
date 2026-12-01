# T18 copy (9 Nov, user): Module C with the published pausing columns (ppi_pair_encoding_oldppi_orig).
"""T18 (8 Nov, user confirmed thresholds from fig5_threshold_scan_oldppi.py): refined network of the old unknown PPI, Module C add
encoder, mode full, 20 seeds, with new = non-input pairs with s > T_NEW (0.97) and deleted = input edges with s < T_DEL (0.2).
Scores in float32 (the saved run compared in float16), rescored with the saved classifier and z exactly as fig5_threshold_scan_oldppi.py
(symmetric score, add is order-invariant); the input-edge scores are checked against the saved ones.
Output: OUT/seed<s>_new_pairs.csv (i, j, score; i < j), OUT/seed<s>_deleted_edges.csv (i, j, score), OUT/summary.csv.
Usage: fig5_refine_thr_oldppi.py SPECIES T_NEW T_DEL OUT_DIR"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
src = (Path(__file__).parent / "moduleC_pair_encoding.py").read_text()
ns = {}; exec(src[src.index("class EncMLP"):src.index("def protein_groups")], {"nn": torch.nn, "torch": torch}, ns); EncMLP = ns["EncMLP"]
SP, TN, TD, OUT = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4]); OUT.mkdir(parents=True, exist_ok=False)
B = Path("/scratch/luyingsu/recipe/revision/server_b/results/ppi_pair_encoding_oldppi_orig"); IN = B / "add" / SP / "full"
SEEDS = [0, 1, 8, 12, 48, 2, 3, 4, 5, 6, 7, 9, 10, 11, 13, 14, 15, 16, 17, 18]
n = len(np.load(B / "z" / SP / "full" / f"seed{SEEDS[0]}_z.npy")); iu = np.triu_indices(n, 1); lin = iu[0].astype(np.int64) * n + iu[1]
rows = []
for s in SEEDS:
    E = np.load(IN / f"seed{s}_input_edges.npy"); SE = np.load(IN / f"seed{s}_input_edge_scores.npy")
    ecode = E[:, 0].astype(np.int64) * n + E[:, 1]; inp = np.isin(lin, ecode)
    z = torch.as_tensor(np.load(B / "z" / SP / "full" / f"seed{s}_z.npy")); mlp = EncMLP("add")
    mlp.load_state_dict(torch.load(IN / f"seed{s}_classifier.pt", map_location="cpu")); mlp.eval()
    sc = np.empty(len(lin), np.float32)
    with torch.no_grad():
        for k in range(0, len(sc), 4_000_000):
            a, b = torch.as_tensor(iu[0][k:k + 4_000_000]), torch.as_tensor(iu[1][k:k + 4_000_000])
            sc[k:k + 4_000_000] = (0.5 * (mlp(z[a], z[b]) + mlp(z[b], z[a]))).numpy()
    dmax = float(np.abs(sc[np.searchsorted(lin, ecode)] - SE).max()); assert dmax < 1e-4, dmax
    m = (~inp) & (sc > TN); dl = SE < TD
    pd.DataFrame({"i": iu[0][m], "j": iu[1][m], "score": sc[m]}).to_csv(OUT / f"seed{s}_new_pairs.csv", index=False)
    pd.DataFrame({"i": E[dl, 0], "j": E[dl, 1], "score": SE[dl]}).to_csv(OUT / f"seed{s}_deleted_edges.csv", index=False)
    rows.append({"species": SP, "seed": s, "t_new": TN, "t_del": TD, "n_input": len(E), "n_new": int(m.sum()), "n_deleted": int(dl.sum()),
                 "n_retained": int((~dl).sum()), "check_max_absdiff_input": dmax})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
