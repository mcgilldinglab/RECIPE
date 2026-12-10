"""8 Dec (review PR #6 M1, ablation b): 293T single-cell model WITHOUT the phase-2 head = gene-level base + lambda (1) * smoothed Ribo-seq
deviation, with the same condition module (condition_shift.csv of the revised-code run, centring all). Rebuilt with the package functions
(github_RECIPE_r4) exactly as run_single_cell_v2: libsize input, within-condition kNN graph (k 3, 50 PCs, graph seed = split seed), base OLS
on the training genes. Check: the base coefficients must equal those in the run's single_cell_v2_summary.json.
Held-out-gene r of the Rich pseudo-bulk equals the base alone by construction (the deviation has zero Rich mean), so only the downstream
statistics are new. Writes OUT/prediction_condition_nohead.csv (cells x genes). Usage: nohead_condition_ablation.py SPLIT_SEED OUT_DIR"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path("/lustre10/scratch/luyingsu/recipe"); sys.path.insert(0, str(R / "github_RECIPE_r4/RECIPE/src"))
from recipe.config import SINGLE_CELL_TRANSFER_CONFIG as CFG  # noqa: E402
from recipe.single_cell_v2 import (apply_condition_module, gene_labels, gene_level_base, libsize_log_median_input, load_ppi_coo,  # noqa: E402
                                   smoothed_deviation, strip_version, within_condition_cell_graph)
from recipe.single_cell_v2_workflow import _split_from_csv  # noqa: E402

S, OUT = int(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SB = R / "revision/server_b"; RUN = SB / f"results/{__import__('os').environ.get('RUN_TAG', 'confirm_new_splits_r4')}/s{S}/single_cell_v2"  # 10 Dec: RUN_TAG
summ = json.load(open(RUN / "single_cell_v2_summary.json"))
raw = pd.read_csv(CFG.expression_csv, index_col=0); raw.index = strip_version(raw.index); genes = raw.index
meta = pd.read_csv(CFG.metadata_csv); cc = "cell_names" if "cell_names" in meta.columns else meta.columns[0]
fractions = meta.drop_duplicates(cc).set_index(cc)["fraction"].reindex(raw.columns).to_numpy(); rich = fractions == "Rich"
reference = pd.read_csv(CFG.bulk_reference_csv); refg = np.isin(np.asarray(genes), strip_version(reference["transcript_id"]))
labels = gene_labels(CFG.cds_csv, CFG.bulk_reference_csv, genes, CFG.phase0_target_col)
split = _split_from_csv(SB / f"results/sc_unified_split/single_cell_split_rs{S}.csv", genes)
per_cell, _, _ = libsize_log_median_input(raw, rich, refg); cbg = per_cell.T.to_numpy(np.float32)
g = summ["cell_graph"]; edge = within_condition_cell_graph(cbg, fractions, n_neighbors=g["n_neighbors"], n_pcs=g["n_pcs"], seed=S)
assert int(edge.shape[1]) == g["directed_edges"], (edge.shape, g)
dev = smoothed_deviation(cbg, edge, rich)
ppi = load_ppi_coo(R / "RECIPE/data/networks/single_cell_transfer_ppi.csv")
base, info = gene_level_base(per_cell.to_numpy(), raw.fillna(0).to_numpy(), rich, labels, split[0], ppi)
assert np.allclose(info["coef"], summ["gene_base"]["coef"], atol=1e-6) and np.isclose(info["intercept"], summ["gene_base"]["intercept"]), (info, summ["gene_base"])
pred = base[None, :] + summ["deviation_lambda"] * dev
sh = pd.read_csv(RUN / "condition_shift.csv", index_col=0).reindex(genes)
shifts = {c.replace("log2_translational_change_", ""): sh[c].to_numpy() for c in sh.columns}
cond = apply_condition_module(pred, fractions, shifts, centring=summ["centring"])
pd.DataFrame(cond, index=raw.columns, columns=genes).to_csv(OUT / "prediction_condition_nohead.csv", float_format="%.6g")
te = split[2]; r = np.corrcoef(pred[rich].mean(0)[te], labels[te])[0, 1]
print(f"split {S}: base coef check OK, edges {edge.shape[1]}, held-out r (Rich mean) {r:.4f}, between-cell var share "
      f"{pred.astype(np.float64).var(0).mean() / pred.astype(np.float64).var():.3f}", flush=True)
