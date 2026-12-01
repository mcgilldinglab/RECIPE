# T18 copy (30 Nov): S35 on the original network (RECIPE_PPI=published), output partner_abundance_oldppi.json. Otherwise identical.
"""R5C5 on the STRING v2 network: abundance similarity of interaction partners (A's error_analysis.py, R5C5 block, with the v2 edges).
Abundance = mean log2 raw MS intensity over the 6 replicates; pairs = v2 edges (i < j), CORUM complex pairs (human, data/corumppi.csv),
200,000 random pairs (seed 0). Output: results/v2_reruns/partner_abundance_v2.json"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

os.environ["RECIPE_PPI"] = "published"  # T18: original network
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.recipe_bulk_core import DATA_DIR, load_edge_index, load_species, ppi_path  # noqa: E402

rep = {}
for sp in ("human", "mouse"):
    sd = load_species(sp)
    ab = np.log2(sd.df[list(sd.spec.ms_replicates)].to_numpy(float)).mean(1)
    ei = load_edge_index(ppi_path(sp)).numpy(); ei = ei[:, ei[0] < ei[1]]
    rnd = np.random.default_rng(0).integers(0, len(ab), (200000, 2)); rnd = rnd[rnd[:, 0] != rnd[:, 1]]
    sim = lambda pr: {"n": int(len(pr)), "spearman_partner_abundance": float(spearmanr(ab[pr[:, 0]], ab[pr[:, 1]])[0]),  # noqa: E731
                      "median_abs_log2_diff": float(np.median(np.abs(ab[pr[:, 0]] - ab[pr[:, 1]])))}
    r = {"string_v2_edges": sim(ei.T), "random_pairs": sim(rnd)}
    if sp == "human":
        prot = sd.df["protein_x"].astype(str).str.split(".").str[0]; pidx = {p: i for i, p in enumerate(prot)}
        cor = pd.read_csv(DATA_DIR / "corumppi.csv")
        r["corum_complex_pairs"] = sim(np.array([(pidx[a], pidx[b]) for a, b in zip(cor.Protein1, cor.Protein2) if a in pidx and b in pidx and a != b]))
    rep[sp] = r; print(sp, json.dumps(r), flush=True)
Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/partner_abundance_oldppi.json").write_text(json.dumps(rep, indent=2))
