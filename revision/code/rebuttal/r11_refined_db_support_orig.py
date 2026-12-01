# T18 copy (30 Nov, user: S18b on the original network): RECIPE_PPI=published; new edges = seed{0,1,8,12,48}_new_pairs.csv of
# results/ppi_pair_encoding_oldppi_orig_refined_t0.97_d0.2/add (the refined networks of the revised Figure 5: add encoder, score > 0.97);
# run with SRC=<that dir>; output results/s18b_db_support_oldppi_orig. Otherwise identical to r11_refined_db_support.py.
"""R2C9: do the new interactions of the trained (refined) network appear in independent databases that were never given to the model?
Runs: r11_withheld_edges.py mode 'full' (all known interactions in training, classifier negatives never a known pair, corrected pausing),
seeds 0 1 8 12 48. New edges = node pairs absent from the input network with symmetric score > 0.99 (Methods threshold) - also top 1,000.
Support = pair present in an independent database and absent from the input network (A's held-out sets: human BioGRID+HuRI, BioPlex 3.0
AP-MS, CORUM, HuRI Y2H, IntAct, ligand-receptor; mouse BioGRID, CORUM). Baselines (10 per new edge, absent from the input network):
uniformly random pairs and pairs matched on both nodes' degree decile. Fisher exact test new vs baseline; per database and any.
Output: results/r11_withheld_edges/refined_db_support{,_by_db}.csv
Env SRC=<dir> (29 Oct): read <dir>/<species>/seed*_top_new_pairs.csv instead (e.g. results/fig5_moduleC_v2 = the network of the revised
Figure 5, Nibi T7) and write refined_db_support{,_by_db}.csv into <dir>."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import fisher_exact

os.environ["RECIPE_PPI"] = "published"; os.environ["RECIPE_PAUSE"] = "original_mousekd"  # T18: original network
V = Path("/scratch/luyingsu/recipe/revision/server_b/code/v2_reruns")
for p in (V, V / "heldout_ppi_recovery_20261021", V / "ppi_module_v2_20261023"):
    sys.path.insert(0, str(p))
import heldout_ppi_recovery as H  # noqa: E402
import ppi_module_v2 as PM  # noqa: E402
from common.recipe_bulk_core import load_edge_index, load_species, ppi_path  # noqa: E402

R = Path("/scratch/luyingsu/recipe/revision/server_b/results/r11_withheld_edges")
SRC = Path(os.environ["SRC"]) if os.environ.get("SRC") else None  # None = r11 full runs (as before)
rows, byd = [], []
for sp in ("human",):  # T18: mouse via r2c9_mouse_newdb_orig.py (Skinnider atlas)
    sd = load_species(sp); n = len(sd.df)
    full = H.undirected(load_edge_index(ppi_path(sp))); code_in = np.sort(full[:, 0].astype(np.int64) * n + full[:, 1])
    ext = PM.human_external() if sp == "human" else PM.mouse_external(sd, set(map(tuple, full)))
    ext = {k: v for k, v in ext.items() if k in ("BioGRID_HuRI_ENSP", "HuRI_Y2H", "BioPlex_293T_APMS")}  # T18: databases NOT used to build the original network
    assert ext, "no independent database pairs"
    ext_codes = {k: np.unique(np.minimum(v[:, 0], v[:, 1]).astype(np.int64) * n + np.maximum(v[:, 0], v[:, 1])) for k, v in ext.items()}
    any_codes = np.unique(np.concatenate(list(ext_codes.values())))
    deg = np.bincount(full.ravel(), minlength=n); dec = np.searchsorted(np.quantile(deg, np.linspace(0, 1, 11)[1:-1]), deg, side="right")
    by_dec = {d: np.flatnonzero(dec == d) for d in np.unique(dec)}
    inn = lambda c, ref: ref[np.minimum(np.searchsorted(ref, c), len(ref) - 1)] == c  # noqa: E731
    for seed in (0, 1, 8, 12, 48):  # T18: the five seeds of the letter; new edges = refined network of the revised Figure 5
        rng = np.random.default_rng(seed); hi = pd.read_csv(SRC / sp / "full" / f"seed{seed}_new_pairs.csv")
        for sel_name, sel in (("score > 0.97", hi),):
            i, j = sel.i.to_numpy(np.int64), sel.j.to_numpy(np.int64); c_new = np.minimum(i, j) * n + np.maximum(i, j)
            # baselines: absent from the input network; uniform, and matched on the degree decile of both nodes
            def sample(kind, k=10):
                out = []
                for a, b in zip(i, j):
                    got = 0
                    while got < k:
                        if kind == "uniform":
                            x, y = rng.integers(0, n, 2)
                        else:
                            x, y = rng.choice(by_dec[dec[a]]), rng.choice(by_dec[dec[b]])
                        if x == y: continue
                        c = min(x, y) * n + max(x, y)
                        if inn(np.array([c]), code_in)[0]: continue
                        out.append(c); got += 1
                return np.array(out, np.int64)
            base = {"random": sample("uniform"), "degree-matched": sample("degree")}
            for db, codes in [("any independent database", any_codes)] + list(ext_codes.items()):
                k_new = int(inn(c_new, codes).sum())
                rec = {"species": sp, "seed": seed, "new_edges": sel_name, "database": db, "n_new": len(c_new), "n_new_supported": k_new,
                       "frac_new": k_new / max(len(c_new), 1)}
                for bn, bc in base.items():
                    k_b = int(inn(bc, codes).sum()); rec[f"frac_{bn}"] = k_b / len(bc)
                    rec[f"fold_vs_{bn}"] = rec["frac_new"] / rec[f"frac_{bn}"] if k_b else np.nan
                    rec[f"P_fisher_vs_{bn}"] = fisher_exact([[k_new, len(c_new) - k_new], [k_b, len(bc) - k_b]], alternative="greater")[1]
                (rows if db == "any independent database" else byd).append(rec)
        print(sp, seed, "done", flush=True)
a = pd.DataFrame(rows); b = pd.DataFrame(byd)
O = Path("/scratch/luyingsu/recipe/revision/server_b/results/s18b_db_support_oldppi_orig"); O.mkdir(parents=True, exist_ok=True); a.to_csv(O / "refined_db_support.csv", index=False); b.to_csv(O / "refined_db_support_by_db.csv", index=False)
pd.set_option("display.width", 250)
cols = ["n_new", "n_new_supported", "frac_new", "frac_random", "frac_degree-matched", "fold_vs_random", "fold_vs_degree-matched", "P_fisher_vs_degree-matched"]
print(a.groupby(["species", "new_edges"])[cols].agg(["mean", "min", "max"]).round(4).T.to_string())
print(b[b.new_edges == "score > 0.97"].groupby(["species", "database"])[["n_new_supported", "frac_new", "frac_random", "frac_degree-matched"]].mean().round(4).to_string())
