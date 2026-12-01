# T18 copy (30 Nov, S18b mouse on the original network): RECIPE_PPI=published, new pairs = SRC/mouse/full/seed{0,1,8,12,48}_new_pairs.csv
# (refined networks of the revised Fig. 5, add, > 0.97), output results/s18b_db_support_oldppi_orig/mouse_newdb_support.csv. Independent of the
# original mouse network: the Skinnider CF-MS atlas only (IntAct/BioGRID/CORUM were used to build it). Otherwise identical to r2c9_mouse_newdb.py.
"""R2C9 (user 29 Oct): independent-database support of the new MOUSE interactions without orthology - mouse databases directly.
Databases: the mouse tissue CF-MS atlas (Skinnider et al., Cell 2021; BioStudies S-BSST152 networks.csv, all seven tissues pooled;
gene symbols -> nodes), IntAct mouse-mouse interactions (current release, public/mouse_ppi_db_20261029/mouse.txt; UniProt -> nodes through
msensp_enst_uniport.csv, isoform suffix dropped) together with the mouse sets already used (BioGRID gene level, CORUM; ppi_module_v2).
Only pairs absent from our mouse network count. New interactions: seed<s>_new_pairs.csv of the revised Figure 5 network (s > 0.99).
Baselines and test as r11_refined_db_support.py (10 per new interaction, absent from the input network; uniform and degree-decile matched;
one-sided Fisher). Output: <SRC>/mouse_newdb_support.csv
Usage: r2c9_mouse_newdb.py SRC_DIR"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import fisher_exact

os.environ["RECIPE_PPI"] = "published"; os.environ["RECIPE_PAUSE"] = "original_mousekd"  # T18
V = Path("/scratch/luyingsu/recipe/revision/server_b/code/v2_reruns")
for p in (V, V / "heldout_ppi_recovery_20261021", V / "ppi_module_v2_20261023"):
    sys.path.insert(0, str(p))
import heldout_ppi_recovery as H  # noqa: E402
import ppi_module_v2 as PM  # noqa: E402
from common.recipe_bulk_core import DATA_DIR, load_edge_index, load_species, ppi_path  # noqa: E402

SRC = Path(sys.argv[1]); IA = Path("/scratch/luyingsu/recipe/public/mouse_ppi_db_20261029/mouse.txt")
sd = load_species("mouse"); n = len(sd.df)
full = H.undirected(load_edge_index(ppi_path("mouse"))); code_in = np.sort(full[:, 0].astype(np.int64) * n + full[:, 1])
inn = lambda c, ref: (ref[np.minimum(np.searchsorted(ref, c), len(ref) - 1)] == c) if len(ref) else np.zeros(len(c), bool)  # noqa: E731  (T18: empty set = database fully contained in the original network)

# UniProt accession -> mouse nodes
m = pd.read_csv(DATA_DIR / "msensp_enst_uniport.csv")
ensp = sd.df["protein_x" if "protein_x" in sd.df else "protein_id_x"].astype(str).str.split(".").str[0].to_numpy()
e2n = {p: i for i, p in enumerate(ensp)}; u2n, g2n = {}, {}
for p, u, g in zip(m.protein_id, m.protein, m.gene_name):
    if p in e2n and isinstance(u, str):
        u2n.setdefault(u, set()).add(e2n[p])
    if p in e2n and isinstance(g, str):
        g2n.setdefault(g, set()).add(e2n[p])

pairs = set()
for ch in pd.read_csv(IA, sep="\t", usecols=[0, 1, 9, 10], header=0, names=["a", "b", "ta", "tb"], dtype=str, chunksize=500000):
    ch = ch[ch.ta.str.startswith("taxid:10090", na=False) & ch.tb.str.startswith("taxid:10090", na=False)]
    for a, b in zip(ch.a, ch.b):
        if not (a.startswith("uniprotkb:") and b.startswith("uniprotkb:")):
            continue
        for i in u2n.get(a[10:].split("-")[0], ()):
            for j in u2n.get(b[10:].split("-")[0], ()):
                if i != j:
                    pairs.add((min(i, j), max(i, j)))
ia = np.array(sorted(pairs), np.int64); ia_codes = np.unique(ia[:, 0] * n + ia[:, 1])
sk = pd.read_csv(IA.parent / "skinnider2021_networks.csv"); skp = set()
for a, b in zip(sk["Protein A"], sk["Protein B"]):
    for i in g2n.get(a, ()):
        for j in g2n.get(b, ()):
            if i != j:
                skp.add((min(i, j), max(i, j)))
sk_codes = np.unique(np.array([i * n + j for i, j in skp], np.int64))
ext = PM.mouse_external(sd, set(map(tuple, full)))
db = {"CF-MS_Skinnider2021": sk_codes, "IntAct_mouse": ia_codes, **{k: np.unique(np.minimum(v[:, 0], v[:, 1]).astype(np.int64) * n + np.maximum(v[:, 0], v[:, 1]))
                                    for k, v in ext.items()}}
db = {k: v[~inn(v, code_in)] for k, v in db.items()}  # only pairs absent from our network
db["any mouse database"] = np.unique(np.concatenate(list(db.values())))
print({k: len(v) for k, v in db.items()}, flush=True)

deg = np.bincount(full.ravel(), minlength=n); dec = np.searchsorted(np.quantile(deg, np.linspace(0, 1, 11)[1:-1]), deg, side="right")
by_dec = {d: np.flatnonzero(dec == d) for d in np.unique(dec)}
rows = []
for f in [SRC / "mouse" / "full" / f"seed{s}_new_pairs.csv" for s in (0, 1, 8, 12, 48)]:  # T18: refined networks of the revised Fig. 5, five seeds
    seed = int(f.name.split("_")[0][4:]); t = pd.read_csv(f); rng = np.random.default_rng(seed)
    i, j = t.i.to_numpy(np.int64), t.j.to_numpy(np.int64); c_new = np.minimum(i, j) * n + np.maximum(i, j)
    base = {}
    for kind in ("random", "degree-matched"):
        out = []
        for a, b in zip(i, j):
            got = 0
            while got < 10:
                x, y = rng.integers(0, n, 2) if kind == "random" else (rng.choice(by_dec[dec[a]]), rng.choice(by_dec[dec[b]]))
                if x == y:
                    continue
                c = min(x, y) * n + max(x, y)
                if inn(np.array([c]), code_in)[0]:
                    continue
                out.append(c); got += 1
        base[kind] = np.array(out, np.int64)
    for name, codes in db.items():
        k_new = int(inn(c_new, codes).sum()); rec = {"seed": seed, "database": name, "n_new": len(c_new), "n_new_supported": k_new,
                                                     "frac_new": k_new / len(c_new)}
        for kind, bc in base.items():
            k_b = int(inn(bc, codes).sum()); rec[f"frac_{kind}"] = k_b / len(bc)
            rec[f"fold_vs_{kind}"] = rec["frac_new"] / rec[f"frac_{kind}"] if k_b else np.nan
            rec[f"P_fisher_vs_{kind}"] = fisher_exact([[k_new, len(c_new) - k_new], [k_b, len(bc) - k_b]], alternative="greater")[1]
        rows.append(rec)
r = pd.DataFrame(rows); O = Path("/scratch/luyingsu/recipe/revision/server_b/results/s18b_db_support_oldppi_orig"); O.mkdir(parents=True, exist_ok=True); r.to_csv(O / "mouse_newdb_support.csv", index=False)
print(r[r.database == "any mouse database"].round(5).to_string(index=False))
print(r[r.database == "CF-MS_Skinnider2021"][["seed", "n_new_supported", "frac_new", "frac_random", "frac_degree-matched"]].round(5).to_string(index=False))
