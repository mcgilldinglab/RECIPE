"""R5C1 (user 7 Nov): deep proteome (Bekker-Jensen 2017, E-PROT-19) of A549 / HCT116 / HeLa / MCF7 / SH-SY5Y as an extra reference proteome,
with the same direct inference as the 24-line panel (recipe_infer_common.run_recipe on the same Ribo-seq folders as infer_celllines.py:
a549, cl_hct116, hela, mcf7; plus shsy5y), gene level = mean over isoform nodes, line = mean over runs. Single seed if R5C1_SEED is set
(seed_hook.py). Pearson r of RECIPE and Ribo-seq vs log2 deep abundance; paired protein-level bootstrap (B = 2,000; capture_run.py format).
Usage: infer_deep.py OUT_DIR (must not exist)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/luyingsu/recipe/external"); sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_hook  # noqa: E402,F401
from recipe_infer_common import ROOT, load_ref, run_recipe, gene_level  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
DS = {"A549": "a549", "HCT116": "cl_hct116", "HeLa": "hela", "MCF7": "mcf7", "SH-SY5Y": "shsy5y"}
dp = pd.read_csv(ROOT / "public/hct116/proteome/E-PROT-19_expression_atlas.tsv", sep="\t", comment="#").drop(columns="Gene ID").groupby("Gene Name").max()
dp = np.log2(dp.where(dp > 0)).rename(columns={"MCF-7": "MCF7"})
ref = load_ref(); rng = np.random.default_rng(0); B = 2000; units, boots, genes, qcs = [], [], [], []
for i, (line, ds) in enumerate(DS.items()):
    pred, ribo, qc = run_recipe(ROOT / "public" / ds, ref); qcs.append(qc.assign(line=line))
    Pg, Rg = gene_level(pred, ref.symbol.values).mean(1), gene_level(ribo, ref.symbol.values).mean(1)
    y = dp[line].dropna(); g = y.index.intersection(Pg.dropna().index).intersection(Rg.dropna().index)
    yy, aa, bb = y[g].to_numpy(float), Pg[g].to_numpy(float), Rg[g].to_numpy(float); n = len(g)
    ra, rb = np.corrcoef(aa, yy)[0, 1], np.corrcoef(bb, yy)[0, 1]; d = np.empty(B)
    for t in range(B):
        j = rng.integers(0, n, n); d[t] = np.corrcoef(aa[j], yy[j])[0, 1] - np.corrcoef(bb[j], yy[j])[0, 1]
    units.append({"cap_id": i, "line": line, "proteome": "Deep_EPROT19", "n_runs": len(pred), "n_genes": n, "RECIPE_r": ra, "RiboSeq_r": rb,
                  "delta": ra - rb, "P_boot": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
    boots.append(d); genes.append(pd.DataFrame({"cap_id": i, "gene": np.asarray(g), "y": yy, "RECIPE": aa, "RiboSeq": bb}))
U = pd.DataFrame(units); U.to_csv(OUT / "capture_deep_units.csv", index=False); np.save(OUT / "capture_deep_boot.npy", np.array(boots))
pd.concat(genes).to_csv(OUT / "capture_deep_genes.csv.gz", index=False); pd.concat(qcs).to_csv(OUT / "sample_qc.csv", index=False)
print(U.round(3).to_string())
