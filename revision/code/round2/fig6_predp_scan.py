"""T18 (8 Nov, user): Fig. 6a-c run selection on Nibi without the bulk proteomics table (An et al. 2020 Suppl. Table 6 is only on Rorqual):
the predicted-side statistics of fig6_redraw.py.analyse, unchanged: 6a Pearson r of the Rich-cell pseudo-bulk vs bulk NC3 (all labelled
proteins and the held-out split), and the six one-sided Wilcoxon rank-sum P (deprivation 3h < Rich) of the published Fig. 6b/c proteins
(Arg: YBX1, PDCD5, CYC1; Leu: YBX1, PDCD5, POMP). Gene symbol -> transcript by ENSP_GENE.csv (my_project/data, as Fig. 5) (the bulk table did it by UniProt);
checked against results/fig6_v3_stats/chainv3_s12 (seed 123). Usage: fig6_predp_scan.py OUT_CSV MATRIX [MATRIX ...]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, pearsonr
from sklearn.model_selection import train_test_split
R = Path("/scratch/luyingsu/recipe"); A = R / "from_A_round2/proj"
meta = pd.read_csv(A / "brforepridictmeta_dataall.csv", index_col=0); meta = meta[~meta.index.duplicated()]
expn = pd.read_csv(A / "data/sc11619genes422cell_normalized.csv", index_col=0).fillna(0).T
genes = expn.columns.str.split(".").str[0]; expn.columns = genes
cds = pd.read_csv(R / "RECIPE/data/pausing/cds_annotations.csv"); cds["tx"] = cds.transcript_id_x.astype(str).str.split(".").str[0]
bulkref = pd.read_csv(R / "RECIPE/data/bulk/human_reference.csv")
nc3 = cds.drop_duplicates("tx").set_index("tx").NC3.reindex(genes).fillna(0); y_bulk = np.log2(nc3 / np.median(bulkref.NC3) + 1)
valid = np.where(nc3.values != 0)[0]; SPLIT_SEED = int(__import__('os').environ.get('SPLIT_SEED', '42')); tr_, tmp = train_test_split(valid, test_size=0.25, random_state=SPLIT_SEED); te_g, _ = train_test_split(tmp, test_size=0.5, random_state=SPLIT_SEED)  # 3 Dec: SPLIT_SEED (default 42)
mp = pd.read_csv(R / "from_A_rebuttal_final/my_project/data/ENSP_GENE.csv"); mp["t"] = mp.transcript_id.astype(str).str.split(".").str[0]
mp = mp[mp.t.isin(set(genes))]
SYM = {}
for g in ("YBX1", "PDCD5", "CYC1", "POMP"):
    t = mp[mp.gene_name.astype(str).str.upper() == g].t.unique(); assert len(t) == 1, (g, t); SYM[g] = t[0]
PUB = {"Arg": ["YBX1", "PDCD5", "CYC1"], "Leu": ["YBX1", "PDCD5", "POMP"]}
rows = []
for f in sys.argv[2:]:
    P = pd.read_csv(f, index_col=0)
    if P.shape[0] != 421 and P.shape[1] == 421: P = P.T
    P = P.loc[:, ~P.columns.duplicated()]; P.columns = P.columns.str.split(".").str[0]; P = P.reindex(index=expn.index, columns=genes).fillna(0)
    fr = meta.reindex(P.index).fraction; rich = (fr == "Rich").to_numpy(); pb = P[rich].mean(0); lab = np.where(nc3.values != 0)[0]
    collapsed = float(P.values.std()) < 1e-8
    res = {"run": f"{Path(f).parent.name}/{Path(f).stem}", "collapsed": collapsed,
           "6a_all_r": np.nan if collapsed else pearsonr(y_bulk.values[lab], pb.values[lab])[0], "6a_heldout_r": np.nan if collapsed else pearsonr(y_bulk.values[te_g], pb.values[te_g])[0]}
    for aa, panel in (("Arg", "6b"), ("Leu", "6c")):
        grp = (fr == f"{aa}3h").to_numpy()
        for i, g in enumerate(PUB[aa]):
            res[f"{panel}_{i+1}_symbol"] = g; res[f"{panel}_{i+1}_pred_p"] = mannwhitneyu(P[SYM[g]][grp], P[SYM[g]][rich], alternative="less").pvalue
    rows.append(res); print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
