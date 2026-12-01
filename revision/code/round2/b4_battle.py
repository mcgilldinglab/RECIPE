"""B-4 (R5C4, R3C1, R3C5): Battle et al. 2015 YRI LCLs – published human "unknown" checkpoints applied zero-shot to each donor.

Ribo-seq input per donor: GEO gene-level RPF counts (GSE61742, hg19 Ensembl genes) assigned to the 7,132 nodes via ENSG
(PAUSE_SOURCE=zero: pausing set to 0 – approximation used until the per-donor BAMs are processed; PAUSE_SOURCE=bam: per-donor
pause counts from public/battle_lcl/processed/<SRR>/pause_counts.csv).
Proteome (PXD001406): peptide-level SILAC, light = donor, heavy = common reference. Per donor and protein (ENSG, peptides
unique to one gene): relative abundance = median log2(L/H) (within-protein comparisons across donors) and
log2 summed light XIC (across-protein abundance within a donor).
Outputs: per-donor across-protein r; within-protein across-donor r (the reviewer's "many proteome experiments" test) with
donor-permutation null; by abundance tertile; RECIPE (5-checkpoint ensemble) vs raw Ribo-seq.
"""
import os, re, sys, glob
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import pearsonr, spearmanr
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/common")
import recipe_bulk_core as core  # noqa: E402

ROOT = Path("/scratch/luyingsu/recipe"); B = ROOT / "public/battle_lcl"
# RIBO_DIR / RIBO_TAG as in b1_external_mouse.py (default = B's pipeline, tables/b4)
RIBO_DIR = os.environ.get("RIBO_DIR", "processed/{r}"); RIBO_TAG = os.environ.get("RIBO_TAG", "")
# PPI_SET switches the graph AND the HEK293T unknown-model checkpoints together:
#   big = published integrated PPI + published checkpoints (round-2 behaviour); strict = user's 9606ppi_matrix.csv (current-ENSP match)
#   + results/fig3_ppi_swap/ppi9606 models; v2 = STRING v12 9606 with ENSP/ENST incl. archived IDs + results/ppi_small/human_unknown/human_ppi9606v2 models
PPI_SET = os.environ.get("PPI_SET", "v2")  # user 2026-10-23: v2 for all modules
_PS = ROOT / "revision/server_b/results"
PPI_CSV, CKPT_FMT = {
    "big": (ROOT / "RECIPE/data/networks/human_ppi_unknown.csv", str(ROOT / "from_A_round2/proj/model/241103预测未知cpmlog1p均一化e_200best_models{s}.pth")),
    "strict": (ROOT / "revision/from_a/9606ppi_matrix.csv", str(_PS / "fig3_ppi_swap/ppi9606/model_seed{s}.pth")),
    "v2": (_PS / "ppi_small/human_ppi_string12_v2.csv", str(_PS / "ppi_small/human_unknown/human_ppi9606v2/model_seed{s}.pth")),
}[PPI_SET]
CKPT_FMT = os.environ.get("CKPT_FMT", CKPT_FMT)  # e.g. checkpoints retrained with the corrected pausing (RECIPE_PAUSE=recomputed)
OUT = ROOT / ("revision/server_b/deliverables_round2/tables/b4" + (f"_{RIBO_TAG}" if RIBO_TAG else "") + ("" if PPI_SET == "big" else f"_ppi{PPI_SET}")
              + os.environ.get("OUT_SUFFIX", ""))
OUT.mkdir(parents=True, exist_ok=True)
PAUSE = os.environ.get("PAUSE_SOURCE", "zero")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
rng = np.random.default_rng(0)

ref = pd.read_csv(ROOT / "RECIPE/data/bulk/human_reference.csv"); N = len(ref)
ann = pd.read_csv(ROOT / "external/annotation/pctrangenetest_all.tsv", sep="\t", usecols=["0", "1"])
t2g = dict(zip(ann["0"].str.split(".").str[0], ann["1"].str.split(".").str[0]))
ref["gene"] = ref.transcript_id.str.split(".").str[0].map(t2g)
seq = torch.tensor(np.load(ROOT / "RECIPE/data/bulk/human_sequence_unknown.npy"), dtype=torch.float32)
ei = core.load_edge_index(Path(PPI_CSV))
models = []
for s in (0, 1, 8, 12, 48):
    m = core.NeuralGraph(); m.load_state_dict(torch.load(CKPT_FMT.format(s=s), map_location="cpu")); models.append(m.to(dev).eval())

rpf = pd.read_csv(B / "geo/GSE61742_YRI_RPF_count_by_gene.table.txt.gz", sep="\t", index_col=0)
rpf.columns = ["NA" + c if not c.startswith(("NA", "GM")) else c for c in rpf.columns]
donors_ribo = [c.replace("NA", "") for c in rpf.columns]

# ---------- proteome ----------
prot_files = sorted(glob.glob(str(B / "proteome/GM*.txt")) + glob.glob(str(B / "proteome/run2GM*.txt")))
rel, abd = {}, {}
for f in prot_files:
    d = re.search(r"GM(\d+)", os.path.basename(f)).group(1)
    p = pd.read_csv(f, sep="\t", usecols=["log2.HL.ratio", "log2.xicL", "ENSG"], low_memory=False)
    p = p[p.ENSG.notna() & ~p.ENSG.astype(str).str.contains(r"\|\||;|,")]   # peptides unique to one gene
    p["ENSG"] = p.ENSG.astype(str).str.split(".").str[0]
    r = -p.groupby("ENSG")["log2.HL.ratio"].median()                          # log2(L/H): donor relative to reference
    a = np.log2(p.groupby("ENSG")["log2.xicL"].apply(lambda v: np.nansum(2.0 ** v)))
    if d in rel:  # second run of the same donor: average
        rel[d] = pd.concat([rel[d], r], axis=1).mean(1); abd[d] = pd.concat([abd[d], a], axis=1).mean(1)
    else:
        rel[d], abd[d] = r, a
REL, ABD = pd.DataFrame(rel), pd.DataFrame(abd)
donors = sorted(set(REL.columns) & set(donors_ribo))
if PAUSE == "bam":  # restrict to donors whose BAM has been processed (pause_counts.csv present)
    _runs = pd.read_csv(B / "meta/ena_runs.tsv", sep="\t")
    _ok = {t.replace("GM", "") for t, r in zip(_runs.sample_title, _runs.run_accession) if (B / RIBO_DIR.format(r=r) / "pause_counts.csv").exists()}
    donors = [d for d in donors if d in _ok]
if os.environ.get("B4_DONORS"):  # optional: restrict to the donors of an earlier per-donor table (same-donor comparisons)
    _keep = set(pd.read_csv(os.environ["B4_DONORS"]).donor.astype(str))
    donors = [d for d in donors if d in _keep]
print("matched donors", len(donors), flush=True)


def pause_for(donor):
    if PAUSE == "zero":
        return np.zeros(N)
    runs = pd.read_csv(B / "meta/ena_runs.tsv", sep="\t"); srr = runs[runs.sample_title == f"GM{donor}"].run_accession.iloc[0]
    pc = pd.read_csv(B / RIBO_DIR.format(r=srr) / "pause_counts.csv"); pc["pid"] = pc.protein_id.str.split(".").str[0]
    return ref.protein_x.str.split(".").str[0].map(pc.set_index("pid").High_Pause_Counts).fillna(0).to_numpy()


pred, ribo = {}, {}
from torch_geometric.data import Data
for d in donors:
    if PAUSE == "bam":  # transcript/protein-level CDS counts from the reprocessed BAM (featureCounts, sense strand)
        _runs = pd.read_csv(B / "meta/ena_runs.tsv", sep="\t"); srr = _runs[_runs.sample_title == f"GM{d}"].run_accession.iloc[0]
        fc = pd.read_csv(B / RIBO_DIR.format(r=srr) / "fc_s1.txt", sep="\t", comment="#"); fc["pid"] = fc.Geneid.str.split(".").str[0]
        _key = ref.transcript_id if fc.Geneid.str.startswith("ENST").any() else ref.protein_x  # transcript- or protein-keyed counts
        x = _key.str.split(".").str[0].map(fc.groupby("pid")[fc.columns[6]].max()).fillna(0).to_numpy(dtype=float)
    else:
        x = ref.gene.map(rpf["NA" + d]).fillna(0).to_numpy(dtype=float)
    xl = core.log2_median(x.reshape(-1, 1)).ravel()
    g = Data(x=torch.tensor(xl, dtype=torch.float32).view(-1, 1), edge_index=ei); g.seq = seq; g.pause = torch.tensor(pause_for(d), dtype=torch.float32).view(-1, 1)
    pred[d] = np.mean([core.predict(m, g, dev) for m in models], 0); ribo[d] = xl
# gene level (mean over isoform nodes of a gene)
P = pd.DataFrame(pred, index=ref.gene).groupby(level=0).mean(); Rb = pd.DataFrame(ribo, index=ref.gene).groupby(level=0).mean()

rows = []
for d in donors:  # across-protein, per donor (MS light-XIC abundance)
    y = ABD[d].dropna(); g = y.index.intersection(P.index)
    rows.append({"donor": d, "n_proteins": len(g), "RECIPE_r": pearsonr(y[g], P.loc[g, d])[0], "RiboSeq_r": pearsonr(y[g], Rb.loc[g, d])[0],
                 "RECIPE_rho": spearmanr(y[g], P.loc[g, d])[0], "RiboSeq_rho": spearmanr(y[g], Rb.loc[g, d])[0]})
per_donor = pd.DataFrame(rows); per_donor.to_csv(OUT / f"battle_per_donor_across_protein_pause-{PAUSE}.csv", index=False)

# within-protein across donors (log2 L/H relative abundance); proteins quantified in >= 20 donors
genes = REL.index.intersection(P.index)
Y = REL.loc[genes, donors]; ok = Y.notna().sum(1) >= 20; Y = Y[ok]; genes = Y.index
def within(M):
    out = []
    for gname in genes:
        y = Y.loc[gname]; m = y.notna(); a, b = y[m].to_numpy(), M.loc[gname, y[m].index].to_numpy()
        out.append(pearsonr(a, b)[0] if a.std() > 0 and b.std() > 0 else np.nan)
    return np.array(out)
w_re, w_rb = within(P[donors]), within(Rb[donors])
null = []
for _ in range(20):  # donor-label permutation null for the RECIPE median within-protein r
    perm = rng.permutation(donors); Pp = P[donors].copy(); Pp.columns = perm; null.append(np.nanmedian(within(Pp[donors])))
mean_abd = ABD.loc[genes, donors].mean(1); tert = pd.qcut(mean_abd.rank(method="first"), 3, labels=["low", "mid", "high"])
wp = pd.DataFrame({"gene": genes, "n_donors": Y.notna().sum(1).values, "RECIPE_r": w_re, "RiboSeq_r": w_rb, "abundance_tertile": tert.values})
wp.to_csv(OUT / f"battle_within_protein_pause-{PAUSE}.csv", index=False)
summ = [{"stratum": "all", "n_proteins": int(np.isfinite(w_re).sum()), "RECIPE_median_r": np.nanmedian(w_re), "RiboSeq_median_r": np.nanmedian(w_rb),
         "RECIPE_frac_r_gt0": np.nanmean(w_re > 0), "RiboSeq_frac_r_gt0": np.nanmean(w_rb > 0),
         "paired_wilcoxon_p": __import__("scipy.stats", fromlist=["wilcoxon"]).wilcoxon(w_re[np.isfinite(w_re) & np.isfinite(w_rb)], w_rb[np.isfinite(w_re) & np.isfinite(w_rb)]).pvalue,
         "perm_null_median_r_mean": float(np.mean(null)), "perm_null_median_r_sd": float(np.std(null))}]
for t in ["low", "mid", "high"]:
    m = (wp.abundance_tertile == t).to_numpy()
    summ.append({"stratum": f"abundance {t}", "n_proteins": int(np.isfinite(w_re[m]).sum()), "RECIPE_median_r": np.nanmedian(w_re[m]), "RiboSeq_median_r": np.nanmedian(w_rb[m]),
                 "RECIPE_frac_r_gt0": np.nanmean(w_re[m] > 0), "RiboSeq_frac_r_gt0": np.nanmean(w_rb[m] > 0)})
pd.DataFrame(summ).to_csv(OUT / f"battle_within_protein_summary_pause-{PAUSE}.csv", index=False)
print(per_donor.describe().T.round(3)); print(pd.DataFrame(summ).round(3).to_string(index=False))
