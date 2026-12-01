"""Zero-shot RECIPE (B-4 pausefix human ensemble) vs Ribo-seq input vs the 5 HEK293T-trained baselines (VanillaNN, KRR-new, XGBoost,
RF, SVM; benchmark_baselines/baselines.py) on six more human tissue Ribo-seq sets, against proteomes of OTHER individuals.
Ribo-seq: user pipeline, no dedup, first 30M reads per run (public/tis_*). Gene level = mean over isoform nodes (symbol or ENSG).

Sets, proteome targets and analyses
  kaessmann  brain / liver / testis, 3 each (PRJEB28810). Wang 2019 iBAQ (PXD010154, ENSG): across proteins vs own tissue;
             tissue A - tissue B per gene (median-centred log2 iBAQ) vs mean prediction A - mean prediction B, 3 pairs.
  muscle     vastus lateralis biopsies: PRJNA639716 (5 aged / middle-aged) + PRJNA682757 (8 elderly, baseline). PXD072528 TMTpro (reporter
             intensities are reference-channel ratios): iBAQ of TMT set Mix3 scaled by the m. vastus lateralis share (channels 13-15,
             3 donors; Sample_and_file_description.xlsx): across proteins.
  ptc        papillary thyroid cancer T1-4 / adjacent N1-4 (PRJNA873584). Wang 2019 thyroid iBAQ (normal) and PXD044900 (37 T/N pairs,
             MaxQuant iBAQ + LFQ). PXD044900 has no deposited sample key: runs 362-398 = tumour, 399-435 = matched normal (run i and
             i+37 = one patient), supported by a PTC marker score (up: FN1 LGALS3 KRT19 TIMP1 SERPINA1 CLDN1 MET; down: TPO DIO1
             TFF3 SLC26A7 SLC26A4 IYD): tumour run higher in 33/37 pairs.
             Across proteins: N vs Wang thyroid and vs PXD044900 normal mean; T vs PXD044900 tumour mean.
             Tumour - normal: mean over paired patients of (T_i - N_i) vs PXD044900 mean LFQ T - N.
  breast     breast cancer P2/4/7/8/9/10 T + N (PRJNA954953). PXD018830 LFQ: 21 tumours (whole-tissue lysate, *_WTL) + 4 normal
             breasts (NB01-04). Across proteins: T vs tumour mean, N vs normal mean; tumour - normal as for ptc.
  oscc       oral SCC OC1-3 + paracancerous OP2-3 (PRJNA768399, GSE185248). PXD052432 DIA-NN pg_matrix (RefSeq; NP_ -> symbol via GENCODE),
             Tumour R1-3 / Normal R1-3.
             Across proteins: OC vs tumour mean, OP vs normal mean; tumour - normal: OC2-OP2, OC3-OP3 mean.
Proteome group means: mean of log2 values over samples where detected, requiring detection in >= half the samples of the group;
for contrasts each sample is median-centred first.

Proteome ceiling (method = "proteome_ceiling"): how well one proteome predicts another of the same tissue, i.e. the best a perfect
predictor could reach when the target comes from different people:
  across  leave-one-out: each individual proteome sample vs the mean of the rest of its group (Spearman / Pearson, mean over samples);
          ptc also: Wang thyroid vs PXD044900 normal mean (independent lab / platform); muscle: iBAQ of the other TMT sets.
  contrast  split-half: T - N from a random half of the proteome cohort vs T - N from the other half (mean over 20 splits).
Depth check (kaessmann, ptc Wang thyroid): across_protein_*top2000 = the deep Wang proteome restricted to its 2,000 most abundant
predicted genes, i.e. the depth of the breast / oral / muscle proteomes. Gene-level predictions: results/<set>_gene_predictions_symbol.csv.gz.

Usage: python eval_tissue_more.py <set> ... | all. Env RECIPE_PAUSE_SCALE (pause input x scale, sensitivity) and RESULTS_SUFFIX.   Outputs: tissue_more_20261103/results/<set>_{long,summary,sample_qc}.csv
"""
import os, re, sys, zipfile
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
sys.path.insert(0, "/scratch/luyingsu/recipe/external"); sys.path.insert(0, "/scratch/luyingsu/recipe/external/benchmark_baselines")
from recipe_infer_common import ROOT, load_ref, run_methods, gene_level  # noqa: E402
from baselines import load_predictors  # noqa: E402

X = ROOT / "external"; E = X / "tissue_more_20261103"; PR = E / "proteomics"; OUT = E / ("results" + os.environ.get("RESULTS_SUFFIX", "")); OUT.mkdir(exist_ok=True)
ref = load_ref(); PRED = load_predictors("human")
ENSG2SYM = ref.dropna(subset=["ensg", "symbol"]).drop_duplicates("ensg").set_index("ensg").symbol


# ---------------- helpers ----------------
def methods_gene(Ps):
    """RECIPE / Ribo-seq / baselines for every run of the public dirs Ps; samples with median node count 0 are dropped."""
    S, E_, qcs = {}, {}, []
    for P in Ps:
        nodes, qc = run_methods(P, ref, PRED)
        if qc.empty:  # every run of this dataset removed (RECIPE_EXCLUDE)
            print("no samples left in", P.name, flush=True); continue
        bad = set(qc.loc[qc.median_node_count == 0, "sample"])
        if bad:
            print("SKIP median node count 0:", sorted(bad), flush=True)
        nodes = {m: {s: v for s, v in d.items() if s not in bad} for m, d in nodes.items()}
        for m, d in nodes.items():
            S.setdefault(m, []).append(gene_level(d, ref.symbol.values)); E_.setdefault(m, []).append(gene_level(d, ref.ensg.values))
        qcs.append(qc.assign(dataset=P.name))
    S = {m: pd.concat(v, axis=1) for m, v in S.items()}; E_ = {m: pd.concat(v, axis=1) for m, v in E_.items()}
    pd.concat(S, axis=1).to_csv(OUT / f"{CUR}_gene_predictions_symbol.csv.gz")  # columns: (method, sample)
    return S, E_, pd.concat(qcs)


def top_abundant(y, pred, n=2000):
    """Target restricted to its n most abundant genes among those predicted: mimics a shallow proteome on a deep one."""
    y = y[y.index.intersection(pred.dropna().index)].dropna()
    return y[y.rank(ascending=False) <= n]


def metrics(y, preds, **tag):
    """y: Series; preds: {method: Series} -> one row per method on the genes shared by y and all methods."""
    g = y.dropna().index
    for p in preds.values():
        g = g.intersection(p.dropna().index)
    return [{**tag, "method": m, "n_genes": len(g), "spearman": spearmanr(y[g], p[g])[0], "pearson": pearsonr(y[g], p[g])[0],
             "sign_agree": float((np.sign(p[g]) == np.sign(y[g])).mean())} for m, p in preds.items()]


def ceiling_row(analysis, unit, rhos, rs, n):
    return {"analysis": analysis, "unit": unit, "method": "proteome_ceiling", "n_genes": int(np.median(n)),
            "spearman": float(np.mean(rhos)), "pearson": float(np.mean(rs)), "sign_agree": np.nan}


def gmean(df):
    """Group mean of log2 values over detected samples, NaN unless detected in >= half of them."""
    return df.mean(1).where(df.notna().sum(1) >= df.shape[1] / 2)


def centred(df):
    return df - df.median()


def loo_ceiling(df, analysis, unit):
    """Each sample vs the group mean of the others (genes detected in the sample and in >= half of the others)."""
    rho, r, n = [], [], []
    for c in df.columns:
        y, m = df[c], gmean(df.drop(columns=c)); k = y.notna() & m.notna()
        rho.append(spearmanr(y[k], m[k])[0]); r.append(pearsonr(y[k], m[k])[0]); n.append(k.sum())
    return ceiling_row(analysis, unit, rho, r, n)


def split_half_ceiling(T, N, unit, reps=20, seed=0):
    """T - N lfc from a random half of tumours / normals vs the other half."""
    rng = np.random.default_rng(seed); rho, r, n = [], [], []
    for _ in range(reps):
        t, u = rng.permutation(T.columns), rng.permutation(N.columns)
        a = gmean(T[t[: len(t) // 2]]) - gmean(N[u[: len(u) // 2]]); b = gmean(T[t[len(t) // 2:]]) - gmean(N[u[len(u) // 2:]])
        k = a.notna() & b.notna(); rho.append(spearmanr(a[k], b[k])[0]); r.append(pearsonr(a[k], b[k])[0]); n.append(k.sum())
    return ceiling_row("contrast", unit, rho, r, n)


def mq(path, cols, gene="Gene names"):
    """MaxQuant proteinGroups -> log2 values per gene symbol (first symbol of the group; max over groups), zeros -> NaN."""
    d = pd.read_csv(path, sep="\t", low_memory=False)
    for c in ("Reverse", "Potential contaminant", "Only identified by site"):
        if c in d:
            d = d[d[c] != "+"]
    d = d[~d["Protein IDs"].str.startswith("CON__")]
    if gene == "fasta":
        sym = d["Fasta headers"].fillna("").str.extract(r"GN=(\S+)")[0]
    else:
        sym = d[gene].fillna("").str.split(";").str[0].replace("", np.nan)
    v = np.log2(d[cols].where(d[cols] > 0)); v.index = sym.values
    return v[v.index.notna()].groupby(level=0).max()


def ibaq_ensg(zpath):
    with zipfile.ZipFile(zpath) as z:
        d = pd.read_csv(z.open([n for n in z.namelist() if n.endswith("proteinGroups.txt")][0]), sep="\t", low_memory=False)
    for c in ("Reverse", "Potential contaminant", "Only identified by site"):
        d = d[d[c] != "+"]
    ib = [c for c in d.columns if c.startswith("iBAQ ")][0]
    hdr = d["Fasta headers"].fillna("").str.split(";")
    maj = d["Majority protein IDs"].str.split(";").apply(lambda v: {x.split(".")[0] for x in v if x.startswith("ENSP")})
    gs = [{h.split()[1] for h in hs if h.split() and h.split()[0].split(".")[0] in mj and len(h.split()) > 1} for hs, mj in zip(hdr, maj)]
    d["ENSG"] = [next(iter(g)) if len(g) == 1 else None for g in gs]
    d = d[d.ENSG.notna() & (d[ib] > 0)]
    return np.log2(d.groupby("ENSG")[ib].max())


WANG = {"brain": X / "tissue_chothani2022/proteomics_PXD010154/P013129_Brain_fullproteome_RNAseq_txt.zip",
        "liver": X / "hcc_zou_PRJNA448763/proteomics/P012502_Liver_fullproteome_RNAseq_txt.zip",
        "testis": PR / "PXD010154/P013164_Testis_fullproteome_RNAseq_txt.zip",
        "thyroid": PR / "PXD010154/P013385_Thyroid_fullproteome_RNAseq_txt.zip"}


def tumour_normal(G, pairs, prot_T, prot_N, unit_prefix, tumours=None, normals=None):
    """pairs: [(tumour sample, normal sample)]; across proteins per sample + mean-of-patients T - N contrast + ceilings.
    tumours / normals: samples evaluated across proteins (default: those in pairs; given explicitly when QC leaves unpaired samples)."""
    rows = []
    tumours = [t for t, _ in pairs] if tumours is None else tumours; normals = [n for _, n in pairs] if normals is None else normals
    for t in tumours:
        rows += metrics(gmean(prot_T), {m: g[t] for m, g in G.items()}, analysis="across_protein", unit=t, group="tumour")
    for n in normals:
        rows += metrics(gmean(prot_N), {m: g[n] for m, g in G.items()}, analysis="across_protein", unit=n, group="normal")
    lfc = gmean(centred(prot_T)) - gmean(centred(prot_N))
    if not pairs:  # every tumour / normal pair removed (e.g. RECIPE_EXCLUDE): across proteins only
        return rows, lfc
    diff = {m: pd.DataFrame({t: g[t] - g[n] for t, n in pairs}).mean(1) for m, g in G.items()}
    rows += metrics(lfc, diff, analysis="contrast", unit=f"{unit_prefix}_all")
    for thr in (0.5, 1.0):
        rows += metrics(lfc[lfc.abs() >= thr], diff, analysis="contrast", unit=f"{unit_prefix}_|lfc|>={thr}")
    for t, n in pairs:
        rows += metrics(lfc, {m: g[t] - g[n] for m, g in G.items()}, analysis="contrast_per_patient", unit=f"{t}-{n}")
    rows += [loo_ceiling(prot_T, "across_protein", "tumour"), loo_ceiling(prot_N, "across_protein", "normal")]
    if min(prot_T.shape[1], prot_N.shape[1]) >= 2:
        rows.append(split_half_ceiling(centred(prot_T), centred(prot_N), f"{unit_prefix}_all"))
    return rows, lfc


# ---------------- sets ----------------
def kaessmann():
    _, G, qc = methods_gene([ROOT / "public/tis_kaessmann"])
    tis = {t: ibaq_ensg(p) for t, p in WANG.items() if t in ("brain", "liver", "testis")}
    rows = []
    for s in G["RECIPE"].columns:
        t = s.split("_")[1]
        rows += metrics(tis[t], {m: g[s] for m, g in G.items()}, analysis="across_protein", unit=s, group=t)
        rows += metrics(top_abundant(tis[t], G["RECIPE"][s]), {m: g[s] for m, g in G.items()}, analysis="across_protein_top2000", unit=s, group=t)
    mean_t = {m: pd.DataFrame({t: g[[s for s in g.columns if s.split("_")[1] == t]].mean(1) for t in tis}) for m, g in G.items()}
    for a, b in combinations(tis, 2):
        k = tis[a].index.intersection(tis[b].index)
        lfc = (tis[a][k] - tis[a][k].median()) - (tis[b][k] - tis[b][k].median())
        rows += metrics(lfc, {m: v[a] - v[b] for m, v in mean_t.items()}, analysis="contrast", unit=f"{a}_minus_{b}")
        rows += metrics(lfc[lfc.abs() >= 2], {m: v[a] - v[b] for m, v in mean_t.items()}, analysis="contrast", unit=f"{a}_minus_{b}_|lfc|>=2")
    return rows, qc


def muscle():
    G, _, qc = methods_gene([ROOT / "public/tis_muscle_age", ROOT / "public/tis_muscle_leu"])
    # Reporter intensities here are reference-channel ratios (they do not correlate with iBAQ across proteins), so abundance =
    # iBAQ of TMT set Mix3 (15 muscle samples) scaled by the vastus lateralis share: + log2(mean ratio ch13-15 / mean ratio ch1-15)
    pg = PR / "PXD072528/proteinGroups.txt"
    ib = mq(pg, [f"iBAQ Mix{k}" for k in (1, 2, 3, 4)])
    rr = 2 ** mq(pg, [f"Reporter intensity corrected {c} Mix3" for c in range(1, 16)])
    share = np.log2(rr.iloc[:, 12:15].mean(1) / rr.mean(1))
    vl = ib["iBAQ Mix3"] + share.reindex(ib.index).fillna(0)
    rows = []
    for s in G["RECIPE"].columns:
        tag = "aging_PRJNA639716" if "Riboseq" in s else "elderly_PRJNA682757"
        rows += metrics(vl, {m: g[s] for m, g in G.items()}, analysis="across_protein", unit=s, group=tag)
        rows += metrics(ib["iBAQ Mix3"], {m: g[s] for m, g in G.items()}, analysis="across_protein_iBAQ_Mix3_unscaled", unit=s, group=tag)
    for k in (1, 2, 4):  # ceiling: another TMT set (other muscles of the same 3-4 donors) vs the vastus-scaled target
        y = ib[f"iBAQ Mix{k}"]; g = y.dropna().index.intersection(vl.dropna().index)
        rows.append(ceiling_row("across_protein", f"iBAQ_Mix{k}_vs_vastus", [spearmanr(y[g], vl[g])[0]], [pearsonr(y[g], vl[g])[0]], [len(g)]))
    return rows, qc


def ptc():
    G, Ge, qc = methods_gene([ROOT / "public/tis_ptc"])
    pg = PR / "PXD044900/proteinGroups.txt"; ids = [str(i) for i in range(362, 436)]
    ib = mq(pg, [f"iBAQ {i}" for i in ids], gene="fasta"); lq = mq(pg, [f"LFQ intensity {i}" for i in ids], gene="fasta")
    ib.columns = lq.columns = ids
    up = ["FN1", "LGALS3", "KRT19", "TIMP1", "SERPINA1", "CLDN1", "MET"]; dn = ["TPO", "DIO1", "TFF3", "SLC26A7", "SLC26A4", "IYD"]
    z = centred(lq); z = z.sub(z.mean(1), axis=0).div(z.std(1), axis=0)
    score = z.reindex(up).mean() - z.reindex(dn).mean()
    # runs i and i+37 are the T/N pair of one patient: the earlier run is the more tumour-like in 33/37 pairs and 24 of the 26 runs
    # with a clearly normal score (< -1) are 399-435, so 362-398 = tumour, 399-435 = matched normal (score kept as the check)
    T, N = ids[:37], ids[37:]
    pd.DataFrame({"score": score, "assigned": np.where(score.index.isin(T), "tumour", "normal")}).to_csv(OUT / "ptc_PXD044900_assignment.csv")
    print("PTC pairs where tumour run scores higher:", int((score[T].values > score[N].values).sum()), "/ 37", flush=True)
    s = [c for c in G["RECIPE"].columns]; pairs = [(f"T{i}", f"N{i}") for i in range(1, 5) if f"T{i}" in s and f"N{i}" in s]
    rows, lfc = tumour_normal(G, pairs, lq[T], lq[N], "tumour_minus_normal")
    # across proteins with iBAQ (the abundance measure), replacing the LFQ-based across rows
    rows = [r for r in rows if r["analysis"] != "across_protein"]
    for c in s:
        tgt = ib[T] if c.startswith("T") else ib[N]
        rows += metrics(gmean(tgt), {m: g[c] for m, g in G.items()}, analysis="across_protein", unit=c, group="tumour" if c.startswith("T") else "normal")
    rows += [loo_ceiling(ib[T], "across_protein", "tumour"), loo_ceiling(ib[N], "across_protein", "normal")]
    wang = ibaq_ensg(WANG["thyroid"])
    for c in [c for c in s if c.startswith("N")]:
        rows += metrics(wang, {m: g[c] for m, g in Ge.items()}, analysis="across_protein_WangThyroid", unit=c, group="normal")
        rows += metrics(top_abundant(wang, Ge["RECIPE"][c]), {m: g[c] for m, g in Ge.items()}, analysis="across_protein_WangThyroid_top2000", unit=c, group="normal")
    ws = wang.groupby(ENSG2SYM.reindex(wang.index).values).max(); nm = gmean(ib[N]); k = ws.index.intersection(nm.dropna().index)
    rows.append(ceiling_row("across_protein_WangThyroid", "Wang_vs_PXD044900_normal", [spearmanr(ws[k], nm[k])[0]], [pearsonr(ws[k], nm[k])[0]], [len(k)]))
    return rows, qc


def breast():
    G, _, qc = methods_gene([ROOT / "public/tis_breast"])
    pg = PR / "PXD018830/proteinGroups.txt"; hdr = pd.read_csv(pg, sep="\t", nrows=0).columns
    tc = [c for c in hdr if c.startswith("LFQ intensity LR") and c.endswith("_WTL")]; nc = [f"LFQ intensity NB0{i}" for i in range(1, 5)]
    lq = mq(pg, tc + nc)
    s = list(G["RECIPE"].columns); pts = sorted({c.split("_")[0] for c in s})
    pairs = [(f"{p}_T_1", f"{p}_N_1") for p in pts if f"{p}_T_1" in s and f"{p}_N_1" in s]
    rows, _ = tumour_normal(G, pairs, lq[tc], lq[nc], "tumour_minus_normal",
                            tumours=[c for c in s if "_T_" in c], normals=[c for c in s if "_N_" in c])
    return rows, qc


def oscc():
    G, _, qc = methods_gene([ROOT / "public/tis_oscc"])
    d = pd.read_csv(PR / "PXD052432/DIA_TP.pg_matrix.tsv", sep="\t")
    q = [c for c in d.columns if c.endswith(".mzML")]
    # searched against RefSeq; "Genes" holds protein names, so symbols come from NP_ -> ENST (GENCODE v38 metadata.RefSeq) -> gene_name
    rs = pd.read_csv(ROOT / "public/reference/human_gencode38/gencode.v38.metadata.RefSeq.gz", sep="\t", header=None, names=["enst", "nm", "np"])
    cds = pd.read_csv(ROOT / "public/reference/human_gencode38/gencode38_cds.csv", usecols=["transcript_id", "gene_name"])
    t2g = dict(zip(cds.transcript_id.str.split(".").str[0], cds.gene_name))
    np2g = rs.dropna(subset=["np"]).assign(g=lambda r: r.enst.str.split(".").str[0].map(t2g)).dropna(subset=["g"])
    np2g = dict(zip(np2g.np.str.split(".").str[0], np2g.g))
    sym = d["Protein.Ids"].str.split(";").apply(lambda ids: next((np2g[i.split(".")[0]] for i in ids if i.split(".")[0] in np2g), None))
    print("OSCC protein groups", len(d), "mapped to a symbol", int(sym.notna().sum()), flush=True)
    v = np.log2(d[q].where(d[q] > 0)); v.index = sym.values
    v = v[v.index.notna()].groupby(level=0).max()
    Tc = [c for c in q if "Tumour" in c]; Nc = [c for c in q if "Normal" in c]
    s = list(G["RECIPE"].columns); pairs = [(f"OC{i}", f"OP{i}") for i in (1, 2, 3) if f"OC{i}" in s and f"OP{i}" in s]
    rows, _ = tumour_normal(G, pairs, v[Tc], v[Nc], "tumour_minus_normal_paired")
    for c in [c for c in s if c.startswith("OC") and (c, c.replace("OC", "OP")) not in pairs]:  # unpaired tumour (OC1)
        rows += metrics(gmean(v[Tc]), {m: g[c] for m, g in G.items()}, analysis="across_protein", unit=c, group="tumour")
    lfc = gmean(centred(v[Tc])) - gmean(centred(v[Nc]))
    rows += metrics(lfc, {m: g[[c for c in s if c.startswith("OC")]].mean(1) - g[[c for c in s if c.startswith("OP")]].mean(1) for m, g in G.items()},
                    analysis="contrast", unit="all_OC_minus_all_OP")
    return rows, qc


SETS = {"kaessmann": kaessmann, "muscle": muscle, "ptc": ptc, "breast": breast, "oscc": oscc}
todo = list(SETS) if sys.argv[1:] == ["all"] else sys.argv[1:]
pd.set_option("display.width", 250)
for name in todo:
    CUR = name
    rows, qc = SETS[name]()
    long = pd.DataFrame(rows).assign(set=name); long.to_csv(OUT / f"{name}_long.csv", index=False); qc.to_csv(OUT / f"{name}_sample_qc.csv", index=False)
    key = long.analysis + np.where(long.analysis.str.startswith("contrast") & ~long.analysis.eq("contrast_per_patient"), "|" + long.unit, "")
    summ = long.assign(key=key).groupby(["key", "method"], sort=False).agg(
        n_units=("unit", "nunique"), n_genes=("n_genes", "median"), spearman=("spearman", "mean"), pearson=("pearson", "mean"),
        sign_agree=("sign_agree", "mean")).reset_index()
    summ.to_csv(OUT / f"{name}_summary.csv", index=False)
    print(f"\n######## {name}"); print(qc[["dataset", "sample", "node_cds_counts", "nodes_with_counts", "median_node_count"]].to_string(index=False))
    print(summ.round(3).to_string(index=False), flush=True)
