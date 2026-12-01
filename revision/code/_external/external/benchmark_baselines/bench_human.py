"""Zero-shot benchmark on the external human sets: RECIPE (B-4 pausefix ensemble) vs the Ribo-seq input vs the bulk-unknown baselines
(VanillaNN, KRR-new, XGBoost, RF, SVM; baselines.py, trained on HEK293T rNC2 -> NC3 with the RECIPE seeds, 5-seed mean).
Every method sees the same node-level log2-median Ribo-seq of each sample; gene level = mean over isoform nodes.
Analyses and proteome targets follow each set's own inference script:
  chothani   brain / fat tissue (Wang 2019 iBAQ, other donors): across proteins per library; brain - fat per gene
  hcc        Zou 2019 tumour + normal: across proteins vs normal-liver iBAQ; tumour - normal (mean of patients) vs CPTAC T - P
  snca       SNCA midbrain organoids (TMT, channel labels taken as swapped, see organoid README): across; triplication - isogenic
  brainorg   AIRIM cerebral organoids day 10 (TMT, Suppl. Table 3): across; V190G - WT
  hesc_cardio / hesc_ph   hESC differentiation (DIA iBAQ): across; per-gene correlation over the 10 day means; day d - day 0
  celllines  24-line panel (CCLE / ProCan): across per line; per-gene correlation across lines; line deviation from panel mean
Usage: python bench_human.py <set> [<set> ...] | all      Outputs: benchmark_baselines/results/<set>_{long,summary}.csv
"""
import json, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
sys.path.insert(0, "/scratch/luyingsu/recipe/external"); sys.path.insert(0, str(Path(__file__).resolve().parent))
from recipe_infer_common import ROOT, load_ref, run_methods, gene_level  # noqa: E402
from baselines import load_predictors  # noqa: E402

X = ROOT / "external"; OUT = Path(__file__).resolve().parent / "results"; OUT.mkdir(exist_ok=True)
ref = load_ref(); PRED = load_predictors("human")


def methods_gene(P, key="symbol"):
    nodes, qc = run_methods(P, ref, PRED)
    return {m: gene_level(d, ref[key].values) for m, d in nodes.items()}, qc


def metrics(y, preds, **tag):
    """y: Series; preds: {method: Series} -> one row per method on the genes shared by y and all methods."""
    g = y.dropna().index
    for p in preds.values():
        g = g.intersection(p.dropna().index)
    return [{**tag, "method": m, "n_genes": len(g), "spearman": spearmanr(y[g], p[g])[0], "pearson": pearsonr(y[g], p[g])[0],
             "sign_agree": float((np.sign(p[g]) == np.sign(y[g])).mean())} for m, p in preds.items()]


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


# ---------------- per-set analyses: return list of metric rows ----------------
def chothani():
    E = X / "tissue_chothani2022"; G, qc = methods_gene(ROOT / "public/chothani_tissue", "ensg")
    abd = {"Brain": ibaq_ensg(E / "proteomics_PXD010154/P013129_Brain_fullproteome_RNAseq_txt.zip"),
           "Fat": ibaq_ensg(E / "proteomics_PXD010154/P015159_Fat_fullproteome_RNAseq_txt.zip")}
    libs = {"Brain_A": [1, 2, 3], "Brain_B": [4, 5], "Fat_A": [1, 3, 5], "Fat_B": [2, 4, 6]}
    lib = {m: pd.DataFrame({l: g[[f"{l.split('_')[0]}_{i}" for i in ix]].mean(1) for l, ix in libs.items()}) for m, g in G.items()}
    rows = []
    for l in libs:
        rows += metrics(abd[l.split("_")[0]], {m: v[l] for m, v in lib.items()}, analysis="across_protein", unit=l)
    g = abd["Brain"].index.intersection(abd["Fat"].index)
    lfc = (abd["Brain"][g] - abd["Brain"][g].median()) - (abd["Fat"][g] - abd["Fat"][g].median())
    rows += metrics(lfc, {m: v[["Brain_A", "Brain_B"]].mean(1) - v[["Fat_A", "Fat_B"]].mean(1) for m, v in lib.items()},
                    analysis="contrast", unit="brain_minus_fat")
    return rows, qc


def hcc():
    E = X / "hcc_zou_PRJNA448763"; P = ROOT / "public/hcc_zou"
    nodes, qc = run_methods(P, ref, PRED)
    Ge = {m: gene_level(d, ref.ensg.values) for m, d in nodes.items()}; Gs = {m: gene_level(d, ref.symbol.values) for m, d in nodes.items()}
    liver = pd.read_csv(E / "results/proteome_liver_ibaq_ensg.csv", index_col=0).iloc[:, 0]
    lfc = pd.read_csv(E / "results/proteome_pdc_tumour_vs_paratumour.csv", index_col=0).iloc[:, 0]
    rows = []
    for s in Ge["RECIPE"].columns:
        rows += metrics(liver, {m: g[s] for m, g in Ge.items()}, analysis="across_protein", unit=s, group=s.split("_")[1])
    cols = set(Gs["RECIPE"].columns); pts = sorted({s.split("_")[0] for s in cols if f"{s.split('_')[0]}_tumor" in cols and f"{s.split('_')[0]}_normal" in cols})
    diff = {m: pd.DataFrame({p: g[f"{p}_tumor"] - g[f"{p}_normal"] for p in pts}) for m, g in Gs.items()}
    rows += metrics(lfc, {m: d.mean(1) for m, d in diff.items()}, analysis="contrast", unit="tumour_minus_normal_all")
    for thr in (0.5, 1.0):
        rows += metrics(lfc[lfc.abs() >= thr], {m: d.mean(1) for m, d in diff.items()}, analysis="contrast", unit=f"tumour_minus_normal_|lfc|>={thr}")
    for p in pts:
        rows += metrics(lfc, {m: d[p] for m, d in diff.items()}, analysis="contrast_per_patient", unit=p)
    return rows, qc


def two_group(E, P, colA, colB, lfc_col, sign, grpA, grpB, tagA, tagB):
    G, qc = methods_gene(P); pg = pd.read_csv(E / "results/proteome_gene.csv", index_col=0)
    lfc, p = sign * pg[lfc_col], pg["welch_p"]
    rows = []
    for s in G["RECIPE"].columns:
        rows += metrics(pg[colA if s.startswith(grpA) else colB], {m: g[s] for m, g in G.items()}, analysis="across_protein", unit=s)
    A = [s for s in G["RECIPE"].columns if s.startswith(grpA)]; B = [s for s in G["RECIPE"].columns if s.startswith(grpB)]
    d = {m: g[B].mean(1) - g[A].mean(1) for m, g in G.items()}
    for name, k in (("all", lfc.notna()), ("DEP_p<0.05", p < 0.05), ("DEP_p<0.01", p < 0.01)):
        rows += metrics(lfc[k], d, analysis="contrast", unit=f"{tagB}_minus_{tagA}_{name}")
    return rows, qc


def snca():
    # PRIDE channel labels look swapped (SNCA ~2x higher in the "Isogenic" channels): true isogenic = the "Triplication" columns
    return two_group(X / "organoid_SNCA_GSE299914", ROOT / "public/organoid_snca", "Triplication", "Isogenic", "protein_log2FC", -1,
                     "Isogenic", "Triplication", "isogenic", "triplication")


def brainorg():
    return two_group(X / "brainorg_AIRIM_GSE247456", ROOT / "public/brainorg_airim", "WT", "Mut", "protein_log2FC_V190G_vs_WT", 1,
                     "WT", "Mut", "WT", "V190G")


def hesc(ext, ds):
    E = X / ext; G, qc = methods_gene(ROOT / "public" / ds)
    q = pd.read_csv(E / "results/proteome_log2ibaq_gene.csv", index_col=0)
    S = [s for s in G["RECIPE"].columns if s in q.columns]; day = lambda s: int(s.split("Day")[1]); days = sorted({day(s) for s in S})
    rows = []
    for s in S:
        rows += metrics(q[s], {m: g[s] for m, g in G.items()}, analysis="across_protein", unit=s)
    dm = lambda df: pd.DataFrame({t: df[[s for s in S if day(s) == t]].mean(1) for t in days})
    qd = dm(q); Gd = {m: dm(g) for m, g in G.items()}
    genes = q.index[q[S].notna().sum(1) >= 16].intersection(G["RECIPE"].index)
    genes = genes[(G["RiboSeq"].loc[genes, S] > 0).any(axis=1)]
    sd = qd.loc[genes].std(1)
    wp = []
    for gname in genes:
        y = qd.loc[gname]; k = y.notna()
        if k.sum() < 8 or y[k].std() == 0:
            continue
        r = {"gene": gname, "protein_day_sd": sd[gname]}
        for m, g in Gd.items():
            v = g.loc[gname][k]; r[m] = pearsonr(y[k], v)[0] if v.std() > 0 else np.nan
        wp.append(r)
    wp = pd.DataFrame(wp); wp.to_csv(OUT / f"{ext}_within_protein_per_gene.csv", index=False)
    for name, sub in (("all", wp), ("protein_day_sd>=0.5", wp[wp.protein_day_sd >= 0.5]), ("protein_day_sd>=1", wp[wp.protein_day_sd >= 1])):
        for m in G:
            v = sub[m].dropna(); rows.append({"analysis": "within_protein_time", "unit": name, "method": m, "n_genes": len(v),
                                              "pearson": v.median(), "spearman": np.nan, "sign_agree": float((v > 0).mean())})
    for t in days[1:]:
        rows += metrics(qd[t] - qd[days[0]], {m: g[t] - g[days[0]] for m, g in Gd.items()}, analysis="contrast", unit=f"Day{t}_minus_Day{days[0]}")
    return rows, qc


def celllines():
    sys.argv = sys.argv[:1]
    src = (X / "celllines_ribo_20261102/code/infer_celllines.py").read_text()
    ns = {"__file__": str(X / "celllines_ribo_20261102/code/infer_celllines.py")}
    exec(src[:src.index("# ---------- RECIPE per line")], ns)  # PANEL + proteome tables sn / rel / pc, exactly as the inference script
    PANEL, sn, rel, pc, MIN = ns["PANEL"], ns["sn"], ns["rel"], ns["pc"], ns["MIN_LINES"]
    L, qcs = {}, []
    for line, (ds, _, _) in PANEL.items():
        G, qc = methods_gene(ROOT / "public" / ds)
        if G["RECIPE"].empty:
            continue
        L[line] = {m: g.mean(1) for m, g in G.items()}; qcs.append(qc.assign(line=line))
    M = {m: pd.DataFrame({l: L[l][m] for l in L}) for m in next(iter(L.values()))}
    rows = []
    for l in L:
        for name, mat in (("CCLE_summedSN", sn), ("ProCan", pc)):
            if l in mat.columns:
                rows += metrics(mat[l], {m: v[l] for m, v in M.items()}, analysis=f"across_protein_{name}", unit=l)
    for name, prot in (("CCLE_normalized", rel), ("ProCan", pc)):
        cols = [l for l in L if l in prot.columns]
        g = prot.index.intersection(M["RECIPE"].index); g = g[prot.loc[g, cols].notna().sum(1) >= MIN]
        per = []
        for gene in g:
            y = prot.loc[gene, cols]; k = y.notna()
            if y[k].std() == 0:
                continue
            r = {"gene": gene, "protein_sd": y[k].std()}
            for m, v in M.items():
                x = v.loc[gene, cols][k]; r[m] = pearsonr(y[k], x)[0] if x.std() > 0 else np.nan
            per.append(r)
        per = pd.DataFrame(per); per.to_csv(OUT / f"celllines_across_lines_per_gene_{name}.csv", index=False)
        for m in M:
            v = per[m].dropna(); rows.append({"analysis": f"across_lines_{name}", "unit": "all", "method": m, "n_genes": len(v),
                                              "pearson": v.median(), "spearman": np.nan, "sign_agree": float((v > 0).mean())})
        dp = prot.loc[g, cols].sub(prot.loc[g, cols].mean(1), axis=0)
        dm = {m: v.loc[g, cols].sub(v.loc[g, cols].mean(1), axis=0) for m, v in M.items()}
        for l in cols:
            rows += metrics(dp[l], {m: d[l] for m, d in dm.items()}, analysis=f"line_deviation_{name}", unit=l)
    return rows, pd.concat(qcs)


SETS = {"chothani": chothani, "hcc": hcc, "snca": snca, "brainorg": brainorg,
        "hesc_cardio": lambda: hesc("hesc_cardio_GSE274622", "hesc_cardio"), "hesc_ph": lambda: hesc("hesc_ph_GSE305934", "hesc_ph"),
        "celllines": celllines}
todo = list(SETS) if sys.argv[1:] == ["all"] else sys.argv[1:]
pd.set_option("display.width", 250)
for name in todo:
    rows, qc = SETS[name]()
    long = pd.DataFrame(rows).assign(set=name); long.to_csv(OUT / f"{name}_long.csv", index=False); qc.to_csv(OUT / f"{name}_sample_qc.csv", index=False)
    summ = long.groupby(["analysis", "method"], sort=False).agg(n_units=("unit", "nunique"), n_genes=("n_genes", "median"),
                                                                 spearman=("spearman", "mean"), pearson=("pearson", "mean"),
                                                                 sign_agree=("sign_agree", "mean")).reset_index()
    summ.to_csv(OUT / f"{name}_summary.csv", index=False)
    print(f"\n######## {name}"); print(summ.round(3).to_string(index=False), flush=True)
