"""Zero-shot benchmark on the earlier external sets, adding the reference-trained baselines (baselines.py; mouse = C18 rNC2 -> NC3,
human = HEK293T) to the existing RECIPE / Ribo-seq comparisons. The setup part of each original script is executed unchanged (same
inputs, checkpoints, proteome processing; env as in code/v2_pausefix/jobs/{b1,b4}.sh), then every method is evaluated the same way:
  gse94982  mouse tissues (revision/server_b/code/tissue_GSE94982/infer_tissue_gse94982.py): across proteins per Ribo run (matched
            condition); brain vs liver per stage and P42 vs E15.5 per tissue
  eef2      eEF2 liver (round2/b1_external_mouse.py, exact transcript mapping): across proteins per sample; KD-7d vs ctrl log2FC
  mesc      mESC (b1): across proteins per condition; log2FC vs base condition; within-protein correlation across conditions
  battle    Battle LCL (round2/b4_battle.py, PAUSE_SOURCE=bam): across proteins per donor; within-protein correlation across donors
Usage: python bench_mouse_battle.py gse94982|eef2|mesc|battle  (one set per process)   Outputs: results/<set>_{long,summary}.csv
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent; OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
CODE = Path("/scratch/luyingsu/recipe/revision/server_b/code")
SET = sys.argv[1]
os.environ.update({"RECIPE_PPI": "string_v2", "RECIPE_PAUSE": "recomputed", "PPI_SET": "v2", "RIBO_DIR": "processed_userpipe/{r}/nodedup",
                   "RIBO_TAG": "userpipe_nodedup", "OUT_SUFFIX": "_pausefix_benchtmp"})
sys.path.insert(0, str(HERE))
from baselines import load_predictors  # noqa: E402


def run_prefix(path, stop, argv=None, extra_env=None, replace=None):
    """execute the original script up to the line starting with `stop` (optional exact text replacements); returns its namespace"""
    os.environ.update(extra_env or {}); src = Path(path).read_text()
    for a, b in (replace or {}).items():
        assert a in src, a; src = src.replace(a, b)
    sys.argv = [str(path)] + (argv or []); ns = {"__file__": str(path), "__name__": "bench_prefix"}
    exec(compile(src[:src.index(stop)], str(path), "exec"), ns)
    return ns


def m_row(y, preds, **tag):
    y = pd.Series(np.asarray(y, float)); out = []
    for m, p in preds.items():
        p = pd.Series(np.asarray(p, float)); k = y.notna() & p.notna()
        out.append({**tag, "method": m, "n_genes": int(k.sum()), "spearman": spearmanr(y[k], p[k])[0], "pearson": pearsonr(y[k], p[k])[0],
                    "sign_agree": float((np.sign(p[k]) == np.sign(y[k])).mean())})
    return out


def within_rows(Y, M, analysis, unit):
    """Y: genes x conditions protein; M: {method: genes x conditions}; median per-gene Pearson across conditions"""
    rows = []
    for m, X in M.items():
        r = []
        for g in Y.index:
            y = Y.loc[g]; k = y.notna(); x = X.loc[g][k]
            r.append(pearsonr(y[k], x)[0] if k.sum() >= 3 and y[k].std() > 0 and x.std() > 0 else np.nan)
        r = np.array(r); rows.append({"analysis": analysis, "unit": unit, "method": m, "n_genes": int(np.isfinite(r).sum()),
                                      "pearson": np.nanmedian(r), "spearman": np.nan, "sign_agree": float(np.nanmean(r > 0))})
    return rows


rows = []
if SET == "gse94982":
    tmp = OUT / "_gse94982_tmp"
    ns = run_prefix(CODE / "tissue_GSE94982/infer_tissue_gse94982.py", "pd.DataFrame(qc).to_csv", [str(tmp)])
    BL = load_predictors("mouse"); ref, pred, ribo, abd, CONDS = ns["ref"], ns["pred"], ns["ribo"], ns["abd"], ns["CONDS"]
    nodes = {"RECIPE": pred, "RiboSeq": ribo, **{n: {s: f(x) for s, x in ribo.items()} for n, f in BL.items()}}
    G = {m: pd.DataFrame(d, index=ref.gene).loc[lambda f: f.index.notna()].groupby(level=0).mean() for m, d in nodes.items()}
    for s in pred:
        stage, tissue, rep = s.split("_"); c = f"{stage}_{tissue}"
        if c not in abd:  # heart / kidney / lung / retina: no proteome in PXD025201
            continue
        g = abd[c].index.intersection(G["RECIPE"].index)
        rows += m_row(abd[c][g], {m: v.loc[g, s] for m, v in G.items()}, analysis="across_protein", unit=s)
    cm = lambda M, c: M[[s for s in M.columns if s.startswith(c + "_")]].mean(1)
    for a, b in (("E15.5_Brain", "E15.5_Liver"), ("P42_Brain", "P42_Liver"), ("P42_Brain", "E15.5_Brain"), ("P42_Liver", "E15.5_Liver")):
        g = abd[a].index.intersection(abd[b].index).intersection(G["RECIPE"].index)
        yfc = (abd[a][g] - abd[a][g].median()) - (abd[b][g] - abd[b][g].median())
        rows += m_row(yfc, {m: (cm(M, a) - cm(M, b))[g] for m, M in G.items()}, analysis="contrast", unit=f"{a}_vs_{b}")
    for f in tmp.glob("*"):
        f.unlink()
    tmp.rmdir()

elif SET in ("eef2", "mesc"):
    ns = run_prefix(CODE / "round2/b1_external_mouse.py", "DATASETS = ",
                    extra_env={"CKPT_FMT": "/scratch/luyingsu/recipe/revision/server_b/results/ppi_small_pausefix/c18_unknown/mouse_ppi10090v2/model_seed{s}.pth"})
    BL = load_predictors("mouse"); ref, lg, ROOT = ns["ref"], ns["lg"], ns["ROOT"]

    def zs(X, P):
        z = ns["zero_shot"](X, P)
        for r, d in z.items():
            for n, f in BL.items():
                d[n] = f(d["ribo"])
        return z
    KEYS = {"RECIPE": "ens", "RiboSeq": "ribo", "Linear(C18-4)": "lin", **{n: n for n in BL}}
    if SET == "eef2":
        meta = pd.read_csv(ROOT / "public/eef2_liver/meta/ena_runs.tsv", sep="\t"); runs = dict(zip(meta.sample_title, meta.run_accession))
        ctrl = [runs[f"Ribo-seq_liver_control-{i}"] for i in (1, 2, 3)]; kd = [runs[f"Ribo-seq_liver_kd_7days-{i}"] for i in (1, 2, 3)]
        X, P = ns["ribo_inputs"]("eef2_liver", ctrl + kd)
        ms = pd.read_csv(ROOT / "public/eef2_liver/proteome/41598_2020_72399_MOESM3_ESM.txt", sep="\t")
        mp = pd.read_csv(ROOT / "public/eef2_liver/proteome/uniprot_to_ensembl_mapping.csv")
        cc, ck = ["control_1", "control_2", "control_3"], ["knockdown_7days_1", "knockdown_7days_2"]
        for c in cc + ck:
            ms[c] = np.log2(ms[c] / ms[c].median() + 1)
        tx2node = {t: i for i, t in enumerate(ref.tx)}; rm = np.mean([X[r] for r in ctrl + kd], axis=0)
        pairs = [(u, max(n, key=lambda i: rm[i])) for u, g in mp.groupby("uniprot") for n in [[tx2node[t] for t in g.Ensembl_Transcript.dropna() if t in tx2node]] if n]
        t = pd.DataFrame(pairs, columns=["ProteinID", "node"]).merge(ms, on="ProteinID").groupby("node")[cc + ck].mean()  # exact mapping
        nodes = t.index.to_numpy(); yc, yk = t[cc].mean(1).to_numpy(), t[ck].mean(1).to_numpy(); z = zs(X, P)
        for r in ctrl + kd:
            rows += m_row(yc if r in ctrl else yk, {m: z[r][k][nodes] for m, k in KEYS.items()}, analysis="across_protein", unit=r,
                          group="ctrl" if r in ctrl else "KD-7d")
        rows += m_row(yk - yc, {m: np.mean([z[r][k][nodes] for r in kd], 0) - np.mean([z[r][k][nodes] for r in ctrl], 0) for m, k in KEYS.items()},
                      analysis="contrast", unit="KD-7d_vs_ctrl")
    else:
        mm = pd.read_csv(ROOT / "public/mesc/meta/ena_runs.tsv", sep="\t"); mr = dict(zip(mm.sample_title.str.replace("RFP_", ""), mm.run_accession))
        cond = {c: [mr[f"{c}_Rep1"], mr[f"{c}_Rep2"]] for c in ["2iL", "2iL_d1", "2iL_d3", "2iL_d7", "SL", "SL_d1", "SL_d3", "SL_d7", "EpiLSCs"]}
        XM, PM = ns["ribo_inputs"]("mesc", [r for v in cond.values() for r in v])
        src = (CODE / "round2/b1_external_mouse.py").read_text()   # lfq_table exactly as in b1 (needs sym2nodes / xm_mean)
        ns["XM"] = XM; ns["sym2nodes"] = ref.groupby("sym").apply(lambda g: g.index.to_numpy()).to_dict(); ns["xm_mean"] = np.mean([XM[r] for r in XM], axis=0)
        blk = src[src.index("    def lfq_table"):src.index("    fwd = lfq_table")]
        exec(compile("\n".join(l[4:] for l in blk.splitlines()), "lfq_table", "exec"), ns)
        F = pd.read_csv(ROOT / "public/mesc/proteome/Forward_sample_1_to_6_20141022_2i_FCS-Epi_proteinGroups.txt", sep="\t", low_memory=False)
        R = pd.read_csv(ROOT / "public/mesc/proteome/Reverse_samples_7_to_11_30-9-14_FCS_to_2i_proteinGroups_reanalysis.txt", sep="\t", low_memory=False)
        fwd = ns["lfq_table"](F, {"2iL": 1, "SL": 2, "SL_d1": 3, "SL_d3": 4, "SL_d7": 5, "EpiLSCs": 6})
        rev = ns["lfq_table"](R, {"SL_rev": 8, "2iL_d1": 9, "2iL_d3": 10, "2iL_d7": 11, "2iL_rev": 7})
        z = zs(XM, PM)
        pr = lambda c, k: np.mean([z[r][k] for r in cond[{"SL_rev": "SL", "2iL_rev": "2iL"}.get(c, c)]], 0)
        for tab, conds, base, tn in ((fwd, ["2iL", "SL", "SL_d1", "SL_d3", "SL_d7", "EpiLSCs"], "2iL", "forward"),
                                     (rev, ["SL_rev", "2iL_d1", "2iL_d3", "2iL_d7", "2iL_rev"], "SL_rev", "reverse")):
            for c in conds:
                y = tab[c].dropna(); n = y.index.to_numpy()
                rows += m_row(y.to_numpy(), {m: pr(c, k)[n] for m, k in KEYS.items()}, analysis="across_protein", unit=f"{tn}:{c}")
                if c != base:
                    y2 = (tab[c] - tab[base]).dropna(); n2 = y2.index.to_numpy()
                    rows += m_row(y2.to_numpy(), {m: (pr(c, k) - pr(base, k))[n2] for m, k in KEYS.items()}, analysis="contrast", unit=f"{tn}:{c}_vs_{base}")
            full = tab[conds].dropna()
            rows += within_rows(full, {m: pd.DataFrame({c: pr(c, k)[full.index.to_numpy()] for c in conds}, index=full.index) for m, k in KEYS.items()},
                                "within_protein_conditions", tn)

elif SET == "battle":
    ns = run_prefix(CODE / "round2/b4_battle.py", "rows = []",
                    extra_env={"PAUSE_SOURCE": "bam", "CKPT_FMT": "/scratch/luyingsu/recipe/revision/server_b/results/fig3_ppi_swap_pausefix/ppi9606v2/model_seed{s}.pth"},
                    # the dense v2 CSV is not on Nibi; same STRING v2 graph as .npz (as used by the other human sets)
                    replace={"ei = core.load_edge_index(Path(PPI_CSV))":
                             "from scipy import sparse as _sp; from torch_geometric.utils import from_scipy_sparse_matrix as _f; "
                             "ei, _ = _f(_sp.load_npz(ROOT / 'from_A_rebuttal_final/my_project/data/ppi_small_20261023/human_string12_v2.npz').tocoo())"})
    BL = load_predictors("human"); ref, pred, ribo, donors, REL, ABD = ns["ref"], ns["pred"], ns["ribo"], ns["donors"], ns["REL"], ns["ABD"]
    nodes = {"RECIPE": pred, "RiboSeq": ribo, **{n: {d: f(x) for d, x in ribo.items()} for n, f in BL.items()}}
    G = {m: pd.DataFrame(d, index=ref.gene).groupby(level=0).mean() for m, d in nodes.items()}
    for d in donors:
        y = ABD[d].dropna(); g = y.index.intersection(G["RECIPE"].index)
        rows += m_row(y[g], {m: v.loc[g, d] for m, v in G.items()}, analysis="across_protein", unit=d)
    genes = REL.index.intersection(G["RECIPE"].index); Y = REL.loc[genes, donors]; Y = Y[Y.notna().sum(1) >= 20]
    rows += within_rows(Y, {m: v.loc[Y.index, donors] for m, v in G.items()}, "within_protein_donors", "all")

long = pd.DataFrame(rows).assign(set=SET); long.to_csv(OUT / f"{SET}_long.csv", index=False)
summ = long.groupby(["analysis", "method"], sort=False).agg(n_units=("unit", "nunique"), n_genes=("n_genes", "median"), spearman=("spearman", "mean"),
                                                             pearson=("pearson", "mean"), sign_agree=("sign_agree", "mean")).reset_index()
summ.to_csv(OUT / f"{SET}_summary.csv", index=False)
pd.set_option("display.width", 250); print(f"######## {SET}"); print(summ.round(3).to_string(index=False))
