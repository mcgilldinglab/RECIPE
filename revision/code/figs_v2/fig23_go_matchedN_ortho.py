# T18 copy (28 Nov, user: as the Methods, 'DEPs from mouse datasets were first mapped to their human ortholog gene symbols before enrichment
# analysis'): mouse gene lists (selected exactly as before, matched N on the mouse IDs) are mapped to human ortholog gene symbols with
# g:Profiler g:Orth (all orthologs kept, unique symbols, unmapped dropped) and enriched with organism = hsapiens; human unchanged.
# Otherwise identical to fig23_go_matchedN.py.
# T18 (8 Nov, user): matched N: real = measured down-regulated DEPs (P < 0.05, logFC < -0.25; N of them), predicted = the N most negative logFC
# with P < 0.05 (fold changes of RECIPE are compressed, so a fixed fold-change cut-off is not comparable). Otherwise identical to fig23_go_top500.py.
# T18 (8 Nov, user): down-regulated = limma P < 0.05 and logFC < 0, top 500 by logFC (most negative), real and predicted alike; input folder,
# model tag and species from the command line. Otherwise identical to fig3_go_v2_oldppi_h3m0.py (g:Profiler GO:MF, g:SCS, panels).
# T18 copy (8 Nov, user): Figure 2 model human seed 3, mouse seed 0 (inputs *_oldppi_h3m0); otherwise identical to fig3_go_v2_oldppi.py.
# T18 copy (7 Nov): Figure 2 model = old unknown PPI Module B seed 3 (log2fc_concordance_oldppi_h3m0 / topn_overlap_venn_medianaligned_oldppi_h3m0); otherwise unchanged.
"""T17-C / T17-A: GO panels of Figure 3 d/e/i/j (Module A v2 seed 8, held-out-protein model) and Figure 2 d/e/i/j (Module B with
the full training schedule, Figure 2 seeds human 12 / mouse 5); STRING v2, corrected pausing.

Procedure of the published panels (2411代码整合预测未知下游通路.ipynb c40 + the R/web steps, as reconstructed on Rorqual in
code/fig3_ppi_swap/{dep_rrho.R, go_gprofiler.py, plot_fig3.py}):
- limma KD vs NC: real = measured MS (<sp>_limma_measured.csv), predicted = Fig 3: log2fc_concordance_20261021/<sp>_limma_A_v2_seed8.csv,
  Fig 2: log2fc_concordance_oldppi_h3m0/<sp>_limma_B_fig2.csv (not median-aligned, as the notebooks); down-regulated = P.Value < 0.05 and
  logFC < -0.25 (riboseq差异基因.R as quoted in fig3_ppi_swap/dep_rrho.R).
- g:Profiler GO:MF (hsapiens / mmusculus), g:SCS threshold 0.05, annotated domain scope (web default); all terms kept.
- d / i: union of the top-10 significant terms of each side (by adjusted P), -log10 adjusted P mirrored, real left (green) and
  predicted right (blue), colours of plot_fig3.py / the published panel.
- e / j: Venn of significant terms; one-sided hypergeometric P with a constant background as in the notebook (c40 hard-codes 1251).
  Constants used = the values that reproduce the published P from the published counts: Fig 3 human 1252 (2.76e-48), mouse 1536
  (2.52e-38); Fig 2 human 1252 (1.61e-51), mouse 1023 (6.36e-38). The stats also give P with a data-driven background (number of
  distinct GO:MF terms g:Profiler tested for either list).
Usage: fig3_go_v2.py OUT_DIR [FIG = 3 (default) or 2]
T18 version usage: fig23_go_top500.py OUT_DIR FIG LIMMA_DIR MODEL_TAG SPECIES[,SPECIES]"""
import json, sys
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np, pandas as pd, requests
from scipy.stats import hypergeom

R = Path("/scratch/luyingsu/recipe"); P2 = R / "revision/server_b/results/v2_reruns/pausefix"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); FIG = int(sys.argv[2]) if len(sys.argv) > 2 else 3
L, MODEL, SPS = Path(sys.argv[3]), sys.argv[4], sys.argv[5].split(",")  # T18: limma folder (measured + model), model tag, species
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 8})
GREEN, BLUE = "#9DBF8E", "#8DB8CF"
ORG = {"human": "hsapiens", "mouse": "mmusculus"}; BG = {3: {"human": 1252, "mouse": 1536}, 2: {"human": 1252, "mouse": 1023}}[FIG]
PANEL = {"human": ("d", "e"), "mouse": ("i", "j")}
CELL = {"human": "HEK293T", "mouse": "C18"}
URL = "https://biit.cs.ut.ee/gprofiler/api/gost/profile/"


def to_human(ids):
    r = requests.post("https://biit.cs.ut.ee/gprofiler/api/orth/orth/", json={"organism": "mmusculus", "target": "hsapiens", "query": ids}, timeout=300)
    r.raise_for_status(); t = pd.DataFrame(r.json()["result"]); t = t[(t.ortholog_ensg != "N/A") & t.name.notna() & (t.name != "N/A")]
    return sorted(set(t.name))


def gost(genes, org):
    if org == "mmusculus":  # T18 (28 Nov): human orthologs, human GO
        genes, org = to_human(genes), "hsapiens"
    body = {"organism": org, "query": genes, "sources": ["GO:MF"], "user_threshold": 0.05, "significance_threshold_method": "g_SCS",
            "domain_scope": "annotated", "all_results": True, "no_evidences": True, "no_iea": False}
    r = requests.post(URL, json=body, timeout=300); r.raise_for_status(); j = r.json()
    res = pd.DataFrame(j["result"])[["native", "name", "p_value", "significant", "term_size", "query_size", "intersection_size"]]
    res["neg_log10_padj"] = -np.log10(res.p_value)
    return res.sort_values("p_value"), j["meta"]["version"], body


def sci(p):
    m, e = f"{p:.2e}".split("e"); return f"{float(m):.2f}×10$^{{{int(e)}}}$"


for sp in SPS:
    pd_, pe = PANEL[sp]
    meas = pd.read_csv(L / f"{sp}_limma_measured.csv", index_col=0); pred = pd.read_csv(L / f"{sp}_limma_{MODEL}.csv", index_col=0)
    NDEP = int(((meas["P.Value"] < 0.05) & (meas.logFC < -0.25)).sum())  # T18: N = number of measured down-regulated DEPs (MS limma P < 0.05, logFC < -0.25)
    down = lambda t: [i.split(".")[0] for i in t[(t["P.Value"] < 0.05) & (t.logFC < 0)].sort_values("logFC", kind="stable").index[:NDEP]]  # the N most negative (MS: exactly its DEPs)
    bd, ad = down(meas), down(pred)
    b, ver, body = gost(bd, ORG[sp]); a, _, _ = gost(ad, ORG[sp])
    b.to_csv(OUT / f"{pd_}_go_mf_real_down.csv", index=False); a.to_csv(OUT / f"{pd_}_go_mf_predicted_down.csv", index=False)
    top = list(dict.fromkeys(list(b[b.significant].head(10).name) + list(a[a.significant].head(10).name)))
    bar = pd.DataFrame({"term_name": top})
    bar["real_neg_log10_padj"] = bar.term_name.map(b.drop_duplicates("name").set_index("name").neg_log10_padj)
    bar["predicted_neg_log10_padj"] = bar.term_name.map(a.drop_duplicates("name").set_index("name").neg_log10_padj)
    bar = bar.sort_values("term_name", ascending=False).reset_index(drop=True)
    bar.assign(n_real_down=len(bd), n_predicted_down=len(ad), gprofiler_version=ver).to_csv(OUT / f"{pd_}_stats.csv", index=False)
    fig, (l, r) = plt.subplots(1, 2, figsize=(5.2, 0.25 * len(bar) + 0.9), sharey=True, gridspec_kw={"wspace": 0.05})
    y = np.arange(len(bar))
    l.barh(y, bar.real_neg_log10_padj.fillna(0), color=GREEN); l.invert_xaxis(); l.set_yticks(y, bar.term_name)
    r.barh(y, bar.predicted_neg_log10_padj.fillna(0), color=BLUE)
    l.set_title("GO Terms Enriched in\nReal Downregulated Proteins"); r.set_title("GO Terms Enriched in\nPredicted Downregulated Proteins")
    for ax in (l, r): ax.set_xlabel("-log$_{10}$ ($P_{adj}$)")
    fig.savefig(OUT / f"Fig{FIG}{pd_}.pdf", bbox_inches="tight"); plt.close(fig)
    sb, sa = set(b[b.significant].native), set(a[a.significant].native); x = len(sb & sa)
    hp = float(hypergeom.sf(x - 1, BG[sp], len(sb), len(sa)))
    tested = len(set(b.native) | set(a.native)); hp_data = float(hypergeom.sf(x - 1, tested, len(sb), len(sa)))
    venn = {"panel": pe, "species": sp, "real_terms": len(sb), "predicted_terms": len(sa), "shared": x, "real_only": len(sb - sa),
            "predicted_only": len(sa - sb), "background": BG[sp], "hypergeom_P_one_sided": hp, "background_data_driven": tested, "hypergeom_P_data_driven": hp_data, "n_real_down": len(bd), "n_predicted_down": len(ad),
            "dep_rule": f"limma P.Value < 0.05 and logFC < 0, the N = {NDEP} with the most negative logFC (N = measured DEPs, P < 0.05 and logFC < -0.25)", "gprofiler_version": ver, "query": {k: v for k, v in body.items() if k != "query"},
            "inputs": [str(L / f"{sp}_limma_measured.csv"), str(L / f"{sp}_limma_{MODEL}.csv")]}
    pd.DataFrame([venn]).to_csv(OUT / f"{pe}_stats.csv", index=False); print(venn, flush=True)
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    ra, rb = np.sqrt(max(len(sb), 1) / np.pi), np.sqrt(max(len(sa), 1) / np.pi)
    # centre distance so that the lens area is proportional to the overlap (bisection on the circle-circle intersection area)
    def lens(d):
        if d >= ra + rb: return 0.0
        if d <= abs(ra - rb): return np.pi * min(ra, rb) ** 2
        a1 = ra ** 2 * np.arccos((d ** 2 + ra ** 2 - rb ** 2) / (2 * d * ra)); a2 = rb ** 2 * np.arccos((d ** 2 + rb ** 2 - ra ** 2) / (2 * d * rb))
        return a1 + a2 - 0.5 * np.sqrt((-d + ra + rb) * (d + ra - rb) * (d - ra + rb) * (d + ra + rb))
    lo, hi = abs(ra - rb), ra + rb
    for _ in range(60):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if lens(mid) > x else (lo, mid)  # T18 fix (labels centred in each region): circle area = n, so the lens must be x (was x / pi)
    d = (lo + hi) / 2
    print(f'venn {sp}: areas real {np.pi * ra ** 2:.1f} (n {len(sb)}), predicted {np.pi * rb ** 2:.1f} (n {len(sa)}), overlap {lens(d):.1f} (n {x})', flush=True)
    ax.add_patch(Circle((0, 0), ra, color=GREEN, alpha=0.55, lw=0)); ax.add_patch(Circle((d, 0), rb, color=BLUE, alpha=0.55, lw=0))
    ax.text((-ra + d - rb) / 2, 0, str(len(sb - sa)), ha="center", va="center", fontweight="bold")
    ax.text((d - rb + ra) / 2, 0, str(x), ha="center", va="center", fontweight="bold")
    ax.text((ra + d + rb) / 2, 0, str(len(sa - sb)), ha="center", va="center", fontweight="bold")
    ax.text(-ra * 1.3, max(ra, rb) * 1.12, "Real GO terms", color="#4E8A3E"); ax.text(d, -rb * 1.2, "Predicted GO terms", color="#3B78A0", ha="center")
    ax.text(d + rb * 0.2, max(ra, rb) * 1.12, f"$P$ = {sci(hp)}" if hp < 0.05 else "NA")
    ax.set_xlim(-ra * 1.5, d + rb * 1.3); ax.set_ylim(-max(ra, rb) * 1.4, max(ra, rb) * 1.35); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Gene Ontology enrichment analysis")
    fig.savefig(OUT / f"Fig{FIG}{pe}.pdf", bbox_inches="tight"); plt.close(fig)
