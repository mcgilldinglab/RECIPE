"""T18 (28 Nov, user: unify every Fig. 4 / Supplementary Fig. S5 panel on the 27 challenging-to-predict proteins (except 4a and S5a), and keep
all original lists). Published Module A checkpoints (241103预测未知cpmlog1p均一化e_200best_models{8,0,12}.pth), human, all 7,132 proteins, inputs
of the Fig. 4 notebook (2411代码整合找到学得不好的基因新模型.ipynb c6/c7): x = rNC2, y = NC3 (log2(x/median + 1)), pausing = High_Pause_Countskd,
published 'unknown' PPI without added self loops (load_species, RECIPE_PPI=published, RECIPE_PAUSE=original_mousekd: human columns unchanged).
1. Lists (OUT/lists/): every set used by the published and the revised panels, with transcript, protein and gene:
   identity_top70_s<seed>   notebook c7/c13/c23: 70 largest |y - y_pred| / sqrt(2) per seed (highlighted in 4a = seed 8, S5a = seeds 0, 12)
   regression_top70_s<seed> notebook c9/c15/c26 and generate_cutoff_pdfs.py: 70 largest regression |residual| per seed; intersection_top70
   regression_top50_s<seed> generate_challenging_codon_metric_figures.py: 50 largest; intersection_top50 = the 27 challenging proteins
   notebook_printed_39      the 39-protein intersection printed by the notebook (c31 output), as published in 4d / S5 pathways
   smallest500_s<seed>, intersection_smallest500   notebook c10/c32/c33 and generate_cutoff_pdfs.py (easy set by intersection)
   easy_meanresid_<N>       unified easy sets: the N proteins with the smallest mean regression |residual| over the 3 seeds, hard excluded
   Checks that intersection_top50 equals the 27 of the revised Figure 4 (revised_figures_oldppi_orig3/Fig4/Fig4_hard_proteins.csv).
2. S5 pathway panel on the 27 (OUT/S5_pathway/): g:Profiler KEGG / REAC / WP, g:SCS 0.05, significant terms, same gene IDs as the revised 4d
   query (d_gprofiler_query.json); bar plot as notebook c56 (sorted by -log10 adjusted P, colours KEGG #f3d3bc / REAC #8d91c0 / WP #b8acb9).
   The published 39 are queried the same way as a reference (not drawn).
Usage: fig4_lists_s5pathway.py OUT_DIR"""
import json, os, sys
from pathlib import Path
os.environ["RECIPE_PPI"] = "published"; os.environ["RECIPE_PAUSE"] = "original_mousekd"
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_pausefix")
from common.recipe_bulk_core import MODEL_DIR, NeuralGraph, load_species, predict  # noqa: E402
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np, pandas as pd, requests, torch
from scipy.stats import linregress

OUT = Path(sys.argv[1]); (OUT / "lists").mkdir(parents=True, exist_ok=True); (OUT / "S5_pathway").mkdir(parents=True, exist_ok=True)
R = Path("/scratch/luyingsu/recipe"); REV = R / "revision/server_b/deliverables_round2/revised_figures_oldppi_orig3/Fig4"
SEEDS = (8, 0, 12)
NOTEBOOK_39 = """ENST00000216218 ENST00000252244 ENST00000309268 ENST00000309680 ENST00000322810 ENST00000323666 ENST00000352331 ENST00000355674
ENST00000356936 ENST00000369856 ENST00000370768 ENST00000380087 ENST00000393053 ENST00000396389 ENST00000398944 ENST00000402285 ENST00000409563
ENST00000442664 ENST00000449699 ENST00000506139 ENST00000514455 ENST00000523908 ENST00000528847 ENST00000534567 ENST00000539948 ENST00000543662
ENST00000546500 ENST00000548044 ENST00000549273 ENST00000549701 ENST00000552150 ENST00000612061 ENST00000614428 ENST00000630804 ENST00000635956
ENST00000646370 ENST00000647131 ENST00000673047 ENST00000677556""".split()   # c31 output, version stripped
assert len(NOTEBOOK_39) == 39

# ---- predictions of the three published checkpoints with the notebook inputs
sd = load_species("human"); df = sd.df
g = sd.nc.clone(); g.pause = torch.tensor(df["High_Pause_Countskd"].to_numpy(np.float32).reshape(-1, 1))
y = g.y.view(-1).numpy(); tx = df["transcript_id"].astype(str).str.split(".").str[0].to_numpy()
prot = df["protein_x"].astype(str).str.split(".").str[0].to_numpy()
eg = pd.read_csv(R / "from_A_rebuttal_final/my_project/data/ENSP_GENE.csv"); eg["t"] = eg.transcript_id.astype(str).str.split(".").str[0]
sym = eg.drop_duplicates("t").set_index("t").gene_name.to_dict()
P = {}
for s in SEEDS:
    m = NeuralGraph(); m.load_state_dict(torch.load(MODEL_DIR / f"241103预测未知cpmlog1p均一化e_200best_models{s}.pth", map_location="cpu"))
    P[s] = predict(m, g, torch.device("cpu"))
ident = {s: np.abs(y - P[s]) / np.sqrt(2) for s in SEEDS}
reg = {}
for s in SEEDS:
    sl, ic, *_ = linregress(P[s], y); reg[s] = np.abs(sl * P[s] + ic - y)
diff = {s: np.abs(P[s] - y) for s in SEEDS}

rows, sets = [], {}


def add(name, idx, value, rule, used_in):
    idx = list(idx); sets[name] = (set(tx[idx]), rule, used_in)
    for k, i in enumerate(idx, 1):
        rows.append({"list": name, "rank": k, "transcript_id": tx[i], "protein_id": prot[i], "gene": sym.get(tx[i], ""),
                     "value": None if value is None else float(value[i]), "rule": rule})


for s in SEEDS:
    o = np.argsort(-ident[s])[:70]; add(f"identity_top70_s{s}", o, ident[s], f"seed {s}: 70 largest |y - y_pred|/sqrt(2) (notebook c7/c13/c23)",
                                        {8: "published 4a (highlighted)", 0: "published S5a (seed 0)", 12: "published S5a (seed 12)"}[s])
    for k in (70, 50):
        o = np.argsort(-reg[s])[:k]; add(f"regression_top{k}_s{s}", o, reg[s], f"seed {s}: {k} largest regression |residual|", "per-seed step")
    o = np.argsort(diff[s])[:500]; add(f"smallest500_s{s}", o, diff[s], f"seed {s}: 500 smallest |y - y_pred|", "per-seed step")
idx_of = {t: i for i, t in enumerate(tx)}
for k in (70, 50):
    inter = sorted(set.intersection(*[sets[f"regression_top{k}_s{s}"][0] for s in SEEDS]))
    add(f"intersection_top{k}", [idx_of[t] for t in inter], None, f"regression top {k} per seed, intersected over seeds 8/0/12",
        "published 4c, S5c/S5d (generate_cutoff_pdfs.py; notebook printed 39 for the same rule)" if k == 70 else
        "published 4b; revised 4a-4f, S5c/S5d, S5 pathway (THE 27 CHALLENGING PROTEINS)")
add("notebook_printed_39", [idx_of[t] for t in NOTEBOOK_39], None, "intersection printed by the notebook (c31), top 70 per seed",
    "published 4d (GO, '39通路'), S5 pathway (KEGG/REAC/WP), source of the 4e network")
inter_e = sorted(set.intersection(*[sets[f"smallest500_s{s}"][0] for s in SEEDS]))
add("intersection_smallest500", [idx_of[t] for t in inter_e], None, "500 smallest |y - y_pred| per seed, intersected",
    "published easy set of the notebook (printed 37) and of generate_cutoff_pdfs.py at cutoff 500")
hard27 = sets["intersection_top50"][0]; mean_reg = np.mean([reg[s] for s in SEEDS], axis=0)
order = [i for i in np.argsort(mean_reg) if tx[i] not in hard27]
for N in (200, 400, 500, 800, 1000):
    add(f"easy_meanresid_{N}", order[:N], mean_reg, f"{N} smallest mean regression |residual| over seeds 8/0/12, challenging excluded",
        "revised 4b/4c (N = 500) and S5c/S5d cutoffs" if N == 500 else "revised S5c/S5d cutoff")

rev27 = set(pd.read_csv(REV / "Fig4_hard_proteins.csv").transcript_id.astype(str))
check = {"intersection_top50_n": len(hard27), "equals_revised_Fig4_27": hard27 == rev27, "notebook_39_reproduced_by_top70_rule": len(sets["intersection_top70"][0])}
L = pd.DataFrame(rows); L.to_csv(OUT / "lists" / "fig4_protein_lists_long.csv", index=False)
summ = [{"list": n, "n": len(v[0]), "overlap_with_27": len(v[0] & hard27), "overlap_with_notebook_39": len(v[0] & set(NOTEBOOK_39)),
         "overlap_with_top70_intersection": len(v[0] & sets["intersection_top70"][0]), "rule": v[1], "used_in": v[2]} for n, v in sets.items()]
pd.DataFrame(summ).to_csv(OUT / "lists" / "fig4_protein_lists_summary.csv", index=False)
(OUT / "lists" / "checks.json").write_text(json.dumps(check, indent=2)); print(json.dumps(check), flush=True)
print(pd.DataFrame(summ)[["list", "n", "overlap_with_27", "overlap_with_notebook_39", "used_in"]].to_string(index=False), flush=True)

# ---- S5 pathway panel (KEGG / REAC / WP) on the 27; the published 39 as a reference
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 7,
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic"})
q27 = json.loads((REV / "d_gprofiler_query.json").read_text())["query"]["query"]
tsv = pd.read_csv(R / "external/annotation/pctrangenetest_all.tsv", sep="\t", usecols=["0", "1"]); tsv["t"] = tsv["0"].astype(str).str.split(".").str[0]
gid = tsv.drop_duplicates("t").set_index("t")["1"].astype(str).str.split(".").str[0].to_dict()
q39 = sorted({gid[t] for t in NOTEBOOK_39 if t in gid})
COL = {"KEGG": "#f3d3bc", "REAC": "#8d91c0", "WP": "#b8acb9"}
for tag, q in (("27", q27), ("published39_reference", q39)):
    body = {"organism": "hsapiens", "query": q, "sources": ["KEGG", "REAC", "WP"], "user_threshold": 0.05, "significance_threshold_method": "g_SCS",
            "all_results": False, "no_evidences": True}
    r = requests.post("https://biit.cs.ut.ee/gprofiler/api/gost/profile/", json=body, timeout=300); r.raise_for_status(); j = r.json()
    t = pd.DataFrame(j["result"])
    t = t[["source", "name", "native", "p_value", "term_size", "query_size", "intersection_size"]].assign(neglog10_padj=lambda d: -np.log10(d.p_value)) if len(t) else t
    t.to_csv(OUT / "S5_pathway" / f"S5_pathway_{tag}.csv", index=False)
    (OUT / "S5_pathway" / f"S5_pathway_{tag}_query.json").write_text(json.dumps({"query": body, "gprofiler_version": j["meta"]["version"], "n_genes_query": len(q)}, indent=1))
    print(f"S5 pathway {tag}: {len(q)} genes, {len(t)} significant terms", flush=True)
    if tag == "27" and len(t):
        d = t.sort_values("neglog10_padj", ascending=True)
        fig, ax = plt.subplots(figsize=(4.2, 0.22 * len(d) + 0.7))
        ax.barh(d.name, d.neglog10_padj, color=d.source.map(COL))
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=k) for k, c in COL.items() if k in set(d.source)], title="Source", loc="lower right", frameon=False)
        ax.set_xlabel(r"-log$_{10}$ ($\mathit{P}_{adj}$)"); ax.set_ylabel("Pathways"); ax.set_title("Significant Pathways from KEGG, REAC, and WP")
        fig.savefig(OUT / "S5_pathway" / "S5_pathway_27.pdf", bbox_inches="tight"); fig.savefig(OUT / "S5_pathway" / "S5_pathway_27.png", dpi=200, bbox_inches="tight"); plt.close(fig)
