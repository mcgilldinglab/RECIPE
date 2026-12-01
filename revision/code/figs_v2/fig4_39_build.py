"""T18 (29 Nov, user: Figure 4 / S5 on the published 39 challenging proteins; release the list, the code reads it, Methods describe the real
derivation). Builds every table of the 39-protein version (OUT_DIR):
  Supplementary_Table_challenging39.csv  the 39 proteins exactly as printed by the Fig. 4 notebook (2411代码整合找到学得不好的基因新模型.ipynb c31):
        transcript, protein, gene, Ensembl gene; regression |residual| and its rank per published checkpoint (seeds 8, 0, 12; notebook inputs
        x = rNC2, y = NC3, pausing High_Pause_Countskd); in each seed's top 70; in the re-run intersection (33) and in the top-50 set (27);
        published Fig. 4e module
  well_predicted_<N>.csv                 N in 200/400/500/800/1000: smallest mean regression |residual| over the 3 seeds, the 39 excluded
  d_stats.csv / d_gprofiler_query.json   g:Profiler GO:BP + GO:MF of the 39 (Ensembl gene IDs, g:SCS 0.05, highlight)
  e_string_edges.csv                     STRING v12 (local, 9606.protein.links.detailed) edges among the 39, combined score >= 400
  S5_pathway.csv/.pdf                    g:Profiler KEGG / REAC / WP of the 39 (g:SCS 0.05); bars as notebook c56
  S5c_nucleotide_cutoffs.pdf/csv         A/T/C/G proportion of the whole transcript (generate_cutoff_pdfs.py), 39 vs well-predicted N, two-sided Welch
  S5d_amino_acid_cutoffs.pdf/csv         amino-acid proportion (GENCODE v47 translation), 39 vs well-predicted N, two-sided Welch
Usage: fig4_39_build.py OUT_DIR LISTS_DIR"""
import gzip, json, os, re, sys
from pathlib import Path
os.environ["RECIPE_PPI"] = "published"; os.environ["RECIPE_PAUSE"] = "original_mousekd"
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_pausefix")
from common.recipe_bulk_core import MODEL_DIR, NeuralGraph, load_species, predict  # noqa: E402
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np, pandas as pd, requests, torch
from scipy.stats import linregress, ttest_ind

OUT, LD = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True); R = Path("/scratch/luyingsu/recipe")
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 7,
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic"})
SEEDS = (8, 0, 12); CUTS = (200, 400, 500, 800, 1000)
PUB_4E = {"Cytoskeletal proteins (1)": ["SPTAN1", "PLEC", "FLNA"], "Cytoskeletal proteins (2)": ["RACK1", "METAP2", "RSL1D1", "EIF3CL", "EEF1A1"],
          "Ribosomal proteins": ["RPS3", "RPL18"], "Metabolic-related proteins": ["ENO1"], "Cellular stress and molecular chaperones": ["HSPA8"],
          "Keratin-related proteins": ["KRT2", "KRT1", "KRT8", "KRT10"], "Nuclear proteins": ["NSUN2", "RBBP7", "NCL", "TMPO", "IMMT", "H4C15"],
          "Dynamin-related proteins": ["DNM1L"]}
mod_of = {g: m for m, gs in PUB_4E.items() for g in gs}
L = pd.read_csv(LD / "fig4_protein_lists_long.csv")
H39 = list(L[L.list == "notebook_printed_39"].transcript_id); S33 = set(L[L.list == "intersection_top70"].transcript_id); S27 = set(L[L.list == "intersection_top50"].transcript_id)

# ---- residuals of the three published checkpoints (notebook inputs)
sd = load_species("human"); df = sd.df
g = sd.nc.clone(); g.pause = torch.tensor(df["High_Pause_Countskd"].to_numpy(np.float32).reshape(-1, 1))
y = g.y.view(-1).numpy().astype(float); tx = df["transcript_id"].astype(str).str.split(".").str[0].to_numpy(); prot = df["protein_x"].astype(str).str.split(".").str[0].to_numpy()
res = {}
for s in SEEDS:
    m = NeuralGraph(); m.load_state_dict(torch.load(MODEL_DIR / f"241103预测未知cpmlog1p均一化e_200best_models{s}.pth", map_location="cpu"))
    p = predict(m, g, torch.device("cpu")).astype(float); sl, ic, *_ = linregress(p, y); res[s] = np.abs(sl * p + ic - y)
rank = {s: pd.Series(res[s]).rank(ascending=False, method="first").to_numpy().astype(int) for s in SEEDS}
pc = pd.read_csv(R / "external/annotation/pctrangenetest_all.tsv", sep="\t", usecols=["0", "1", "5", "7", "8", "9", "10", "sequence"])
pc["t"] = pc["0"].astype(str).str.split(".").str[0]; pc = pc.drop_duplicates("t").set_index("t")
eg = pd.read_csv(R / "from_A_rebuttal_final/my_project/data/ENSP_GENE.csv"); eg["t"] = eg.transcript_id.astype(str).str.split(".").str[0]
sym = eg.drop_duplicates("t").set_index("t").gene_name.to_dict()
ix = {t: i for i, t in enumerate(tx)}
rows = []
for t in H39:
    i = ix[t]; gene = sym.get(t, str(pc.loc[t, "5"]) if t in pc.index else "")
    rows.append({"transcript_id": t, "protein_id": prot[i], "gene": gene, "ensembl_gene": str(pc.loc[t, "1"]).split(".")[0] if t in pc.index else "",
                 **{f"abs_residual_seed{s}": res[s][i] for s in SEEDS}, **{f"rank_seed{s}": rank[s][i] for s in SEEDS},
                 **{f"in_top70_seed{s}": bool(rank[s][i] <= 70) for s in SEEDS}, "in_rerun_intersection_33": t in S33, "in_top50_set_27": t in S27,
                 "published_fig4e_module": mod_of.get(gene, "")})
TAB = pd.DataFrame(rows); TAB.to_csv(OUT / "Supplementary_Table_challenging39.csv", index=False)
print("39 table:", len(TAB), "| in 33:", int(TAB.in_rerun_intersection_33.sum()), "| in 27:", int(TAB.in_top50_set_27.sum()),
      "| in each seed's top 70:", {s: int(TAB[f"in_top70_seed{s}"].sum()) for s in SEEDS}, "| published 4e genes found:", int((TAB.published_fig4e_module != "").sum()), "of 23",
      "| missing 4e genes:", sorted(set(mod_of) - set(TAB.gene)), flush=True)
mean_res = np.mean([res[s] for s in SEEDS], axis=0); order = [tx[i] for i in np.argsort(mean_res) if tx[i] not in set(H39)]
WELL = {N: order[:N] for N in CUTS}
for N, w in WELL.items():
    pd.DataFrame({"transcript_id": w, "gene": [sym.get(t, "") for t in w]}).to_csv(OUT / f"well_predicted_{N}.csv", index=False)


# ---- g:Profiler
def gost(ids, sources, highlight=False):
    body = {"organism": "hsapiens", "query": ids, "sources": sources, "user_threshold": 0.05, "significance_threshold_method": "g_SCS",
            "all_results": False, "no_evidences": True, "highlight": highlight}
    r = requests.post("https://biit.cs.ut.ee/gprofiler/api/gost/profile/", json=body, timeout=300); r.raise_for_status(); j = r.json()
    t = pd.DataFrame(j["result"])
    if len(t): t["neglog10_padj"] = -np.log10(t.p_value)
    return t, body, j["meta"]["version"]


ens = sorted(set(TAB.ensembl_gene) - {""})
go, body, ver = gost(ens, ["GO:BP", "GO:MF"], highlight=True)
go[["source", "name", "native", "highlighted", "p_value", "neglog10_padj", "term_size", "query_size", "intersection_size"]].to_csv(OUT / "d_stats.csv", index=False)
(OUT / "d_gprofiler_query.json").write_text(json.dumps({"query": body, "gprofiler_version": ver, "n_genes_query": len(ens)}, indent=1))
pw, body, ver = gost(ens, ["KEGG", "REAC", "WP"])
pw[["source", "name", "native", "p_value", "neglog10_padj", "term_size", "query_size", "intersection_size"]].to_csv(OUT / "S5_pathway.csv", index=False)
(OUT / "S5_pathway_query.json").write_text(json.dumps({"query": body, "gprofiler_version": ver, "n_genes_query": len(ens)}, indent=1))
print("GO terms:", len(go), "| S5 pathways:", len(pw), flush=True)
COL = {"KEGG": "#f3d3bc", "REAC": "#8d91c0", "WP": "#b8acb9"}
d = pw.sort_values("neglog10_padj", ascending=True)
fig, ax = plt.subplots(figsize=(4.2, 0.2 * len(d) + 0.8)); ax.barh(d.name, d.neglog10_padj, color=d.source.map(COL))
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=k) for k, c in COL.items() if k in set(d.source)], title="Source", loc="lower right", frameon=False)
ax.set_xlabel(r"-log$_{10}$ ($\mathit{P}_{adj}$)"); ax.set_ylabel("Pathways"); ax.set_title("Significant Pathways from KEGG, REAC, and WP")
fig.savefig(OUT / "S5_pathway.pdf", bbox_inches="tight"); plt.close(fig)

# ---- STRING v12 edges among the 39 (aliases: transcript, archived transcript, gene, HGNC symbol; first hit wins)
al = {}
with gzip.open(R / "public/string/9606.protein.aliases.v12.0.txt.gz", "rt") as fh:
    next(fh)
    for line in fh:
        sid, alias, src = line.rstrip("\n").split("\t")
        if src in ("Ensembl_transcript", "Ensembl_archive_transcript", "Ensembl_gene", "Ensembl_HGNC_symbol"):
            al.setdefault((src, alias.split(".")[0]), sid)
hp = {}
for r_ in TAB.itertuples():
    for key in (("Ensembl_transcript", r_.transcript_id), ("Ensembl_archive_transcript", r_.transcript_id), ("Ensembl_gene", r_.ensembl_gene), ("Ensembl_HGNC_symbol", r_.gene)):
        if key in al: hp.setdefault(al[key], r_.gene); break
edges = []
with gzip.open(R / "public/string/9606.protein.links.detailed.v12.0.txt.gz", "rt") as fh:
    next(fh)
    for line in fh:
        a, b, *rest = line.split()
        if a in hp and b in hp and a < b and int(rest[-1]) >= 400:
            edges.append({"protein1": a, "protein2": b, "gene1": hp[a], "gene2": hp[b], "combined_score": int(rest[-1])})
E = pd.DataFrame(edges); E.to_csv(OUT / "e_string_edges.csv", index=False)
conn = set(E.gene1) | set(E.gene2) if len(E) else set()
print("STRING: mapped", len(hp), "of 39 |", len(E), "edges (>= 400) |", len(conn), "connected genes | published 4e genes connected:",
      len(conn & set(mod_of)), "| connected but not in published 4e:", sorted(conn - set(mod_of)), flush=True)

# ---- S5c / S5d across easy cutoffs
AA = list("ACDEFGHIKLMNPQRSTVWY")
tr = pd.read_csv(R / "from_A_figcode_20261030/data/humangencode_v47_pc_translations.csv", usecols=["transcript_id", "sequence"])
tr["t"] = tr.transcript_id.str.split(".").str[0]; tr = tr.drop_duplicates("t").set_index("t")
nuc = lambda ts: pd.DataFrame([{n: pc.loc[t, "sequence"].count(n) / len(pc.loc[t, "sequence"]) for n in "ATCG"} for t in ts if t in pc.index])
aac = lambda ts: pd.DataFrame([{a: tr.loc[t, "sequence"].count(a) / len(tr.loc[t, "sequence"]) for a in AA} for t in ts if t in tr.index])
stars = lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
C_H, C_W = "#B6C6B8", "#838EAB"
nh, ah = nuc(H39), aac(H39); srows = []
show = (200, 500, 800, 1000)   # cutoffs of the published S5c / S5d
fig, axes = plt.subplots(1, len(show), figsize=(7.2, 2.0), sharey=True)
for ax, N in zip(axes, show):
    nw = nuc(WELL[N])
    for i, n in enumerate("ATCG"):
        for j, (d_, c) in enumerate(((nw[n], C_W), (nh[n], C_H))):
            ax.boxplot([d_], positions=[i * 3 + 1 + j], widths=0.7, patch_artist=True, showfliers=False, boxprops=dict(facecolor=c, linewidth=0.6),
                       medianprops=dict(color="black", linewidth=0.6), whiskerprops=dict(linewidth=0.6), capprops=dict(linewidth=0.6))
        pv = ttest_ind(nh[n], nw[n], equal_var=False).pvalue; top = max(nh[n].max(), nw[n].max())
        ax.plot([i * 3 + 1, i * 3 + 2], [top + 0.01] * 2, color="black", lw=0.6); ax.text(i * 3 + 1.5, top + 0.012, stars(pv), ha="center", color="red" if pv < 0.05 else "black")
        srows.append({"panel": "S5c", "easy_cutoff": N, "feature": n, "n_challenging": len(nh), "n_well": len(nw), "mean_challenging": nh[n].mean(), "mean_well": nw[n].mean(), "P_two_sided_welch": pv})
    ax.set_xticks([i * 3 + 1.5 for i in range(4)], list("ATCG")); ax.set_title(f"Well-predicted N = {N}")
axes[0].set_ylabel("Nucleotide proportion"); axes[-1].scatter([], [], color=C_W, label="Well-predicted"); axes[-1].scatter([], [], color=C_H, label="Challenging (39)")
axes[-1].legend(frameon=False, fontsize=6, loc="lower right"); fig.tight_layout(); fig.savefig(OUT / "S5c_nucleotide_cutoffs.pdf", bbox_inches="tight"); plt.close(fig)
fig, axes = plt.subplots(len(show), 1, figsize=(7.2, 1.9 * len(show)), sharex=True)
for ax, N in zip(axes, show):
    aw = aac(WELL[N])
    for i, a in enumerate(AA):
        for j, (d_, c) in enumerate(((aw[a], C_W), (ah[a], C_H))):
            ax.boxplot([d_], positions=[i * 3 + 1 + j], widths=0.75, patch_artist=True, showfliers=False, boxprops=dict(facecolor=c, linewidth=0.5),
                       medianprops=dict(color="black", linewidth=0.5), whiskerprops=dict(linewidth=0.5), capprops=dict(linewidth=0.5))
        pv = ttest_ind(ah[a], aw[a], equal_var=False).pvalue; top = max(np.percentile(d_, 75) + 1.5 * (np.percentile(d_, 75) - np.percentile(d_, 25)) for d_ in (aw[a], ah[a]))
        ax.text(i * 3 + 1.5, top + 0.004, stars(pv), ha="center", fontsize=6, color="red" if pv < 0.05 else "black")
        srows.append({"panel": "S5d", "easy_cutoff": N, "feature": a, "n_challenging": len(ah), "n_well": len(aw), "mean_challenging": ah[a].mean(), "mean_well": aw[a].mean(), "P_two_sided_welch": pv})
    ax.set_ylabel("Proportion"); ax.set_title(f"Well-predicted N = {N}", fontsize=7)
axes[-1].set_xticks([i * 3 + 1.5 for i in range(len(AA))], AA); axes[-1].set_xlabel("Amino Acid"); fig.tight_layout()
fig.savefig(OUT / "S5d_amino_acid_cutoffs.pdf", bbox_inches="tight"); plt.close(fig)
pd.DataFrame(srows).to_csv(OUT / "S5cd_cutoff_stats.csv", index=False); print("S5c/S5d done", flush=True)
