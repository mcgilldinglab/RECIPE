# T18 copy (29 Nov, user: Figs 3-6 with seed 15): for a seed without a saved identity_top70 list (e.g. 15) the 70 largest |y - y_pred|/sqrt(2) of this seed are
# computed here (same rule as the lists); for a seed with a saved list the overlap is printed. Otherwise identical to fig4_oldstyle_39.py.
# T18 copy (29 Nov, user: Figure 4 on the published 39 challenging proteins): the challenging set is READ from the released list
# (notebook_printed_39 = Supplementary_Table_challenging39.csv), well-predicted = BUILD_DIR/well_predicted_500.csv (39 excluded), d and e tables
# from fig4_39_build.py; e = the published modules, genes and layout of Fig. 4e (positions read from riboseq_figure4.pdf) with STRING v12 edges
# (combined score >= 400). Usage: fig4_oldstyle_39.py OUT_PDF LISTS_DIR BUILD_DIR. Otherwise identical to fig4_oldstyle.py.
"""T18 (29 Nov, user): Figure 4 redrawn in the style and size of the original figure (deliverables_round2/figures/oldfigure/riboseq_figure4.pdf,
612 x 569 pt), unified on the 27 challenging-to-predict proteins (except 4a, which keeps the per-seed highlighting as the user asked).
Published Module A checkpoints (241103预测未知..._models{8,0,12}.pth), human, all 7,132 proteins, inputs of the Fig. 4 notebook (x = rNC2,
y = NC3, pausing = High_Pause_Countskd, published PPI). Sets from fig4_lists_s5pathway.py (OUT_LISTS/fig4_protein_lists_long.csv):
  challenging = intersection_top50 (27): per seed the 50 largest regression |residuals|, intersected over seeds 8/0/12
  well-predicted = easy_meanresid_500: the 500 smallest mean regression |residual| over the three seeds (challenging excluded)
  a: seed 8, highlighted = identity_top70_s8 (70 largest |y - y_pred| / sqrt(2), as the published 4a)
Panels:
  a  scatter (seed 8) with marginal histograms, regression line, Pearson r (two-sided P)
  b  GC3 / AT3 of the CDS (external/annotation/pctrangenetest_all.tsv, >= 1 codon), challenging vs well-predicted, one-sided Welch
     (GC3 lower, AT3 higher); generate_challenging_codon_metric_figures.py uses the same sets
  c  amino-acid composition (GENCODE v47 translations), challenging vs well-predicted, two-sided Welch; letters red if P < 0.05
  d  GO:BP + GO:MF of the 27 (d_stats.csv of the revised Fig. 4, g:Profiler g:SCS); label colours by theme as the published panel
     (blue: cytoskeleton / filament / fiber / epidermis / cell adhesion / structural molecule; green: 'translation' and biosynthetic processes;
     purple: apoptotic)
  e  STRING v12 network of the 27 (combined score >= 400) with the MCL modules of the revised Fig. 4 (e_string_edges.csv /
     e_string_clusters.csv); module names are provisional (from the members)
  f  Pearson r, predicted vs real and Ribo-seq vs real, challenging (27) vs all other proteins, seed 8
Usage: fig4_oldstyle.py OUT_PDF LISTS_DIR REVISED_FIG4_DIR"""
import os, re, sys
from pathlib import Path
os.environ["RECIPE_PPI"] = "published"; os.environ["RECIPE_PAUSE"] = "original_mousekd"
sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_pausefix")
from common.recipe_bulk_core import MODEL_DIR, NeuralGraph, load_species, predict  # noqa: E402
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
import networkx as nx, numpy as np, pandas as pd, torch
from scipy.stats import pearsonr, ttest_ind

OUT, LD, RF = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.parent.mkdir(parents=True, exist_ok=True)
R = Path("/scratch/luyingsu/recipe")
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 7,
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                     "mathtext.bf": "Liberation Sans:bold", "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5})
W, H = 612.0, 569.37
INK, RED = "#231f20", "#ee2d2a"
SCAT, HARD_C, HISTX, HISTY = "#C3ABC1", "#AFC4AE", "#A7BDA9", "#A3C0D2"
C_WELL, C_HARD = "#838EAB", "#B6C6B8"                         # box fills of the original b / c
GO_BP, GO_MF = "#C9AFC8", "#B2CAD8"
F_COL = ["#7F8BB0", "#B2CAD8", "#B7C7B9", "#C1A9C0"]           # f points as the original
MOD_COL = ["#8490AF", "#ECC8B4", "#B7C7B9", "#C1A9C0", "#B2CAD8", "#E7D9DB", "#CFEBEF", "#E7E2F1"]
MOD_NAME = {1: "Translation and chromatin", 2: "Keratin-related proteins", 3: "Ribosomal and nucleolar proteins", 4: "Metabolic-related proteins",
            5: "Nuclear proteins", 6: "Actin cytoskeleton", 7: "Mitochondrial proteins", 8: "Spectrin / calmodulin"}   # provisional

L = pd.read_csv(LD / "fig4_protein_lists_long.csv")
HARD = list(pd.read_csv(RF / "Supplementary_Table_challenging39.csv").transcript_id); WELL = list(pd.read_csv(RF / "well_predicted_500.csv").transcript_id)
A_SEED = int(os.environ.get("A_SEED", "8"))   # T18 (29 Nov, user: 4a/f seed = one of the three seeds of the 39 (8 / 0 / 12), whichever is better)
HL8 = set(L[L.list == f"identity_top70_s{A_SEED}"].transcript_id); assert len(HARD) == 39 and len(WELL) == 500 and set(HARD) == set(L[L.list == 'notebook_printed_39'].transcript_id)

# ---- predictions (seed 8) with the notebook inputs
sd = load_species("human"); df = sd.df
g = sd.nc.clone(); g.pause = torch.tensor(df["High_Pause_Countskd"].to_numpy(np.float32).reshape(-1, 1))
y = g.y.view(-1).numpy(); x_ribo = g.x.view(-1).numpy(); tx = df["transcript_id"].astype(str).str.split(".").str[0].to_numpy()
m = NeuralGraph(); m.load_state_dict(torch.load(MODEL_DIR / f"241103预测未知cpmlog1p均一化e_200best_models{A_SEED}.pth", map_location="cpu"))
p = predict(m, g, torch.device("cpu"))
OWN70 = set(tx[np.argsort(-np.abs(y.astype(float) - p.astype(float)) / np.sqrt(2))[:70]])   # identity rule, this seed
if HL8: print(f"saved identity_top70_s{A_SEED} vs recomputed: {len(HL8 & OWN70)} of 70 shared")
else: HL8 = OWN70; print(f"seed {A_SEED}: no saved top-70 list, recomputed (identity rule); {len(HL8 & set(HARD))} of the 39 included")

# ---- per-protein sequence features of the challenging and well-predicted proteins
pc = pd.read_csv(R / "external/annotation/pctrangenetest_all.tsv", sep="\t", usecols=["0", "7", "8", "9", "10", "sequence"])
pc["t"] = pc["0"].astype(str).str.split(".").str[0]; pc = pc[pc.t.isin(set(HARD) | set(WELL))].drop_duplicates("t").set_index("t")


def cds(t):
    row = pc.loc[t]
    for c in ("7", "8", "9", "10"):
        mm = re.match(r"CDS:(\d+)-(\d+)", str(row[c]))
        if mm: return row["sequence"][int(mm.group(1)) - 1:int(mm.group(2))]
    return None


nt = []
for t in HARD + WELL:
    s = cds(t) if t in pc.index else None
    if s and len(s) >= 3:
        third = s[2::3]; n = len(third); nt.append({"tx": t, "group": "challenging" if t in HARD else "well", "GC3": 100 * (third.count("G") + third.count("C")) / n,
                                                     "AT3": 100 * (third.count("A") + third.count("T")) / n})
NT = pd.DataFrame(nt)
tr = pd.read_csv(R / "from_A_figcode_20261030/data/humangencode_v47_pc_translations.csv", usecols=["transcript_id", "sequence"])
tr["t"] = tr.transcript_id.str.split(".").str[0]; tr = tr[tr.t.isin(set(HARD) | set(WELL))].drop_duplicates("t")
AA = list("ACDEFGHIKLMNPQRSTVWY")
AAC = pd.DataFrame([{"tx": t, "group": "challenging" if t in HARD else "well", **{a: s.count(a) / len(s) for a in AA}} for t, s in zip(tr.t, tr.sequence)])
NT.to_csv(OUT.with_name("Fig4b_per_protein_GC3_AT3.csv"), index=False); AAC.to_csv(OUT.with_name("Fig4c_per_protein_amino_acids.csv"), index=False)

fig = plt.figure(figsize=(W / 72, H / 72))
ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W); ov.set_ylim(H, 0); ov.axis("off"); ov.set_zorder(10); ov.patch.set_alpha(0)


def ax_at(r):
    x0, y0, x1, y1 = r; a = fig.add_axes([x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H]); a.patch.set_alpha(0); return a


def txt(x, y_, s, **k):
    k.setdefault("va", "top"); k.setdefault("ha", "center"); k.setdefault("color", INK); ov.text(x, y_, s, **k)


def frame(a, lw=0.8):
    for s in a.spines.values():
        s.set_linewidth(lw); s.set_color(INK)


def sci(pv):
    pv = float(pv)   # float32 inputs give a float32 P; 1e-300 underflows to 0 there
    if not pv >= 1e-300: return r"$\mathit{P}$ < 1×10$^{-300}$"
    mm, e = f"{pv:.2e}".split("e"); return rf"$\mathit{{P}}$ = {float(mm):.2f}×10$^{{{int(e)}}}$"


stars = lambda pv: "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else "ns"
rows = []

# ---- a
sc, hx, hy = ax_at((24.9, 46.4, 127.7, 143.0)), ax_at((24.9, 12.3, 127.7, 40.7)), ax_at((133.7, 46.4, 164.0, 143.0))
r, pv = pearsonr(y.astype(float), p.astype(float)); hl = np.isin(tx, list(HL8))
sc.scatter(y, p, s=5, color=SCAT, alpha=0.75, linewidths=0, rasterized=True); sc.scatter(y[hl], p[hl], s=9, color=HARD_C, linewidths=0, rasterized=True)
k, b0 = np.polyfit(y, p, 1); xs = np.array([y.min(), y.max()]); sc.plot(xs, k * xs + b0, color=INK, lw=2.0)
lo, hi = min(y.min(), p.min()), max(y.max(), p.max()); pad = 0.04 * (hi - lo); sc.set_xlim(lo - pad, hi + pad); sc.set_ylim(lo - pad, hi + pad)
sc.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8)); sc.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=8)); sc.tick_params(labelsize=7, pad=1, length=2)
sc.text(0.05, 0.97, f"r = {r:.4f}", transform=sc.transAxes, va="top"); sc.text(0.05, 0.88, sci(pv), transform=sc.transAxes, va="top")
hx.hist(y, bins=40, color=HISTX, edgecolor="#8FA791", linewidth=0.3); hx.set_xlim(sc.get_xlim()); hx.set_xticks([])
hy.hist(p, bins=40, orientation="horizontal", color=HISTY, edgecolor="#86A6BA", linewidth=0.3); hy.set_ylim(sc.get_ylim()); hy.set_yticks([])
nice = lambda mx: max(c * 10 ** np.floor(np.log10(mx)) for c in (1, 2, 2.5, 5, 10) if c * 10 ** np.floor(np.log10(mx)) <= mx)
hx.set_yticks([0, nice(hx.get_ylim()[1])]); hy.set_xticks([0, nice(hy.get_xlim()[1])]); hx.tick_params(labelsize=7, pad=1); hy.tick_params(labelsize=7, pad=1)
for a in (sc, hx, hy): frame(a)
txt(78.7, 2.0, "Predicted vs Real Protein Abundance"); txt(78.7, 153.3, "Real Protein Abundance"); txt(5.0, 94.8, "Predicted Protein Abundance", rotation=90, va="center")
rows.append({"panel": "a", "n": len(y), "n_highlighted": int(hl.sum()), "highlighted": f"identity_top70_s{A_SEED}", "seed": A_SEED, "n_of_39_highlighted": int(len(HL8 & set(HARD))), "pearson_r": r, "P": pv})

# ---- b
bx = ax_at((188.6, 12.3, 369.8, 142.9))
for i, (feat, alt) in enumerate((("GC3", "less"), ("AT3", "greater"))):
    w, h = NT.loc[NT.group == "well", feat], NT.loc[NT.group == "challenging", feat]
    for j, (d, c) in enumerate(((w, C_WELL), (h, C_HARD))):
        bx.boxplot([d], positions=[i * 3 + 1 + j], widths=0.85, patch_artist=True, showfliers=False, boxprops=dict(facecolor=c, color=INK, linewidth=0.8),
                   medianprops=dict(color=INK, linewidth=0.8), whiskerprops=dict(color=INK, linewidth=0.8), capprops=dict(color=INK, linewidth=0.8))
    pv = ttest_ind(h, w, equal_var=False, alternative=alt).pvalue
    top = max(np.percentile(d, 75) + 1.5 * (np.percentile(d, 75) - np.percentile(d, 25)) for d in (w, h)); top = min(top, max(w.max(), h.max()))
    bx.plot([i * 3 + 1, i * 3 + 1, i * 3 + 2, i * 3 + 2], [top + 2, top + 5, top + 5, top + 2], color=INK, lw=0.8)
    bx.text(i * 3 + 1.5, top + 5.3, stars(pv), ha="center", va="bottom", color=RED if pv < 0.05 else INK, fontsize=7.2)
    rows.append({"panel": "b", "feature": feat, "n_challenging": len(h), "n_well": len(w), "mean_challenging": h.mean(), "mean_well": w.mean(),
                 "test": f"one-sided Welch, challenging {alt} than well-predicted", "P": pv})
bx.set_xticks([1.5, 4.5], ["GC3", "AT3"]); bx.set_xlim(0.2, 5.8); bx.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10])); frame(bx)
bx.set_ylim(bx.get_ylim()[0], bx.get_ylim()[1] * 1.04)
bx.scatter([], [], color=C_WELL, s=18, label="Well-predicted proteins"); bx.scatter([], [], color=C_HARD, s=18, label="Challenging-to-predict proteins")
bx.legend(loc="lower left", frameon=False, handletextpad=0.2, borderaxespad=0.3, fontsize=7)
txt(281.0, 2.0, "Codon-Position Nucleotide Composition"); txt(171.0, 72.3, "Nucleotide Proportion (%)", rotation=90, va="center")

# ---- c
cx = ax_at((26.6, 173.1, 371.0, 298.4)); cw, ch = AAC[AAC.group == "well"], AAC[AAC.group == "challenging"]; cst = []
for i, a in enumerate(AA):
    for j, (d, c) in enumerate(((cw[a], C_WELL), (ch[a], C_HARD))):
        cx.boxplot([d], positions=[i * 3 + 1 + j], widths=0.75, patch_artist=True, showfliers=False, boxprops=dict(facecolor=c, color=INK, linewidth=0.6),
                   medianprops=dict(color=INK, linewidth=0.6), whiskerprops=dict(color=INK, linewidth=0.6), capprops=dict(color=INK, linewidth=0.6))
    pv = ttest_ind(ch[a], cw[a], equal_var=False).pvalue; cst.append(pv)
    top = max(min(np.percentile(d, 75) + 1.5 * (np.percentile(d, 75) - np.percentile(d, 25)), d.max()) for d in (cw[a], ch[a]))
    cx.plot([i * 3 + 1, i * 3 + 2], [top + 0.006, top + 0.006], color=INK, lw=0.8)
    cx.text(i * 3 + 1.5, top + 0.007, stars(pv), ha="center", va="bottom", color=RED if pv < 0.05 else INK, fontsize=7)
    rows.append({"panel": "c", "amino_acid": a, "n_challenging": len(ch), "n_well": len(cw), "mean_challenging": ch[a].mean(), "mean_well": cw[a].mean(),
                 "test": "two-sided Welch", "P": pv})
cx.set_xticks([i * 3 + 1.5 for i in range(len(AA))], AA); cx.set_xlim(-0.2, len(AA) * 3 + 0.2)
for lab, pv in zip(cx.get_xticklabels(), cst): lab.set_color("#ed1c24" if pv < 0.05 else INK)
cx.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10])); frame(cx); cx.set_ylim(0, cx.get_ylim()[1] * 1.1)
cx.scatter([], [], color=C_WELL, s=18, label="Well-predicted proteins"); cx.scatter([], [], color=C_HARD, s=18, label="Challenging-to-predict proteins")
cx.legend(loc="upper right", frameon=False, handletextpad=0.2, borderaxespad=0.3, fontsize=7)
txt(199.6, 160.4, "Amino Acid Usage by Predictability"); txt(199.7, 309.0, "Amino Acid"); txt(5.0, 235.7, "Amino Acid Proportion", rotation=90, va="center")

# ---- d
go = pd.read_csv(RF / "d_stats.csv"); go["blk"] = go.source.map({"GO:BP": 0, "GO:MF": 1})
go = go.sort_values(["blk", "neglog10_padj"], ascending=[True, True]).reset_index(drop=True)   # BP block on top, each block ascending downwards
dx = ax_at((535.9, 12.5, 608.2, 298.1)); n = len(go); yy = n - 1 - np.arange(n)
dx.barh(yy, go.neglog10_padj, color=go.source.map({"GO:BP": GO_BP, "GO:MF": GO_MF}), height=0.75)
dx.set_yticks(yy, go.name); dx.set_ylim(-0.6, n - 0.4); dx.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, steps=[1, 2, 5, 10])); frame(dx)


def theme(s):
    if re.search(r"apoptotic", s): return "#848BB6"
    if s == "translation" or "biosynthetic process" in s: return "#8CA68B"
    if re.search(r"cytoskelet|filament|fiber|epidermis|cell adhesion|structural molecule", s): return "#518BB1"
    return INK


for lab, nm in zip(dx.get_yticklabels(), go.name): lab.set_color(theme(nm))
dx.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GO_BP, label="GO-BP"), plt.Rectangle((0, 0), 1, 1, color=GO_MF, label="GO-MF")], title="Source",
          loc="upper right", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, borderaxespad=0.2)
txt(514.2, 2.0, "GO Enrichment of Challenging-to-Predict Proteins"); txt(571.5, 307.0, r"-log$_{10}$ ($\mathit{P}_{adj}$)")
rows.append({"panel": "d", "n_terms": n, "source": str(RF / "d_stats.csv")})

# ---- e  published modules / genes / layout of Fig. 4e (riboseq_figure4.pdf), STRING v12 edges among them (combined score >= 400)
MODS = [("Cytoskeletal proteins", "#ECC8B4", (88.5, 379.1), 43.7, (89.5, 337.2)), ("Cytoskeletal proteins", "#B7C7B9", (182.9, 408.1), 52.6, (182.7, 366.3)),
        ("Ribosomal proteins", "#C1A9C0", (274.9, 382.2), 43.7, (276.9, 337.2)), ("Metabolic-related proteins", "#E7D9DB", (312.2, 442.4), 32.0, (310.3, 421.7)),
        ("Cellular stress and molecular chaperones", "#E7E2F1", (272.8, 478.4), 32.0, (273.1, 458.4)), ("Keratin-related proteins", "#8490AF", (88.4, 459.3), 49.4, (88.5, 417.6)),
        ("Nuclear proteins", "#B2CAD8", (156.8, 514.8), 52.9, (156.7, 554.4)), ("Dynamin-related proteins", "#CFEBEF", (258.3, 522.7), 32.0, (255.7, 501.8))]
NODE = {"SPTAN1": (77.3, 366.0, 0), "PLEC": (77.9, 395.1, 0), "FLNA": (112.6, 370.4, 0), "RACK1": (167.1, 391.6, 1), "METAP2": (201.6, 391.6, 1),
        "RSL1D1": (156.4, 423.3, 1), "EIF3CL": (212.3, 423.3, 1), "EEF1A1": (184.4, 442.9, 1), "RPS3": (267.4, 366.7, 2), "RPL18": (285.7, 391.7, 2),
        "ENO1": (311.7, 445.5, 3), "HSPA8": (273.0, 481.3, 4), "KRT2": (88.8, 440.4, 5), "KRT1": (88.8, 487.8, 5), "KRT8": (64.3, 464.1, 5),
        "KRT10": (113.2, 464.1, 5), "NSUN2": (156.5, 488.9, 6), "RBBP7": (133.4, 502.3, 6), "NCL": (180.3, 501.5, 6), "TMPO": (133.9, 528.4, 6),
        "IMMT": (180.7, 527.6, 6), "H4C15": (157.5, 541.0, 6), "DNM1L": (258.3, 525.4, 7)}
genes39 = set(pd.read_csv(RF / "Supplementary_Table_challenging39.csv").gene)
assert set(NODE) <= genes39, f"published 4e genes not in the 39: {sorted(set(NODE) - genes39)}"
E = pd.read_csv(RF / "e_string_edges.csv"); E = E[E.gene1.isin(NODE) & E.gene2.isin(NODE)]
for name, col, c, rr, lab in MODS:
    ov.add_patch(Circle(c, rr, color=col, alpha=0.55, lw=0, zorder=1)); txt(lab[0], lab[1], name, fontweight="bold", fontsize=7, va="top", zorder=4)
for r_ in E.itertuples():
    (x0_, y0_, _), (x1_, y1_, _) = NODE[r_.gene1], NODE[r_.gene2]
    ov.plot([x0_, x1_], [y0_ + 0.5, y1_ + 0.5], color="#8C8C8C", lw=0.4 + 1.4 * (r_.combined_score - 400) / 600, alpha=0.75, zorder=2)
for gname, (px, py, k) in NODE.items():
    col = MODS[k][1]; dark = tuple(0.8 * v for v in mpl.colors.to_rgb(col))
    ov.add_patch(Circle((px, py + 0.5), 7.0, facecolor=dark, edgecolor="white", lw=0.5, alpha=0.9, zorder=3)); txt(px, py + 0.5, gname, va="center", fontsize=6.6, zorder=5)
txt(183.8, 324.2, "Functional Modules in Challenging-to-Predict Proteins")
rows.append({"panel": "e", "n_nodes": len(NODE), "n_edges": len(E), "not_drawn": ", ".join(sorted(genes39 - set(NODE)))})

# ---- f
F_HALF = os.environ.get("F_HALF", "all")   # T18 (29 Nov, user): f on one half of the challenging proteins: all / under (pred < real) / over (pred > real)
fx = ax_at((433.6, 335.8, 608.3, 491.8)); hm = np.isin(tx, HARD); om = ~hm
if F_HALF == "under": hm = hm & (p < y)
elif F_HALF == "over": hm = hm & (p > y)
vals = [pearsonr(y[hm], p[hm])[0], pearsonr(y[om], p[om])[0], pearsonr(y[hm], x_ribo[hm])[0], pearsonr(y[om], x_ribo[om])[0]]
fx.scatter(range(4), vals, s=110, c=F_COL, linewidths=0, zorder=3); fx.set_xlim(-0.5, 3.5)
lo_, hi_ = min(vals + [0]), max(vals + [0]); fx.set_ylim(lo_ - 0.1 * (hi_ - lo_), hi_ + 0.1 * (hi_ - lo_)); fx.axhline(0, color="#B0B0B0", lw=0.5, ls="--", zorder=1)
fx.set_xticks(range(4), ["Challenging-to-predict\n(Predicted vs. Real)", "Other\n(Predicted vs. Real)", "Challenging-to-predict\n(Ribo-seq vs. Real)", "Other\n(Ribo-seq vs. Real)"],
              rotation=90, ha="center", va="top"); fx.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10])); frame(fx)
txt(407.7, 413.8, "Pearson Correlation", rotation=90, va="center")
for lab, v in zip(("challenging_pred", "other_pred", "challenging_ribo", "other_ribo"), vals):
    rows.append({"panel": "f", "group": lab, "pearson_r": v, "n": int(hm.sum()) if "challenging" in lab else int(om.sum()), "challenging_half": F_HALF})

for l, (lx, ly) in {"a": (2.1, -1.3), "b": (167.8, -1.3), "d": (383.8, -1.3), "c": (1.8, 157.2), "e": (2.1, 320.9), "f": (406.3, 320.9)}.items():
    txt(lx, ly + 1.8, l, ha="left", fontsize=11, fontweight="bold")
fig.savefig(OUT, format="pdf"); fig.savefig(OUT.with_suffix(".png"), dpi=200)
pd.DataFrame(rows).to_csv(OUT.with_name(OUT.stem + "_stats.csv"), index=False)
print(pd.DataFrame(rows).drop(columns=[c for c in ("source", "modules", "not_drawn") if c in pd.DataFrame(rows)]).to_string(index=False))
