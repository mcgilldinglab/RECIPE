# T18 copy (29 Nov, user: Figs 3-6 with seed 15): outputs in deliverables_round2/revised_figures_seed15/{Fig5, Fig5_user}; run with DRAW_SEED 15. Otherwise identical to fig5_user_panels_oldppi_orig_thr.py.
# T18 copy (9 Nov, user): Module C with the published pausing columns; drawn seeds = Fig. 2 seeds (human 12, mouse 7); outputs revised_figures_oldppi_orig/Fig5.
# T18 copy (8 Nov, user): thresholds new s > T_NEW = 0.97, deleted s < T_DEL = 0.2 (float32 rescoring, fig5_refine_thr_oldppi.py; results/ppi_pair_encoding_oldppi_refined_t0.97_d0.2), outputs revised_figures_oldppi/Fig5_t0.97_d0.2 and Fig5_user_oldppi_t0.97_d0.2. Earlier T18 copy (7 Nov, user): old unknown PPI (published multi-database network), Module C add encoder, 20 seeds, drawn seed 3 (= Figure 2 seed); inputs results/ppi_pair_encoding_oldppi/<enc>/<sp>/full; outputs revised_figures_oldppi/Fig5 and rebuttal_v6/figs/Fig5_user_oldppi. Otherwise unchanged.
"""Figure 5 on our PPI network (30 Oct, user): panels d/e computed as in the author's notebooks (2507代码整合figure5ppi.ipynb, human;
2501代码整合预测ppi出图ms.ipynb, mouse), on the Module C scores of the T12 runs (results/ppi_pair_encoding_20261030/<enc>/<species>/full).
Categories (unordered pairs, Methods thresholds): original = all input edges; new = non-input pairs with s > 0.99; deleted = input edges
with s < 0.5; random = uniformly drawn non-input pairs (fixed seed; 100,000 for co-expression, the first 20,000 of them for pathways).
d - % of pairs whose two genes share >= 1 pathway (all pairs in the denominator, as in the notebooks), gene sets of the notebooks
    (from_A_fig5_20261029/data/keggpathway通路基因; human KEGG / GO / Reactome / WikiPathways, mouse KEGG / GO / Reactome /
    WikiPathways / MSigDB hallmark); two-sided Fisher's exact test new vs random (shown) and new vs deleted (table).
e - co-expression = |Pearson r| of the two proteins across the six MS replicates (240917co_expression_network_matrix[ms].csv, from
    240913共表达网络.ipynb; zeros removed as in the notebook); two-sided Mann–Whitney U tests, Benjamini–Hochberg over the six pairwise
    comparisons, as in the notebook; P shown is the adjusted P, NA if >= 0.05.
a-c as fig5_enc_panels.py (adjacency of the 300 highest-degree proteins; area-proportional Venn, one-sided hypergeometric P).
Colours of the notebooks (original #C6D9C1, new #A9D2ED, deleted #D3A1CD, random #8B8DB9); Arial.
Usage: fig5_user_panels.py SPECIES ENCODER [DRAW_SEED (default 12)]"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib_venn import venn2  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
import scipy.sparse as sps  # noqa: E402
from scipy.cluster.hierarchy import leaves_list, linkage  # noqa: E402
from scipy.spatial.distance import pdist  # noqa: E402
from scipy.stats import fisher_exact, hypergeom, mannwhitneyu  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_reruns")
from common.recipe_bulk_core import DATA_DIR, SPECIES  # noqa: E402

SP, ENC = sys.argv[1], sys.argv[2]; DRAW = int(sys.argv[3]) if len(sys.argv) > 3 else 3; SEEDS = [0, 1, 8, 12, 48, 2, 3, 4, 5, 6, 7, 9, 10, 11, 13, 14, 15, 16, 17, 18]
ROOT = Path("/scratch/luyingsu/recipe"); BASE = ROOT / "revision/server_b"
IN = BASE / "results/ppi_pair_encoding_oldppi_orig" / ENC / SP / "full"
T_NEW, T_DEL = 0.97, 0.2; NEWDIR = BASE / f"results/ppi_pair_encoding_oldppi_orig_refined_t{T_NEW}_d{T_DEL}" / ENC / SP / "full"
GS = ROOT / "from_A_fig5_20261029/data/keggpathway通路基因"
OUT = BASE / "deliverables_round2/revised_figures_seed15/Fig5_user" / ENC; OUT.mkdir(parents=True, exist_ok=True)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "sans-serif"; mpl.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans"]
CAT = ("original", "new", "deleted", "random")
LAB = {"original": "Original PPI", "new": "New unique PPI", "deleted": "Deleted PPI", "random": "Random non-PPI"}
COL = {"original": "#C6D9C1", "new": "#A9D2ED", "deleted": "#D3A1CD", "random": "#8B8DB9"}
GREEN, BLUE = "#3B8C5A", "#3A6EA5"
GENESETS = ({"KEGG": "protein_to_pathway.csv", "GO": "go_protein_to_pathway.csv", "Reactome": "reactome_protein_to_pathway.csv",
             "Wiki": "wiki_protein_to_pathway.csv"} if SP == "human" else
            {"KEGG": "converted_msgene_symbolskegg.csv", "GO": "msgo_protein_to_pathway.csv", "Reactome": "msreactome_protein_to_pathway.csv",
             "Wiki": "mswikipathways_protein_to_pathway.csv", "MH": "msmh_protein_to_pathway.csv"})


def ptxt(p):
    if p == 0:
        return "$P$ < 1e-300"
    return "NA" if not p < 0.05 else (f"$P$ = {p:.3f}" if p >= 0.001 else f"$P$ = {p:.1e}")


# ---------------------------------------------------------------- nodes -> gene symbols (as the notebooks: transcript -> gene_name)
df = pd.read_csv(SPECIES[SP].merged_csv); n = len(df)
enst = df.transcript_id.astype(str).str.split(".").str[0]
mp = pd.read_csv(DATA_DIR / ("ENSP_GENE.csv" if SP == "human" else "msensp_enst_uniport.csv"))
sym = enst.map(mp.assign(t=mp.transcript_id.astype(str).str.split(".").str[0]).drop_duplicates("t").set_index("t").gene_name).to_numpy()
s2n = pd.DataFrame({"sym": sym, "node": np.arange(n)}).dropna()
ANNOT, ginfo = {}, {}
for db, f in (GENESETS.items() if GS.exists() else []):  # T18: gene sets only on Rorqual (until 11 Nov) -> panel d PENDING
    g = pd.read_csv(GS / f)
    g = g.rename(columns={"Pathway": "PathwayID"})[["Protein", "PathwayID"]].dropna().drop_duplicates()
    t = g.merge(s2n, left_on="Protein", right_on="sym")[["node", "PathwayID"]].drop_duplicates()
    codes, _ = pd.factorize(t.PathwayID)
    ANNOT[db] = sps.csr_matrix((np.ones(len(t), np.int8), (t.node.to_numpy(), codes)), shape=(n, codes.max() + 1))
    ginfo[db] = {"file": f, "n_sets": int(codes.max() + 1), "n_nodes_annotated": int((ANNOT[db].getnnz(1) > 0).sum())}
print(SP, "nodes", n, ginfo, flush=True)
CM = pd.read_csv(ROOT / "from_A_rebuttal_final/my_project/data" /
                 ("240917co_expression_network_matrix.csv" if SP == "human" else "240917co_expression_network_matrixms.csv"),
                 header=None, dtype=np.float32, engine="c").to_numpy()
assert CM.shape == (n, n), CM.shape


def same_pathway(A, p):  # share >= 1 set; pairs with an unannotated gene count as not shared (denominator = all pairs)
    out = np.zeros(len(p), bool)
    for k in range(0, len(p), 200_000):
        c = p[k:k + 200_000]; out[k:k + 200_000] = A[c[:, 0]].multiply(A[c[:, 1]]).getnnz(1) > 0
    return out


def coexp(p):
    v = CM[p[:, 0], p[:, 1]].astype(float)
    return v[v != 0]


# ---------------------------------------------------------------- categories per seed
E = None; S = {}; NEW = {}
for s in SEEDS:
    e = np.load(IN / f"seed{s}_input_edges.npy"); E = e if E is None else E
    assert np.array_equal(E, e) and (E[:, 0] < E[:, 1]).all()
    S[s] = np.load(IN / f"seed{s}_input_edge_scores.npy"); NEW[s] = pd.read_csv(NEWDIR / f"seed{s}_new_pairs.csv")[["i", "j"]].to_numpy()
codes_E = np.sort(E[:, 0].astype(np.int64) * n + E[:, 1])
rng = np.random.default_rng(42); RND = np.empty((0, 2), np.int64)
while len(RND) < 100_000:
    c = np.sort(rng.integers(0, n, (200_000, 2)), 1); code = c[:, 0] * n + c[:, 1]
    pos = np.minimum(np.searchsorted(codes_E, code), len(codes_E) - 1)
    RND = np.unique(np.vstack([RND, c[(c[:, 0] != c[:, 1]) & (codes_E[pos] != code)]]), axis=0)
RND = RND[rng.permutation(len(RND))[:100_000]]
SAME_ORIG = {db: same_pathway(A, E) for db, A in ANNOT.items()}; CE_ORIG = coexp(E)
SAME_RND = {db: same_pathway(A, RND[:20_000]) for db, A in ANNOT.items()}; CE_RND = coexp(RND)

rows, draw = [], None
N_ALL = n * (n - 1) // 2
for s in SEEDS:
    dele = S[s] < T_DEL; new = NEW[s]
    row = {"species": SP, "encoder": ENC, "seed": s, "n_original": len(E), "n_retained": int((~dele).sum()), "n_deleted": int(dele.sum()),
           "n_new": len(new), "P_venn_hypergeom": hypergeom.sf(int((~dele).sum()) - 1, N_ALL, len(E), int((~dele).sum()) + len(new))}
    same = {}
    for db, A in ANNOT.items():
        same[db] = {"original": SAME_ORIG[db], "new": same_pathway(A, new), "deleted": SAME_ORIG[db][dele], "random": SAME_RND[db]}
        for c in CAT:
            row[f"{db}_{c}_pct"] = 100 * same[db][c].mean()
        for a, b in (("new", "random"), ("new", "deleted")):
            x, y = same[db][a], same[db][b]
            row[f"{db}_P_fisher_{a}_vs_{b}"] = fisher_exact([[x.sum(), len(x) - x.sum()], [y.sum(), len(y) - y.sum()]])[1]
    ce = {"original": CE_ORIG, "new": coexp(new), "deleted": coexp(E[dele]), "random": CE_RND}
    pairs = [("original", "new"), ("original", "deleted"), ("original", "random"), ("new", "deleted"), ("new", "random"), ("deleted", "random")]
    p = [mannwhitneyu(ce[a], ce[b]).pvalue for a, b in pairs]; q = multipletests(p, method="fdr_bh")[1]
    for (a, b), pv, qv in zip(pairs, p, q):
        row[f"coexp_P_mwu_{a}_vs_{b}"] = pv; row[f"coexp_q_bh_{a}_vs_{b}"] = qv
    for c in CAT:
        row[f"coexp_{c}_median"] = float(np.median(ce[c])); row[f"coexp_{c}_mean"] = float(ce[c].mean())
    rows.append(row); print(s, {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    if s == DRAW:
        draw = (dele, new, same, ce, row)
T = pd.DataFrame(rows); T.to_csv(OUT / f"Fig5_{SP}_{ENC}_user_per_seed.csv", index=False)

# ---------------------------------------------------------------- figure (seed DRAW)
dele, new, same, ce, row = draw
deg = np.bincount(E.ravel(), minlength=n); top = np.argsort(-deg, kind="stable")[:300]; pos = {v: k for k, v in enumerate(top)}


def adj(pairs):
    M = np.zeros((300, 300), bool); m = np.isin(pairs[:, 0], top) & np.isin(pairs[:, 1], top)
    for i, j in pairs[m]:
        M[pos[i], pos[j]] = M[pos[j], pos[i]] = True
    return M


A0, A1 = adj(E), adj(np.vstack([E[~dele], new]))
order = leaves_list(linkage(np.nan_to_num(pdist(A0, "jaccard"), nan=1.0), method="average")) if A0.any() else np.arange(300)
letters = "abcde" if SP == "human" else "fghij"; title = {"human": "Human HEK293T", "mouse": "Mouse C18-4"}[SP]
fig = plt.figure(figsize=(21, 4.4)); gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1.05, 1.7, 1.25], wspace=0.35)
for k, (M, col, name) in enumerate(((A0, "#3F8C7F", "Original network"), (A1, "#4EAFE5", "Refined network"))):  # colours of 2501代码整合预测ppi出图ms.ipynb c4/c10
    ax = fig.add_subplot(gs[k]); ax.imshow(M[np.ix_(order, order)], cmap=ListedColormap(["white", col]), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{name}\n(300 highest-degree proteins)", fontsize=10)
    ax.text(-0.08, 1.12, letters[k], transform=ax.transAxes, fontsize=14, fontweight="bold")
ax = fig.add_subplot(gs[2])
v = venn2(subsets=(row["n_deleted"], row["n_new"], row["n_retained"]), set_labels=("Original", "Refined"), set_colors=(GREEN, BLUE), alpha=0.45, ax=ax)
for lab_id, val in (("10", row["n_deleted"]), ("01", row["n_new"]), ("11", row["n_retained"])):
    if v.get_label_by_id(lab_id) is not None:
        v.get_label_by_id(lab_id).set_text(f"{val:,}"); v.get_label_by_id(lab_id).set_fontsize(9)
ax.set_title(f"Hypergeometric {ptxt(row['P_venn_hypergeom'])}", fontsize=10)
ax.text(-0.08, 1.12, letters[2], transform=ax.transAxes, fontsize=14, fontweight="bold")
ax = fig.add_subplot(gs[3]); dbs = list(ANNOT); w = 0.2; x = np.arange(len(dbs))
if not dbs:
    ax.text(0.5, 0.5, "PENDING: gene sets of the notebooks\n(from_A_fig5_20261029, on Rorqual)", ha="center", va="center", transform=ax.transAxes, color="red")
for k, c in enumerate(CAT):
    ax.bar(x + (k - 1.5) * w, [row[f"{db}_{c}_pct"] for db in dbs], w * 0.92, color=COL[c], edgecolor="black", lw=0.5, label=LAB[c])
for g, db in enumerate(dbs):
    ymax = max(row[f"{db}_{c}_pct"] for c in CAT)
    ax.text(g, ymax + 1.5, f"new vs random\n{ptxt(row[f'{db}_P_fisher_new_vs_random'])}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(x, dbs); ax.set_ylabel("Pairs in the same pathway (%)"); ax.set_ylim(0, max([row[f"{db}_{c}_pct"] for db in dbs for c in CAT] or [0]) * 1.3 + 4)
if dbs: ax.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2); ax.spines[["top", "right"]].set_visible(False)
ax.text(-0.12, 1.12, letters[3], transform=ax.transAxes, fontsize=14, fontweight="bold")
ax = fig.add_subplot(gs[4])
bp = ax.boxplot([ce[c] for c in CAT], widths=0.6, patch_artist=True, showfliers=False, medianprops=dict(color="black"))
for patch, c in zip(bp["boxes"], CAT):
    patch.set_facecolor(COL[c])
ax.set_xticks(range(1, 5), [LAB[c].replace(" ", "\n", 1) for c in CAT], fontsize=8.5); ax.set_ylabel("Co-expression (|Pearson r|, MS)")
y0 = 1.02
for k, (a, b) in enumerate((("original", "new"), ("original", "deleted"), ("new", "deleted"), ("new", "random"))):
    ia, ib = CAT.index(a) + 1, CAT.index(b) + 1; y = y0 + k * 0.075
    ax.plot([ia, ia, ib, ib], [y, y + 0.02, y + 0.02, y], color="black", lw=0.8)
    ax.text((ia + ib) / 2, y + 0.022, ptxt(row[f"coexp_q_bh_{a}_vs_{b}"]), ha="center", va="bottom", fontsize=7.5)
ax.set_ylim(0, 1.35); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.spines[["top", "right"]].set_visible(False)
ax.text(-0.15, 1.12, letters[4], transform=ax.transAxes, fontsize=14, fontweight="bold")
fig.suptitle(f"{title}, Module C on our PPI network (seed {DRAW}; new s > {T_NEW}, deleted s < {T_DEL})", x=0.02, ha="left", fontsize=12, y=1.08)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"Fig5_{SP}_{ENC}_user.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
# one PDF per panel (cropped from the same figure, so that the panels are identical to the combined figure)
PAN = BASE / "deliverables_round2/revised_figures_seed15/Fig5"; PAN.mkdir(parents=True, exist_ok=True)
rend = fig.canvas.get_renderer()
for ax_, l_ in zip(fig.axes[:5], letters):
    bb = ax_.get_tightbbox(rend).transformed(fig.dpi_scale_trans.inverted()).padded(0.08)
    fig.savefig(PAN / f"Fig5{l_}.pdf", bbox_inches=bb)
# a/b (f/g) as in 2501代码整合预测ppi出图ms.ipynb c4 (original, white -> #3f8c7f) and c10 (refined, white -> #4eafe5): the full
# protein x protein matrix in node order, "Interaction Strength" colour bar, Protein ID axes, figsize (5, 4) (user 31 Oct); these
# replace the cropped 300-protein panels. Refined network = retained input edges (s >= T_DEL) + new interactions (s > T_NEW).
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
cell = {"human": "HEK293T cells", "mouse": "C18 cells"}[SP]
for l_, pairs, col, name in ((letters[0], E, "#3f8c7f", "Original PPIs"), (letters[1], np.vstack([E[~dele], new]), "#4eafe5", "Refined PPIs")):
    M = np.zeros((n, n), np.uint8); M[pairs[:, 0], pairs[:, 1]] = 1; M[pairs[:, 1], pairs[:, 0]] = 1
    f2 = plt.figure(figsize=(5, 4))
    plt.imshow(M, cmap=LinearSegmentedColormap.from_list("ppi_cmap", ["#ffffff", col]), interpolation="nearest", vmin=0, vmax=1)
    plt.colorbar(label="Interaction Strength"); plt.title(f"{name} ({cell})", fontsize=14)
    plt.xlabel("Protein ID"); plt.ylabel("Protein ID")
    f2.savefig(PAN / f"Fig5{l_}.pdf", format="pdf", bbox_inches="tight"); plt.close(f2); del M
pd.Series(ginfo).to_json(OUT / f"Fig5_{SP}_{ENC}_user_genesets.json")
print("->", OUT / f"Fig5_{SP}_{ENC}_user.png")
