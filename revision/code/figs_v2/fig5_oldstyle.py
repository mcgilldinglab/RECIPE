"""T18 (29 Nov, user): Figure 5 (Module C, refined PPI networks) redrawn in the style and size of the original figure
(deliverables_round2/figures/oldfigure/riboseq_figure5new2.pdf, 612 x 674.7 pt) with the revised results; only the results change.
Same approach as fig2_oldstyle.py / fig3_oldstyle.py (one matplotlib canvas, every axes at the page coordinates of the original, 7 pt Arial /
Liberation Sans, 11 pt bold letters); geometry, colours and label positions measured from the original PDF.
Data (unchanged from fig5_user_panels_oldppi_orig_thr*.py): Module C add encoder, published pausing columns (ppi_pair_encoding_oldppi_orig),
refined network of seed DRAW_SEED = retained input edges (score >= 0.2) + new interactions (score > 0.97, refined dir t0.97_d0.2);
categories (unordered pairs): original = input edges, refined-only = new, deleted = input edges with score < 0.2, random non-PPI = 100,000
uniform non-input pairs (rng 42; the first 20,000 for the pathway panel), as in the notebooks.
- a/b/f/g protein x protein adjacency of the original / refined network, colours of 2501代码整合预测ppi出图ms.ipynb c4 / c10; drawn on
      the same evenly spaced proteins for rows and columns (one pixel each), so the displayed matrix is symmetric (user 29 Nov).
- c/h Venn (original-only = deleted, shared = retained, refined-only = new), area-proportional (circle areas = network sizes, lens
      area = shared; user 29 Nov), colours of the original, crescent labels outside with leader lines; one-sided hypergeometric P of the overlap (universe = all unordered pairs).
- d/i % of pairs whose two genes share >= 1 gene set, GO and Reactome (as the published panel and the Results; all four/five databases
      of the notebooks in the stats file with two-sided Fisher P), gene sets from_A_fig5_20261029/data/keggpathway通路基因.
- e/j |Pearson r| co-expression (240917co_expression_network_matrix[ms].csv, zeros removed); box plot of the values in [0.4, 0.9], one-sided
      Welch t-tests refined-only > original / deleted / random on all values, Benjamini-Hochberg over the three, stars as the notebook
      (2507代码整合figure5ppi.ipynb c16: **** q < 1e-4, *** < 1e-3, ** < 0.01, * < 0.05, ns).
Usage: fig5_oldstyle.py OUT_PDF DRAW_SEED"""
import sys
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
import scipy.sparse as sps  # noqa: E402
from scipy.stats import fisher_exact, hypergeom, ttest_ind  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

sys.path.insert(0, "/scratch/luyingsu/recipe/revision/server_b/code/v2_reruns")
from common.recipe_bulk_core import DATA_DIR, SPECIES  # noqa: E402

OUT, DRAW = Path(sys.argv[1]), int(sys.argv[2]); OUT.parent.mkdir(parents=True, exist_ok=True)
ROOT = Path("/scratch/luyingsu/recipe"); BASE = ROOT / "revision/server_b"
T_NEW, T_DEL = 0.97, 0.2
GS = ROOT / "from_A_fig5_20261029/data/keggpathway通路基因"; assert GS.exists(), GS
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 7,
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                     "mathtext.bf": "Liberation Sans:bold", "axes.linewidth": 0.8, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5})
W, H = 612.0, 674.693
INK, FRAME = "#231f20", "#010202"
CAT = ("original", "new", "deleted", "random")
LAB = {"original": "Original PPI", "new": "Refined-only PPI", "deleted": "Deleted PPI", "random": "Random Non-PPI"}
BAR = {"original": "#bacfba", "new": "#99c7e1", "deleted": "#c498c6", "random": "#8388b1"}          # vector fills of the original d/i
BOX = {"original": "#bcccbe", "new": "#a2c5d8", "deleted": "#c19dbe", "random": "#898dad"}          # vector fills of the original e/j
BOX_EDGE, STAR = "#7d7e81", "#ec1c24"
V_LEFT, V_RIGHT, V_OVER, T_ORIG, T_REF = "#bdcdbf", "#a2c6d9", "#e7cdbc", "#458144", "#377ca2"
CM_ORIG = LinearSegmentedColormap.from_list("orig", ["#ffffff", "#3f8c7f"]); CM_REF = LinearSegmentedColormap.from_list("ref", ["#ffffff", "#4eafe5"])
GENESETS = {"human": {"KEGG": "protein_to_pathway.csv", "GO": "go_protein_to_pathway.csv", "Reactome": "reactome_protein_to_pathway.csv",
                      "Wiki": "wiki_protein_to_pathway.csv"},
            "mouse": {"KEGG": "converted_msgene_symbolskegg.csv", "GO": "msgo_protein_to_pathway.csv", "Reactome": "msreactome_protein_to_pathway.csv",
                      "Wiki": "mswikipathways_protein_to_pathway.csv", "MH": "msmh_protein_to_pathway.csv"}}
SHOWN_DB = ("GO", "Reactome")
# geometry of the original Fig. 5 (page pt, origin top left); dy = offset of the mouse row
G = {"human": dict(cell="HEK293T cells", cell2="HEK293T Cells", dy=0.0,
                   mat=[(28.5, 20.0, 159.1, 150.6), (28.4, 189.5, 159.5, 320.6)], cb=[(166.5, 20.2, 173.0, 150.6), (166.9, 189.8, 173.4, 320.7)],
                   mt=[3.0, 171.8], mxl=[159.1, 329.1], vc=(304.35, 82.2), vd=56.7, vR=59.6, vlab=75.4, vcnt=88.3, vx=(247.3, 302.3, 361.1),
                   vset=(272.95, 342.2, 153.0), vt=(306.0, 2.8), vp=(356.1, 16.5),
                   bar=(226.9, 189.2, 388.5, 320.8), bt=(306.6, 169.9), byl=(208.1, 252.0), leg=(308.2, 193.0),
                   box=(455.8, 19.5, 606.5, 320.8), et=(521.7, 3.0), letters="abcde"),
     "mouse": dict(cell="C18 cells", cell2="C18 Cells", dy=0.0,
                   mat=[(28.3, 352.5, 158.9, 483.0), (28.8, 522.2, 159.4, 652.8)], cb=[(165.7, 353.0, 172.2, 483.4), (166.5, 521.8, 173.0, 652.7)],
                   mt=[340.0, 505.1], mxl=[492.0, 663.9], vc=(300.55, 416.9), vd=56.15, vR=56.2, vlab=410.5, vcnt=425.7, vx=(244.95, 303.2, 356.75),
                   vset=(270.8, 338.95, 482.4), vt=(300.45, 340.0), vp=(355.5, 356.5),
                   bar=(226.8, 522.4, 388.5, 652.8), bt=(309.45, 502.1), byl=(208.1, 584.4), leg=(308.0, 525.6),
                   box=(455.7, 352.5, 606.4, 652.8), et=(521.75, 340.0), letters="fghij")}
LETTERS = {"a": (2.2, -0.3), "b": (0.5, 168.5), "c": (205.6, -0.3), "d": (205.3, 166.9), "e": (406.8, -0.3),
           "f": (3.2, 336.7), "g": (1.9, 501.8), "h": (205.3, 336.7), "i": (207.0, 501.3), "j": (407.7, 336.7)}

fig = plt.figure(figsize=(W / 72, H / 72))
ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W); ov.set_ylim(H, 0); ov.axis("off"); ov.set_zorder(10); ov.patch.set_alpha(0)


def ax_at(r):
    x0, y0, x1, y1 = r; a = fig.add_axes([x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H]); a.patch.set_alpha(0); return a


def txt(x, y, s, **k):
    k.setdefault("va", "top"); k.setdefault("ha", "center"); k.setdefault("color", INK); ov.text(x, y, s, **k)


def sci(p, op="="):
    if p < 1e-300:
        return r"$\mathit{P}$ < 1×10$^{-300}$"
    m, e = f"{p:.2e}".split("e")
    return rf"$\mathit{{P}}$ {op} {float(m):.2f}×10$^{{{int(e)}}}$"


def stars(q):
    return "****" if q < 1e-4 else "***" if q < 1e-3 else "**" if q < 0.01 else "*" if q < 0.05 else "ns"


def frame(a, col=INK, lw=0.8):
    for s in a.spines.values():
        s.set_linewidth(lw); s.set_color(col)


def species_data(SP):
    IN = BASE / "results/ppi_pair_encoding_oldppi_orig/add" / SP / "full"
    NEWDIR = BASE / f"results/ppi_pair_encoding_oldppi_orig_refined_t{T_NEW}_d{T_DEL}/add" / SP / "full"
    df = pd.read_csv(SPECIES[SP].merged_csv); n = len(df)
    enst = df.transcript_id.astype(str).str.split(".").str[0]
    mp = pd.read_csv(DATA_DIR / ("ENSP_GENE.csv" if SP == "human" else "msensp_enst_uniport.csv"))
    sym = enst.map(mp.assign(t=mp.transcript_id.astype(str).str.split(".").str[0]).drop_duplicates("t").set_index("t").gene_name).to_numpy()
    s2n = pd.DataFrame({"sym": sym, "node": np.arange(n)}).dropna()
    ANNOT = {}
    for db, f in GENESETS[SP].items():
        g = pd.read_csv(GS / f).rename(columns={"Pathway": "PathwayID"})[["Protein", "PathwayID"]].dropna().drop_duplicates()
        t = g.merge(s2n, left_on="Protein", right_on="sym")[["node", "PathwayID"]].drop_duplicates()
        codes, _ = pd.factorize(t.PathwayID)
        ANNOT[db] = sps.csr_matrix((np.ones(len(t), np.int8), (t.node.to_numpy(), codes)), shape=(n, codes.max() + 1))
    CM = pd.read_csv(ROOT / "from_A_rebuttal_final/my_project/data" /
                     ("240917co_expression_network_matrix.csv" if SP == "human" else "240917co_expression_network_matrixms.csv"),
                     header=None, dtype=np.float32, engine="c").to_numpy()
    assert CM.shape == (n, n), CM.shape

    def same_pathway(A, p):
        out = np.zeros(len(p), bool)
        for k in range(0, len(p), 200_000):
            c = p[k:k + 200_000]; out[k:k + 200_000] = A[c[:, 0]].multiply(A[c[:, 1]]).getnnz(1) > 0
        return out

    def coexp(p):
        v = CM[p[:, 0], p[:, 1]].astype(float); return v[v != 0]

    E = np.load(IN / f"seed{DRAW}_input_edges.npy"); assert (E[:, 0] < E[:, 1]).all()
    S = np.load(IN / f"seed{DRAW}_input_edge_scores.npy"); new = pd.read_csv(NEWDIR / f"seed{DRAW}_new_pairs.csv")[["i", "j"]].to_numpy()
    dele = S < T_DEL
    codes_E = np.sort(E[:, 0].astype(np.int64) * n + E[:, 1])
    rng = np.random.default_rng(42); RND = np.empty((0, 2), np.int64)          # identical draw to fig5_user_panels_oldppi_orig_thr*.py
    while len(RND) < 100_000:
        c = np.sort(rng.integers(0, n, (200_000, 2)), 1); code = c[:, 0] * n + c[:, 1]
        pos = np.minimum(np.searchsorted(codes_E, code), len(codes_E) - 1)
        RND = np.unique(np.vstack([RND, c[(c[:, 0] != c[:, 1]) & (codes_E[pos] != code)]]), axis=0)
    RND = RND[rng.permutation(len(RND))[:100_000]]
    pairs = {"original": E, "new": new, "deleted": E[dele], "random": RND}
    st = {"species": SP, "seed": DRAW, "n_nodes": n, "n_original": len(E), "n_shared_retained": int((~dele).sum()), "n_original_only_deleted": int(dele.sum()),
          "n_refined_only_new": len(new)}
    N_ALL = n * (n - 1) // 2; K = len(E); M_ = int((~dele).sum()) + len(new)
    st["venn_hypergeom_P_one_sided"] = hypergeom.sf(int((~dele).sum()) - 1, N_ALL, K, M_)
    pct = {}
    for db, A in ANNOT.items():
        sm = {c: same_pathway(A, pairs[c] if c != "random" else RND[:20_000]) for c in CAT}
        for c in CAT:
            pct[(db, c)] = 100 * sm[c].mean(); st[f"{db}_{c}_pct"] = pct[(db, c)]
        for a, b in (("new", "random"), ("new", "deleted"), ("new", "original")):
            x, y = sm[a], sm[b]; st[f"{db}_P_fisher_two_sided_{a}_vs_{b}"] = fisher_exact([[x.sum(), len(x) - x.sum()], [y.sum(), len(y) - y.sum()]])[1]
    ce = {c: coexp(pairs[c]) for c in CAT}
    comps = [("new", "original"), ("new", "deleted"), ("new", "random")]
    p = [ttest_ind(ce[a], ce[b], equal_var=False, alternative="greater").pvalue for a, b in comps]; q = multipletests(p, method="fdr_bh")[1]
    for (a, b), pv, qv in zip(comps, p, q):
        st[f"coexp_welch_one_sided_P_{a}_gt_{b}"] = pv; st[f"coexp_bh_q_{a}_gt_{b}"] = qv; st[f"coexp_stars_{a}_vs_{b}"] = stars(qv)
    for c in CAT:
        st[f"coexp_{c}_n"] = len(ce[c]); st[f"coexp_{c}_mean"] = ce[c].mean(); st[f"coexp_{c}_median"] = np.median(ce[c])
        st[f"coexp_{c}_n_in_0.4_0.9"] = int(((ce[c] >= 0.4) & (ce[c] <= 0.9)).sum())
    M0 = np.zeros((n, n), np.uint8); M0[E[:, 0], E[:, 1]] = 1; M0[E[:, 1], E[:, 0]] = 1
    R = np.vstack([E[~dele], new]); M1 = np.zeros((n, n), np.uint8); M1[R[:, 0], R[:, 1]] = 1; M1[R[:, 1], R[:, 0]] = 1
    print(SP, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()}, flush=True)
    return dict(n=n, M0=M0, M1=M1, ce=ce, pct=pct, q=dict(zip(comps, q)), st=st)


rows = []
for SP in ("human", "mouse"):
    g = G[SP]; D = species_data(SP); L = g["letters"]; rows.append(D["st"]); n = D["n"]
    # ---- a/b (f/g): adjacency matrices
    for k, (M, cmap, name) in enumerate(((D["M0"], CM_ORIG, "Original PPIs"), (D["M1"], CM_REF, "Refined PPIs"))):
        x0, y0, x1, y1 = g["mat"][k]; a = ax_at(g["mat"][k])
        # symmetric display (user 29 Nov): the ~7,100 x 7,100 matrix is shown on ~310 px; matplotlib's own resampling kept different rows and
        # columns (mirror pairs rarely both shown). The same evenly spaced proteins are used for rows and columns, embedded without resampling.
        B = int(round((x1 - x0) * 171 / 72)); idx = np.round(np.linspace(0, n - 1, B)).astype(int); Ms = M[np.ix_(idx, idx)]
        assert (Ms == Ms.T).all()
        im = a.imshow(Ms, cmap=cmap, interpolation="none", vmin=0, vmax=1, aspect="auto", extent=(-0.5, n - 0.5, n - 0.5, -0.5))
        a.set_xticks([0, 2000, 4000, 6000]); a.set_yticks(range(0, n, 1000)); a.tick_params(labelsize=7, width=0.8); a.tick_params(axis="x", length=1.0, pad=0.3); a.tick_params(axis="y", length=1.5, pad=1.2)
        frame(a, FRAME); del M
        txt((x0 + x1) / 2, g["mt"][k], f"{name} ({g['cell']})")
        txt((x0 + x1) / 2, g["mxl"][k], "Protein ID")
        txt(4.7, (y0 + y1) / 2, "Protein ID", rotation=90, va="center")
        c = ax_at(g["cb"][k]); cb = fig.colorbar(im, cax=c); cb.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); cb.ax.tick_params(labelsize=7, length=2.5, width=0.8, pad=1.5)
        cb.outline.set_linewidth(0.8); cb.outline.set_edgecolor(FRAME)
        txt(192.8, (g["cb"][k][1] + g["cb"][k][3]) / 2, "Interaction Strength", rotation=90, va="center")
    D["M0"] = D["M1"] = None
    # ---- c (h): Venn, area-proportional (user 29 Nov): circle areas = network sizes, lens area = shared pairs; the thin original-only /
    #      refined-only crescents are labelled outside with leader lines
    st = D["st"]; s_orig = st["n_original"]; s_ref = st["n_shared_retained"] + st["n_refined_only_new"]; s_sh = st["n_shared_retained"]
    RMAX = 40.0; rL, rR = RMAX * np.sqrt(s_orig / max(s_orig, s_ref)), RMAX * np.sqrt(s_ref / max(s_orig, s_ref))
    lens_target = np.pi * RMAX ** 2 * s_sh / max(s_orig, s_ref)

    def lens(d, r1=rL, r2=rR):
        if d >= r1 + r2: return 0.0
        if d <= abs(r1 - r2): return np.pi * min(r1, r2) ** 2
        a1 = np.arccos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1)); a2 = np.arccos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
        return r1 * r1 * a1 + r2 * r2 * a2 - 0.5 * np.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
    lo, hi = abs(rL - rR), rL + rR
    for _ in range(200):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if lens(mid) > lens_target else (lo, mid)
    dd = (lo + hi) / 2; st["venn_center_distance_pt"] = dd; st["venn_rel_area_error"] = abs(lens(dd) - lens_target) / lens_target
    cx, cy = 304.0, g["vc"][1] - 2.0                                                   # panel centre (both species)
    xl, xr = cx - (dd + rR + rL) / 2 + rL, cx + (dd + rR + rL) / 2 - rR                 # union centred on the panel
    left = Circle((xl, cy), rL, transform=ov.transData, facecolor=V_LEFT, edgecolor="none", zorder=1); ov.add_patch(left)
    ov.add_patch(Circle((xr, cy), rR, transform=ov.transData, facecolor=V_RIGHT, edgecolor="none", zorder=1))
    over = Circle((xr, cy), rR, transform=ov.transData, facecolor=V_OVER, edgecolor="none", zorder=2); ov.add_patch(over); over.set_clip_path(left)
    txt((xl + xr) / 2, cy - 4.6, "Shared PPI", va="center"); txt((xl + xr) / 2, cy + 4.6, f"{s_sh}", va="center")
    for side, lab, cnt in (("L", "Original-only PPI", st["n_original_only_deleted"]), ("R", "Refined-only PPI", st["n_refined_only_new"])):
        if side == "L":
            edge = ((xl - rL) + (xr - rR)) / 2; tx_ = xl - rL - 4.5; ha = "right"; x2 = tx_ + 1.5
        else:
            edge = ((xl + rL) + (xr + rR)) / 2; tx_ = xr + rR + 4.5; ha = "left"; x2 = tx_ - 1.5
        txt(tx_, cy - 4.6, lab, ha=ha, va="center"); txt(tx_, cy + 4.6, f"{cnt}", ha=ha, va="center")
        ov.plot([x2, edge], [cy, cy], color=INK, lw=0.5, zorder=3)
    ybot = cy + max(rL, rR) + 6                                                     # set names under the (nearly coincident) circles
    txt(cx - 4, ybot, "Original PPI", color=T_ORIG, ha="right"); txt(cx + 4, ybot, "Refined PPI", color=T_REF, ha="left")
    txt(g["vt"][0], g["vt"][1], "Overlap of Original and Refined PPIs"); txt(g["vt"][0], g["vt"][1] + 8.4, f"({g['cell']})")
    txt(g["vp"][0], g["vp"][1], sci(st["venn_hypergeom_P_one_sided"]), ha="left")
    # ---- d (i): pathway co-annotation, GO and Reactome
    x0, y0, x1, y1 = g["bar"]; a = ax_at(g["bar"]); w = 0.2
    for k, c in enumerate(CAT):
        a.bar(np.arange(len(SHOWN_DB)) + (k - 1.5) * w, [D["pct"][(db, c)] for db in SHOWN_DB], w, color=BAR[c], linewidth=0)
    a.set_xlim(-0.49, 1.49); top = max(D["pct"][(db, c)] for db in SHOWN_DB for c in CAT); a.set_ylim(0, top * 1.09)
    a.set_xticks(range(len(SHOWN_DB)), SHOWN_DB); a.yaxis.set_major_locator(mpl.ticker.MultipleLocator(10))
    a.tick_params(labelsize=7, length=1.8, width=0.5, pad=1.5); frame(a)
    for k, c in enumerate(CAT):
        lx, ly = g["leg"]; ov.add_patch(Rectangle((lx, ly + 11.07 * k), 15.1, 5.3, facecolor=BAR[c], edgecolor="none"))
        txt(lx + 20.2, ly + 11.07 * k + 2.65, LAB[c], ha="left", va="center")
    txt(g["bt"][0], g["bt"][1], "Functional Consistency Across PPI Categories"); txt(g["bt"][0], g["bt"][1] + 8.4, f"({g['cell']})")
    txt(g["byl"][0], g["byl"][1], "Percentage (%)", rotation=90, va="center")
    # ---- e (j): co-expression, horizontal box plots of the values in [0.4, 0.9], one-sided Welch refined-only > others (BH), stars
    bx0, by0, bx1, by1 = g["box"]; a = ax_at(g["box"])
    vals = [D["ce"][c][(D["ce"][c] >= 0.4) & (D["ce"][c] <= 0.9)] for c in CAT]
    unit = 73.35 * (by1 - by0) / 301.3
    a.boxplot(vals, positions=range(4), orientation="horizontal", widths=25.6 / unit, whis=1.5, patch_artist=True, showfliers=False,
              boxprops=dict(edgecolor=BOX_EDGE, linewidth=1.0), whiskerprops=dict(color=BOX_EDGE, linewidth=1.0),
              capprops=dict(color=BOX_EDGE, linewidth=1.0), medianprops=dict(color=BOX_EDGE, linewidth=1.0), capwidths=12.8 / unit)
    for patch, c in zip([p_ for p_ in a.patches], CAT):
        patch.set_facecolor(BOX[c])
    sx = 217.0                                                                       # pt per co-expression unit (0.4 -> 463.2, 0.9 -> 571.7)
    a.set_xlim(0.4 - (463.2 - bx0) / sx, 0.9 + (bx1 - 571.7) / sx); a.set_ylim(3 + (by1 - by0 - 40.1 * (by1 - by0) / 301.3 - 3 * unit) / unit, -40.1 * (by1 - by0) / 301.3 / unit)
    a.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9]); a.set_yticks(range(4), [LAB[c] for c in CAT])
    a.tick_params(axis="x", labelsize=7, length=1.0, width=0.8, pad=0.5); a.tick_params(axis="y", labelsize=7, length=1.7, width=0.8, pad=1.0)
    frame(a); a.set_xlabel("Co-expression", fontsize=7, labelpad=0.5)
    ry = lambda i: by0 + 40.1 * (by1 - by0) / 301.3 + i * unit                        # page y of row i
    for (i, j), (xa, xb), (sxp, syd) in zip(((0, 1), (1, 2), (1, 3)), ((574.8, 577.3), (580.7, 583.2), (586.5, 589.0)),
                                            ((585.5, -4.0), (591.2, -4.6), (592.2, 1.4))):
        ov.plot([xa, xb, xb, xa], [ry(i), ry(i), ry(j), ry(j)], color=INK, lw=0.5)
        comp = ("new", CAT[i]) if i != 1 else ("new", CAT[j])
        txt(sxp, (ry(i) + ry(j)) / 2 + syd, stars(D["q"][comp]), ha="left", color=STAR, fontsize=7.08)
    txt(g["et"][0], g["et"][1], f"Co-Expression Across PPI Categories in {g['cell2']}")
for l_, (x, y) in LETTERS.items():
    txt(x, y, l_, ha="left", fontsize=11, fontweight="bold")
fig.savefig(OUT, format="pdf", dpi=171); fig.savefig(OUT.with_suffix(".png"), dpi=200)
pd.DataFrame(rows).to_csv(OUT.with_name("Fig5_stats.csv"), index=False)
print("->", OUT)
