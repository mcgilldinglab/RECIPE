"""9 Dec (user: region marker proteins from the literature, predicted / measured / Ribo-seq, styled like the earlier Fig. 6b/c).
RIBOmap mouse brain rep2 (author region labels = Allen divisions; Zeng et al. 2023), RECIPE run r5_wholebrain_rep2_allcells (label = whole-
brain proteome, the same for every region: no region information in training). Literature markers per region (candidates below); for each
region the first candidate that is on the RIBOmap panel, quantified in all five Sharma 2015 region proteomes and highest in its own region
in that proteome is used (preferring test genes). Boxes as the earlier Fig. 6b/c (IQR + median, whiskers 10th-90th percentile): marker region
vs the other four regions. Left: RECIPE predicted protein (single cells, log2(x / median + 1)); middle: measured region proteome (Sharma 2015,
log2 LFQ, replicates); right: RIBOmap translation (single cells, log2 normalised count + 1). P: one-sided Wilcoxon (cells) / Welch t
(replicates), marker region > other regions. Usage: fig6_region_markers.py RUN_DIR OUT_DIR"""
import glob, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu, ttest_ind  # noqa: E402
R = Path("/lustre10/scratch/luyingsu/recipe"); TV = R / "public/tissue_validation"
D, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"]})
AUTH = {"Isocortex": "Cortex", "Hippocampal region": "Hippocampus", "Cerebal nuclei": "Striatum", "Thalamus": "Thalamus", "Fiber tracts": "White matter"}
TRUTH = {"Cortex": "MotorCortex", "Hippocampus": "Ventral Hippocampus", "Striatum": "Striatum", "Thalamus": "Thalamus", "White matter": "Corpus Callosum"}
CAND = {"Cortex": ["Satb2", "Tbr1", "Neurod6", "Slc17a7", "Cux2", "Camk2a", "Nrgn"],
        "Hippocampus": ["Prox1", "Wfs1", "Zbtb20", "C1ql2", "Nr3c2", "Dsp"],
        "Striatum": ["Ppp1r1b", "Pde10a", "Rgs9", "Gpr88", "Penk", "Adora2a", "Drd1", "Rasd2", "Pde1b"],
        "Thalamus": ["Tcf7l2", "Prkcd", "Slc17a6", "Rora", "Ntng1", "Synpo2"],
        "White matter": ["Mbp", "Plp1", "Mobp", "Mog", "Cnp", "Mag"]}
RS = list(TRUTH)
G = pd.read_csv(D / "genes.csv"); C = pd.read_csv(D / "cells.csv")
reg = pd.read_csv(TV / "ribomap_regions/rep2_cell_regions.csv").drop_duplicates("NAME").set_index("NAME").region.map(AUTH).reindex(C.cell).to_numpy()
P = sum(np.load(f, mmap_mode="r").astype(np.float32) for f in sorted(glob.glob(str(D / "prediction_seed*.npy")))) / len(glob.glob(str(D / "prediction_seed*.npy")))
raw = np.load(D / "raw_counts.npy"); tot = raw.sum(0); Xn = np.log2(raw / np.where(tot > 0, tot, 1) * np.median(tot[tot > 0]) + 1)
pg = pd.read_csv(TV / "sharma2015/singleshot/proteinGroups.txt", sep="\t", low_memory=False)
pg = pg[(pg.get("Reverse") != "+") & (pg.get("Potential contaminant") != "+") & (pg.get("Only identified by site") != "+")]
pg["sym"] = pg["Gene names"].astype(str).str.split(";").str[0]
REP = {r: [c for c in pg.columns if c.startswith(f"LFQ intensity {nm} ") and c.rsplit(" ", 1)[-1].isdigit()] for r, nm in TRUTH.items()}
sym2i = {s: i for i, s in enumerate(G.symbol.astype(str))}
avail, pick = [], {}
for r, cands in CAND.items():
    ok = []
    for s in cands:
        row = {"region": r, "symbol": s, "on_panel": s in sym2i}
        q = pg[pg.sym == s]
        if len(q):
            q = q.iloc[q[[c for cs in REP.values() for c in cs]].replace(0, np.nan).notna().sum(1).argmax()]
            vals = {u: np.log2(q[REP[u]].astype(float).replace(0, np.nan)) for u in RS}; means = {u: v.mean() for u, v in vals.items()}
            row.update({"in_all_regions": all(v.notna().sum() >= 2 for v in vals.values()), "top_region_measured": max(means, key=lambda u: -np.inf if np.isnan(means[u]) else means[u])})
        row["split"] = G.split[sym2i[s]] if s in sym2i else None; avail.append(row)
        if row["on_panel"] and row.get("in_all_regions") and row.get("top_region_measured") == r: ok.append((s, row["split"], vals))
    det = lambda s_: float((raw[sym2i[s_], reg == r] > 0).mean())  # noqa: E731
    ok = [x for x in ok if det(x[0]) >= 0.2]  # 9 Dec: detected in >= 20% of the region's cells (otherwise the boxes are all 0)
    ok.sort(key=lambda x: x[1] != "test")
    if ok: pick[r] = (*ok[0], "literature")
    else:  # 9 Dec: no usable literature marker on the panel -> most region-enriched protein of the measured region proteome (test genes first)
        best = []
        for s_, i_ in sym2i.items():
            q = pg[pg.sym == s_]
            if not len(q) or det(s_) < 0.2: continue
            q = q.iloc[q[[c for cs in REP.values() for c in cs]].replace(0, np.nan).notna().sum(1).argmax()]
            vals = {u: np.log2(q[REP[u]].astype(float).replace(0, np.nan)) for u in RS}
            if not all(v.notna().sum() >= 2 for v in vals.values()): continue
            enr = vals[r].mean() - np.mean([vals[u].mean() for u in RS if u != r]); best.append((G.split[i_] != "test", -enr, s_, G.split[i_], vals))
        best.sort(key=lambda x: (x[0], x[1]))
        if best: pick[r] = (best[0][2], best[0][3], best[0][4], "data-driven")
A = pd.DataFrame(avail); A.to_csv(OUT / "region_marker_candidates.csv", index=False); print(A.to_string(index=False)); print("picked:", {r: (v[0], v[1], v[3]) for r, v in pick.items()})
def plab(p):
    if p >= 0.05: return "n.s."
    m, e = f"{p:.1e}".split("e"); return f"$P$ = {float(m):.1f}×10$^{{{int(e)}}}$" if p < 1e-3 else f"$P$ = {p:.3f}"
def boxes(ax, data, cols):
    for k, (v, c) in enumerate(zip(data, cols)):
        x = k // 2 * 3 + k % 2 + 1; q10, q25, q50, q75, q90 = np.percentile(v, [10, 25, 50, 75, 90])
        ax.add_patch(plt.Rectangle((x - 0.4, q25), 0.8, q75 - q25, facecolor=c, edgecolor="black", lw=0.8, zorder=2))
        ax.plot([x - 0.4, x + 0.4], [q50, q50], color="black", lw=1.2, zorder=3)
        ax.plot([x, x], [q75, q90], color="black", lw=0.8); ax.plot([x, x], [q10, q25], color="black", lw=0.8)
        ax.plot([x - 0.2, x + 0.2], [q90, q90], color="black", lw=0.8); ax.plot([x - 0.2, x + 0.2], [q10, q10], color="black", lw=0.8)
COL = {"pred": ("#3462A2", "#BBDAE7"), "bulk": ("#306F62", "#C6DEB9"), "ribo": ("#965B94", "#CEBBCE")}
YL = {"pred": "RECIPE predicted protein\nlog$_2$(x / median + 1)", "bulk": "Measured region proteome\nlog$_2$ LFQ (Sharma et al. 2015)", "ribo": "RIBOmap translation\nlog$_2$(normalised count + 1)"}
regs = [r for r in RS if r in pick]; rows = []
for kind in ("pred", "bulk", "ribo"):
    vals, ps = [], []
    for r in regs:
        s, sp_, mv, src = pick[r]; g = sym2i[s]
        if kind == "bulk":
            a = mv[r].dropna().to_numpy(); b = np.concatenate([mv[u].dropna().to_numpy() for u in RS if u != r]); p = ttest_ind(a, b, equal_var=False, alternative="greater").pvalue
        else:
            M = P if kind == "pred" else Xn.T
            a = M[reg == r, g].astype(float); b = M[np.isin(reg, [u for u in RS if u != r]), g].astype(float); p = mannwhitneyu(a, b, alternative="greater").pvalue
        vals += [a, b]; ps.append(p); rows.append({"panel": kind, "region": r, "protein": s, "split": sp_, "source": src, "n_region": len(a), "n_other": len(b), "P_one_sided": p,
                                                   "median_region": float(np.median(a)), "median_other": float(np.median(b))})
    fig, ax = plt.subplots(figsize=(1.25 * len(regs) + 0.6, 2.6)); boxes(ax, vals, [COL[kind][0], COL[kind][1]] * len(regs))
    lo = min(np.percentile(v, 10) for v in vals); hi = max(np.percentile(v, 90) for v in vals); span = hi - lo
    for i, p in enumerate(ps):
        h = max(np.percentile(vals[2 * i], 90), np.percentile(vals[2 * i + 1], 90)) + 0.04 * span
        ax.plot([3 * i + 1, 3 * i + 1, 3 * i + 2, 3 * i + 2], [h, h + 0.02 * span, h + 0.02 * span, h], color="black", lw=0.8)
        ax.text(3 * i + 1.5, h + 0.03 * span, plab(p), ha="center", va="bottom", fontsize=6)
    ax.set_xticks([3 * i + 1.5 for i in range(len(regs))], [f"{pick[r][0]}{'*' if pick[r][3] == 'literature' else ''}\n({r.lower()}{', test' if pick[r][1] == 'test' else ''})" for r in regs], fontsize=6.5, style="italic")
    ax.set_xlim(0.2, 3 * len(regs) - 0.2); ax.set_ylim(lo - 0.05 * span, hi + 0.22 * span); ax.set_ylabel(YL[kind], fontsize=7); ax.tick_params(labelsize=6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Patch(facecolor=COL[kind][0], edgecolor="black", label="Marker region"), Patch(facecolor=COL[kind][1], edgecolor="black", label="Other regions")],
              fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(OUT / f"Fig6_region_markers_{kind}.pdf", bbox_inches="tight"); fig.savefig(OUT / f"Fig6_region_markers_{kind}.png", dpi=250, bbox_inches="tight"); plt.close(fig)
S = pd.DataFrame(rows); S.to_csv(OUT / "Fig6_region_markers_stats.csv", index=False); print(S.to_string(index=False))
