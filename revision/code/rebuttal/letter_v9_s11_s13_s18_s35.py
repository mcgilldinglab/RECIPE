"""T18 (30 Nov, user: letter v9 = every figure on the original network + corrected pausing). Redraws of Supplementary Figs. S11, S13, S18, S35
in the v8 style (code copied from figR4_scalability.py, figs_v5.fig_r6 + figS13_threshold_scan_panel_v4.py, figR2C9_db_support.py +
figS18a_s8style_v4.py, figR5_external.py partner block). Only the inputs change:
  S11  deliverables_round2/tables/b3_oldppi_letterv9/scalability.csv (PPI_SET=big = original networks; one full H100 80GB HBM3).
  S13  a = results/s13a_knn_scold_s15_4metrics/knn_stage2_four_metrics.csv (scold_s15 chain of the revised Figure 6, original single-cell network,
       corrected pausing; four metrics as sc_v2_four_metrics.py); b, c = v8 PNGs rebuttal_v8/result/S13_figure_v4/FigS13{b,c}_threshold_scan.png
       (threshold scan of results/ppi_pair_encoding_oldppi_orig, i.e. already the original network, corrected pausing, add encoder, 20 seeds).
  S18  a = v8 PNG rebuttal_v8/result/S18_figure_v4/FigS18a_s8style.png (rebuttal_v8/result/S18a_withheld_runs: original network, corrected pausing);
       b = results/s18b_db_support_oldppi_orig (refined networks results/ppi_pair_encoding_oldppi_orig_refined_t0.97_d0.2/add, seeds 0 1 8 12 48,
       score > 0.97; human databases not used to build the original network: BioGRID/HuRI, HuRI Y2H, BioPlex 3.0; mouse any mouse database).
  S35  results/v2_reruns/partner_abundance_oldppi.json (original network; key 'string_v2_edges' = original-network edges).
Usage: letter_v9_s11_s13_s18_s35.py PART [PART ...]   PART in s11 s13 s18 s35   -> deliverables_round2/rebuttal_v9/figs/<PART>/"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

S = Path("/scratch/luyingsu/recipe/revision/server_b"); D = S / "deliverables_round2"; F9 = D / "rebuttal_v9/figs"
FD = Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts")
for f in FD.glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
BASE_RC = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "pdf.fonttype": 42, "ps.fonttype": 42}


def outdir(name):
    o = F9 / name; o.mkdir(parents=True, exist_ok=True); return o


def s11():
    O = outdir("S11")
    with plt.rc_context({**BASE_RC, "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "legend.fontsize": 6, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
                         "lines.markersize": 3.5, "axes.spines.top": False, "axes.spines.right": False}):
        B, Or, G = "#2a78d6", "#eb6834", "#4a4a4a"
        sc = pd.read_csv(D / "tables/b3_oldppi_letterv9/scalability.csv")
        a = sc[sc.experiment == "bulk_vs_nodes"]; b = sc[sc.experiment == "bulk_vs_edges"]; c = sc[sc.experiment == "singlecell_vs_cells"]
        h = sc[sc.experiment == "bulk_human_graph"]
        fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.3))
        ax[0].plot(a.edges / 1e6, a.sec_per_epoch * 1e3, "-o", color=B, label="Varying nodes (2,000–11,619)")
        ax[0].plot(b.edges / 1e6, b.sec_per_epoch * 1e3, "-s", color=Or, label="Varying edges (11,619 nodes)")
        ax[0].plot(h.edges / 1e6, h.sec_per_epoch * 1e3, "D", color=G, label="Human graph of Fig. 3")
        ax[0].set_ylabel("Time per epoch (ms)"); ax[0].set_title("Bulk model: time", loc="left")
        ax[1].plot(a.edges / 1e6, a.peak_gpu_mem_GB, "-o", color=B); ax[1].plot(b.edges / 1e6, b.peak_gpu_mem_GB, "-s", color=Or)
        ax[1].plot(h.edges / 1e6, h.peak_gpu_mem_GB, "D", color=G)
        ax[1].set_ylabel("Peak GPU memory (GB)"); ax[1].set_title("Bulk model: memory", loc="left")
        for i in (0, 1):
            ax[i].set_xlabel("Directed PPI edges (millions)"); ax[i].set_xlim(0, 7); ax[i].set_ylim(bottom=0)
        ax[2].plot(c.cells, c.stage2_knn_build_sec_all_genes, "-^", color=G, label="Gene kNN graphs (CPU)")
        ax[2].plot(c.cells, c.stage1_sec, "-o", color=B, label="Stage 1 inference")
        ax[2].plot(c.cells, c.stage2_sec_391_epochs, "-s", color=Or, label="Stage 2 training")
        ax[2].set_ylabel("Wall time (s)"); ax[2].set_title("Single cell: time", loc="left")
        ax[3].plot(c.cells, c.stage1_peak_gpu_mem_GB, "-o", color=B, label="Stage 1 inference")
        ax[3].plot(c.cells, c.stage2_peak_gpu_mem_GB, "-s", color=Or, label="Stage 2 training")
        ax[3].set_ylabel("Peak GPU memory (GB)"); ax[3].set_title("Single cell: memory", loc="left")
        for i in (2, 3):
            ax[i].set_xlabel("Number of cells"); ax[i].set_xlim(0, 5300); ax[i].set_ylim(bottom=0)
            ax[i].set_xticks([0, 2000, 4000], ["0", "2,000", "4,000"])
        for x in ax:
            x.yaxis.set_major_locator(MaxNLocator(5)); x.grid(axis="y", color="#e6e5e0", lw=0.5); x.set_axisbelow(True)
        for x in ax[:2]:
            x.set_xticks(range(0, 8))
        fig.tight_layout(w_pad=1.2, rect=(0, 0.17, 1, 1))
        h0, l0 = ax[0].get_legend_handles_labels(); h2, l2 = ax[2].get_legend_handles_labels()
        x0 = (ax[0].get_position().x0 + ax[1].get_position().x1) / 2; x2 = (ax[2].get_position().x0 + ax[3].get_position().x1) / 2
        fig.legend(h0, l0, loc="lower center", bbox_to_anchor=(x0, 0.0), ncol=3, frameon=False, handlelength=1.5, columnspacing=1.0)
        fig.legend(h2, l2, loc="lower center", bbox_to_anchor=(x2, 0.0), ncol=3, frameon=False, handlelength=1.5, columnspacing=1.0)
        for ext in ("png", "pdf"):
            fig.savefig(O / f"FigS11_scalability_v9.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight")
        plt.close(fig)
    big = sc[(sc.experiment == "bulk_vs_nodes") & (sc.nodes == sc.nodes.max())].iloc[0]; c5 = c[c.cells == c.cells.max()].iloc[0]
    rep = {"largest_network": {"nodes": int(big.nodes), "directed_edges": int(big.edges), "ms_per_epoch": 1e3 * big.sec_per_epoch, "peak_GB": big.peak_gpu_mem_GB},
           "human_fig3_graph": {k: float(h.iloc[0][k]) for k in ("nodes", "edges", "sec_per_epoch", "peak_gpu_mem_GB")},
           "cells_5000": {"knn_s": c5.stage2_knn_build_sec_all_genes, "stage1_s": c5.stage1_sec, "stage2_s": c5.stage2_sec_391_epochs,
                          "peak_GB": max(c5.stage1_peak_gpu_mem_GB, c5.stage2_peak_gpu_mem_GB)},
           "gpu": sorted(set(sc.iloc[:, -2].astype(str)))}
    json.dump(rep, open(O / "FigS11_numbers.json", "w"), indent=1, default=float); print(json.dumps(rep, indent=1, default=float))


def s13():
    O = outdir("S13")
    d = pd.read_csv(S / "results/s13a_knn_scold_s15_4metrics/knn_stage2_four_metrics.csv")
    ncol = int(d.collapsed.sum()); d = d[~d.collapsed]; ks = sorted(d.k.unique())
    METRICS = (("r2", r"$R^2$"), ("pearson", r"Pearson $r$"), ("spearman", r"Spearman $r$"), ("cosine", "Cosine similarity"))
    BLUE, LBLUE, BLACK = "#2a78d6", "#86b6ef", "#0b0b0b"; EB = {"elinewidth": 0.6, "capsize": 1.5, "capthick": 0.6}
    rc = {**BASE_RC, "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
          "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False}
    stats = []
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.9))
        for ax, (m, ylab) in zip(axes, METRICS):
            g = d.groupby("k")[m]
            ax.bar(range(len(ks)), g.mean()[ks], yerr=g.std(ddof=1)[ks], color=[BLUE if k == 3 else LBLUE for k in ks], width=0.7, error_kw=EB)
            for i, k in enumerate(ks):
                v = d[d.k == k][m]; ax.scatter(np.full(len(v), i), v, s=3, color=BLACK, zorder=3, linewidths=0)
                stats.append({"metric": m, "k": k, "n_runs": len(v), "mean": v.mean(), "sd": v.std(ddof=1), "restarted": int(d[d.k == k].restarted.sum())})
            ax.set_xticks(range(len(ks)), ks); ax.set_xlabel("Neighbours k of the gene kNN graph"); ax.set_ylabel(ylab)
            lo = min(0, d[m].min()); ax.set_ylim(lo, 1.0 if m != "r2" else max(1.0, d[m].max()))
        fig.tight_layout(w_pad=1.0)
        fig.savefig(O / "FigS13a_knn_v9.png", dpi=600, bbox_inches="tight"); fig.savefig(O / "FigS13a_knn_v9.pdf", bbox_inches="tight"); plt.close(fig)
    stats.append({"metric": "collapsed_runs_excluded", "n_runs": ncol}); st = pd.DataFrame(stats); st.to_csv(O / "FigS13a_knn_v9_stats.csv", index=False)
    print(st.round(4).to_string(index=False))
    rng = st.dropna(subset=["mean"]).groupby("metric")["mean"].agg(lambda v: v.max() - v.min()); print("max - min of k means:\n", rng.round(4))
    # composite as figS13_threshold_scan_panel_v4.py: a (new) over b, c (v8 PNGs, same data)
    V8 = D / "rebuttal_v8/result/S13_figure_v4"
    a = Image.open(O / "FigS13a_knn_v9.png").convert("RGB"); ref_w = 4393
    a = a.resize((ref_w, round(a.height * ref_w / a.width)))
    imgs = [Image.open(V8 / f"FigS13{n}_threshold_scan.png").convert("RGB") for n in "bc"]
    imgs = [im.resize((ref_w, round(im.height * ref_w / im.width))) for im in imgs]
    pad = 90; parts = [a] + imgs; can = Image.new("RGB", (ref_w, sum(p.height for p in parts) + pad * len(parts)), "white")
    fnt = ImageFont.truetype(str(FD / "LiberationSans-Bold.ttf"), 90); dr = ImageDraw.Draw(can); y = 0
    for lab, p in zip("abc", parts):
        dr.text((10, y), lab, font=fnt, fill="black"); can.paste(p, (0, y + pad)); y += p.height + pad
    can.save(O / "FigS13_k_and_threshold_v9.png"); print("S13", can.size)


def s18():
    O = outdir("S18")
    with plt.rc_context(BASE_RC):
        a = pd.read_csv(S / "results/s18b_db_support_oldppi_orig/refined_db_support.csv")
        a = a[(a.species == "human") & (a.new_edges == "score > 0.97")].sort_values("seed")
        mo = pd.read_csv(S / "results/s18b_db_support_oldppi_orig/mouse_newdb_support.csv"); mo = mo[mo.database == "any mouse database"].sort_values("seed")
        assert len(a) == 5 and len(mo) == 5, (len(a), len(mo))
        fig, ax = plt.subplots(figsize=(8, 4.4))
        groups = (("frac_new", "New interactions", "#C7B0C4"), ("frac_degree-matched", "Degree-matched non-input pairs", "#C1CFBE"),
                  ("frac_random", "Random non-input pairs", "#E0E0E0"))
        w = 0.26; top_v = 100 * max(a.frac_new.max(), mo.frac_new.max()); rep = {}
        for si, (dd, sp) in enumerate(((a, "Human"), (mo, "Mouse"))):
            for gi, (c, lab, col) in enumerate(groups):
                x = si + (gi - 1) * w; v = 100 * dd[c].to_numpy()
                ax.bar(x, v.mean(), w * 0.9, color=col, edgecolor="black", lw=0.6, label=lab if si == 0 else None)
                ax.scatter(np.full(len(v), x) + np.linspace(-0.06, 0.06, len(v)), v, color="black", s=10, zorder=3)
            for gi, pc, h in ((1, "P_fisher_vs_degree-matched", 0.06), (2, "P_fisher_vs_random", 0.20)):
                p = dd[pc].max(); y = top_v * (1 + h) + 0.2; x0, x2 = si - w, si + (gi - 1) * w; hb = 0.02 * top_v
                ax.plot([x0, x0, x2, x2], [y, y + hb, y + hb, y], color="black", lw=1)
                ax.text((x0 + x2) / 2, y + 1.3 * hb, f"$P$ ≤ {p:.1e}" if p < 0.05 else "NA", ha="center", va="bottom", fontsize=8)
            rep[sp] = {"seeds": dd.seed.tolist(), "n_new": [int(v) for v in dd.n_new], "pct_new": (100 * dd.frac_new).round(2).tolist(),
                       "pct_degree": (100 * dd["frac_degree-matched"]).round(2).tolist(), "pct_random": (100 * dd.frac_random).round(2).tolist(),
                       "fold_vs_random": [round(float(v), 2) for v in dd.frac_new / dd.frac_random],
                       "fold_vs_degree": [round(float(v), 2) for v in dd.frac_new / dd["frac_degree-matched"]],
                       "P_max_vs_random": float(dd.P_fisher_vs_random.max()), "P_max_vs_degree": float(dd["P_fisher_vs_degree-matched"].max())}
        ax.set_xticks([0, 1], ["Human", "Mouse"], fontsize=10); ax.set_ylim(0, top_v * 1.42 + 0.6)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
        ax.set_ylabel("Reported in an independent database (%)", fontsize=11); ax.set_title("New interactions reported in independent databases", fontsize=11)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(O / f"FigS18b_db_support_v9.{ext}", dpi=300 if ext == "png" else None)
        plt.close(fig)
    json.dump(rep, open(O / "FigS18b_numbers.json", "w"), indent=1); print(json.dumps(rep, indent=1))
    top = Image.open(D / "rebuttal_v8/result/S18_figure_v4/FigS18a_s8style.png").convert("RGB"); bot = Image.open(O / "FigS18b_db_support_v9.png").convert("RGB")
    bot = bot.resize((top.width, round(bot.height * top.width / bot.width))); pad = 110
    c = Image.new("RGB", (top.width, top.height + bot.height + 2 * pad), "white"); c.paste(top, (0, pad)); c.paste(bot, (0, top.height + 2 * pad))
    fnt = ImageFont.truetype(str(FD / "LiberationSans-Bold.ttf"), 100); dr = ImageDraw.Draw(c)
    dr.text((10, 0), "a", font=fnt, fill="black"); dr.text((10, top.height + pad), "b", font=fnt, fill="black")
    c.save(O / "FigS18_withheld_recovery_db_support_v9.png", dpi=(300, 300)); print("S18", c.size)


def s35():
    O = outdir("S35")
    pa = json.load(open(S / "results/v2_reruns/partner_abundance_oldppi.json"))
    cats = [("string_v2_edges", "Original PPI network", "#C7B0C4"), ("random_pairs", "Random pairs", "#E0E0E0"), ("corum_complex_pairs", "CORUM complexes", "#C1CFBE")]
    with plt.rc_context(BASE_RC):
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.8), sharey=True)
        for ax, sp, title in zip(axes, ("human", "mouse"), ("Human HEK293T", "Mouse C18-4")):
            cs = [c for c in cats if c[0] in pa[sp]]
            vals = [pa[sp][c[0]]["spearman_partner_abundance"] for c in cs]
            ax.bar(range(len(cs)), vals, 0.6, color=[c[2] for c in cs], edgecolor="black", lw=0.6)
            for i, (c, v) in enumerate(zip(cs, vals)):
                ax.text(i, v + 0.005, f"{v:.2f}\n(n = {pa[sp][c[0]]['n']:,})", ha="center", va="bottom", fontsize=8)
            ax.set_xticks(range(len(cs)), [c[1] for c in cs], rotation=30, ha="right"); ax.set_title(title, fontsize=11); ax.axhline(0, color="black", lw=0.6)
        axes[0].set_ylabel("Spearman r of measured abundance\nbetween the two proteins of a pair", fontsize=10); axes[0].set_ylim(-0.02, 0.33)
        fig.tight_layout(); fig.savefig(O / "FigS35_partner_abundance_v9.png", dpi=300); fig.savefig(O / "FigS35_partner_abundance_v9.pdf"); plt.close(fig)
    print("S35", {sp: {k: (v["n"], round(v["spearman_partner_abundance"], 3)) for k, v in pa[sp].items()} for sp in pa})


if __name__ == "__main__":
    for part in sys.argv[1:]:
        globals()[part]()
