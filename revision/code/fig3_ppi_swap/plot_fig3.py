"""Fig. 3a-e (human, unknown proteins) for each PPI, plus an original-vs-9606 comparison over seeds.

As in the paper: a/b from the seed-8 model (2412出图人未知.ipynb), c-e from the seed-12 model
(2411代码整合预测未知下游通路.ipynb + R scripts).
- a: KD predictions (rKD2 -> KD3) on the validation proteins ("unmeasured"), Pearson r with two-sided P
- b: |rKD1 - KD1| vs |KD3 - pred| over all proteins (as in the notebook), one-sided Welch t-test
- c: RRHO hypermat (limma logFC ranks, real vs predicted), d: GO:MF top-10 union, e: Venn of significant GO:MF terms
Usage: plot_fig3.py RESULTS_DIR
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from scipy.stats import pearsonr, ttest_ind  # noqa: E402

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.titlesize": 9})
PURPLE, BLUE, GREEN = "#C39BC4", "#8DB8CF", "#9DBF8E"
RRHO_CMAP = LinearSegmentedColormap.from_list("rrho", ["#A9D2E0", "#99BED2", "#C88ABE", "#D384CA"])
LABEL = {"ppi_orig": "original PPI (EBI/STRING/IntAct/CORUM)", "ppi9606": "9606 PPI (= predict-known PPI)",
         "ppi9606v2": "STRING v12 PPI v2 (ENSP/ENST incl. archived IDs)"}


def lg(x):
    x = np.asarray(x, dtype=float)
    return np.log2(x / np.median(x) + 1)


def sci(p):
    if p == 0 or p < 1e-300:
        return "P < 1×10$^{-300}$"
    m, e = f"{p:.2e}".split("e")
    return f"P = {float(m):.2f}×10$^{{{int(e)}}}$"


def panel_a(fig, spec, pred):
    va = pred.split.eq("val").to_numpy()
    yt, yp = pred.KD3.to_numpy()[va], pred.rKD2_pred.to_numpy()[va]
    r, p = pearsonr(yt, yp)
    g = GridSpecFromSubplotSpec(4, 4, subplot_spec=spec, hspace=0.08, wspace=0.08)
    ax = fig.add_subplot(g[1:, :3]); hx = fig.add_subplot(g[0, :3], sharex=ax); hy = fig.add_subplot(g[1:, 3], sharey=ax)
    ax.scatter(yt, yp, s=6, alpha=0.6, color=PURPLE, lw=0)
    k, b = np.polyfit(yt, yp, 1); xs = np.linspace(0, yt.max(), 50)
    ax.plot(xs, k * xs + b, color="black", lw=1.2)
    ax.text(0.04, 0.93, f"r = {r:.4f}\n{sci(p)}", transform=ax.transAxes, va="top", fontsize=7)
    ax.set_xlabel("Real Protein Abundance"); ax.set_ylabel("Predicted Protein Abundance")
    hx.hist(yt, bins=40, color=GREEN, alpha=0.8); hy.hist(yp, bins=40, orientation="horizontal", color=BLUE, alpha=0.8)
    hx.tick_params(labelbottom=False); hy.tick_params(labelleft=False)
    hx.set_title(f"Predicted vs Real Protein Abundance\n(HEK293T, n = {va.sum()} unmeasured)")
    return {"a_pearson": r, "a_p": p, "a_n": int(va.sum())}


def panel_b(ax, pred, ref):
    ribo = np.abs(lg(ref.rKD1) - pred.KD1.to_numpy())  # pred.KD1 already log2-median normalized
    model = np.abs(pred.KD3.to_numpy() - pred.rKD2_pred.to_numpy())
    p = ttest_ind(ribo, model, alternative="greater", equal_var=False).pvalue
    bp = ax.boxplot([ribo, model], widths=0.45, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.2))
    for patch, c in zip(bp["boxes"], (PURPLE, BLUE)):
        patch.set_facecolor(c); patch.set_edgecolor(c)
    top = max(w.get_ydata().max() for w in bp["whiskers"])
    ax.plot([1, 1, 2, 2], [top * 1.05, top * 1.08, top * 1.08, top * 1.05], color="black", lw=0.8)
    ax.text(1.5, top * 1.11, sci(p), ha="center", fontsize=7)
    ax.set_ylim(top=top * 1.25)
    ax.set_xticks([1, 2], ["|Ribo-seq -\nReal|", "|Predicted Protein -\nReal|"])
    ax.set_ylabel("Deviation from Real Protein Abundance"); ax.set_title("Distribution of Deviations")
    return {"b_welch_p_all": p, "b_mean_ribo": ribo.mean(), "b_mean_pred": model.mean()}


def panel_c(fig, spec, ds):
    hm = pd.read_csv(ds / "rrho_hypermat.csv").to_numpy()
    g = GridSpecFromSubplotSpec(1, 2, subplot_spec=spec, width_ratios=[12, 1], wspace=0.08)
    ax, cax = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    im = ax.imshow(hm.T, origin="lower", cmap=RRHO_CMAP, aspect="auto", vmin=0)
    n = hm.shape[0] - 1
    ax.set_xticks([0, n], ["NC", "KD"]); ax.set_yticks([0, n], ["NC", "KD"])
    ax.set_xlabel("Real Protein Abundance"); ax.set_ylabel("Predicted Protein Abundance")
    ax.set_title("RRHO NC vs KD Concordance\n(HEK293T)")
    fig.colorbar(im, cax=cax)
    return {"c_rrho_max": float(hm.max())}


def panel_d(fig, spec, ds):
    bar = pd.read_csv(ds / "go_mf_top10_union.csv").fillna(0)
    bar = bar.iloc[sorted(range(len(bar)), key=lambda i: bar.term_name[i].lower())]
    g = GridSpecFromSubplotSpec(1, 2, subplot_spec=spec, wspace=0.04)
    l, r = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    y = np.arange(len(bar))
    l.barh(y, bar.before_neg_log10_padj, color=GREEN); l.invert_xaxis()
    l.set_yticks(y, bar.term_name, fontsize=6.5); l.set_title("GO Terms Enriched in\nReal Downregulated Proteins")
    r.barh(y, bar.after_neg_log10_padj, color=BLUE); r.set_yticks([])
    r.set_title("GO Terms Enriched in\nPredicted Downregulated Proteins")
    for a in (l, r):
        a.set_xlabel("-log$_{10}$ ($P_{adj}$)")
    r.set_ylim(l.get_ylim())


def panel_e(ax, ds):
    v = json.loads((ds / "go_venn.json").read_text())
    a, b, x = v["real_terms"], v["pred_terms"], v["shared"]
    ra, rb = np.sqrt(a / np.pi), np.sqrt(b / np.pi)
    d = (ra + rb) * (1 - x / min(a, b)) * 0.9 + abs(ra - rb) * 0.4
    ax.add_patch(Circle((0, 0), ra, color=GREEN, alpha=0.55, lw=0))
    ax.add_patch(Circle((d, 0), rb, color=BLUE, alpha=0.55, lw=0))
    ax.text(-ra * 0.55, 0, str(a - x), ha="center", va="center", fontweight="bold")
    ax.text(d / 2 + (ra - rb) * 0.2, 0, str(x), ha="center", va="center", fontweight="bold")
    ax.text(d + rb * 0.55, 0, str(b - x), ha="center", va="center", fontweight="bold")
    ax.text(-ra * 1.3, max(ra, rb) * 1.12, "Real GO terms", color="#4E8A3E")
    ax.text(d, -rb * 1.2, "Predicted GO terms", color="#3B78A0", ha="center")
    ax.text(d + rb * 1.3, max(ra, rb) * 1.12, sci(v["hypergeom_p"]), ha="right")
    ax.set_xlim(-ra * 1.3, d + rb * 1.3); ax.set_ylim(-rb * 1.4, max(ra, rb) * 1.35)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title("Gene Ontology enrichment analysis")
    return {f"e_{k}": val for k, val in v.items() if k != "gprofiler_version"}


def figure(res, tag, ref):
    run = res / tag
    pred8, pred12 = pd.read_csv(run / "pred_seed8.csv"), pd.read_csv(run / "pred_seed12.csv")
    fig = plt.figure(figsize=(10.5, 8))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1.05], hspace=0.6, wspace=0.75)
    out = {"ppi": tag}
    out.update(panel_a(fig, gs[0, 0], pred8))
    out.update(panel_b(fig.add_subplot(gs[0, 1]), pred8, ref))
    out.update(panel_c(fig, gs[0, 2], run / "downstream_seed12"))
    panel_d(fig, gs[1, :2], run / "downstream_seed12")
    out.update(panel_e(fig.add_subplot(gs[1, 2]), run / "downstream_seed12"))
    for s, letter in zip((gs[0, 0], gs[0, 1], gs[0, 2], gs[1, 0], gs[1, 2]), "abcde"):
        bb = s.get_position(fig)
        fig.text(bb.x0 - 0.05, bb.y1 + 0.07, letter, fontsize=11, fontweight="bold")
    fig.suptitle(f"Fig. 3a-e, human unknown proteins, {LABEL[tag]} (retrained on server B)", fontsize=9, y=0.995)
    fig.savefig(res / f"fig3_human_{tag}.pdf", bbox_inches="tight"); fig.savefig(res / f"fig3_human_{tag}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def seed_table(res, ref):
    rows = []
    for tag in LABEL:
        m = pd.read_csv(res / tag / "metrics.csv")
        for _, r in m.iterrows():
            ds = res / tag / f"downstream_seed{int(r.seed)}"
            ov = pd.read_csv(ds / "dep_overlap.csv").set_index("set")
            v = json.loads((ds / "go_venn.json").read_text())
            hm = pd.read_csv(ds / "rrho_hypermat.csv").to_numpy()
            rows.append({"ppi": tag, "seed": int(r.seed), "val_pearson": r.kd_val_pearson, "val_spearman": r.kd_val_spearman,
                         "val_r2": r.kd_val_r2, "val_mae": r.kd_val_mae, "test_pearson": r.kd_test_pearson,
                         "fig3b_p_all": r.fig3b_all_welch_p, "pred_down": ov.loc["down", "n_after"],
                         "down_overlap": ov.loc["down", "overlap"], "up_overlap": ov.loc["up", "overlap"],
                         "rrho_max": hm.max(), "go_pred_terms": v["pred_terms"], "go_shared": v["shared"],
                         "go_venn_p": v["hypergeom_p"]})
    return pd.DataFrame(rows)


def comparison(res, tab):
    cols = [("val_pearson", "KD Pearson r (val)"), ("val_mae", "KD MAE (val)"), ("down_overlap", "Shared down DEPs"),
            ("rrho_max", "RRHO max"), ("go_shared", "Shared GO:MF terms")]
    fig, axes = plt.subplots(1, len(cols), figsize=(9, 2.3))
    for ax, (c, t) in zip(axes, cols):
        for i, (tag, col) in enumerate((("ppi_orig", PURPLE), ("ppi9606", BLUE), ("ppi9606v2", GREEN))):
            v = tab[tab.ppi == tag][c].to_numpy(dtype=float)
            ax.bar(i, v.mean(), yerr=v.std(ddof=1), color=col, capsize=3, width=0.6)
            ax.scatter(np.full(v.size, i) + np.linspace(-0.12, 0.12, v.size), v, s=8, color="black", zorder=3)
        ax.set_xticks([0, 1, 2], ["original", "9606\nstrict", "STRING\nv2"]); ax.set_title(t, fontsize=8)
    fig.suptitle("Original vs 9606 (strict ENSP) vs STRING v2 PPI, 5 seeds (0, 1, 8, 12, 48), mean ± SD", fontsize=9)
    fig.tight_layout()
    fig.savefig(res / "fig3_ppi_comparison_seeds.pdf"); fig.savefig(res / "fig3_ppi_comparison_seeds.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    res = Path(sys.argv[1])
    ref = pd.read_csv("/scratch/luyingsu/recipe/RECIPE/data/bulk/human_reference.csv")
    panels = pd.DataFrame([figure(res, t, ref) for t in LABEL])
    panels.to_csv(res / "fig3_panel_values.csv", index=False)
    tab = seed_table(res, ref)
    tab.to_csv(res / "fig3_ppi_comparison_seeds.csv", index=False)
    comparison(res, tab)
    pd.set_option("display.width", 250)
    print(panels.T.to_string())
    print(tab.round(4).to_string(index=False))
    print(tab.groupby("ppi").agg(["mean", "std"]).T.round(4).to_string())
