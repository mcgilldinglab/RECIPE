# T18 copy (30 Nov, letter v9): R5 (tau) / R9 (undetected) / R16noRNA (baselines) read the original-network runs. Otherwise identical to figs_v5.py.
"""Response figures of rebuttal v5 redrawn on STRING v2 in the style of Figures R2/R3/R7 (Arial / Liberation Sans; R², Pearson r,
Spearman r, cosine similarity (uncentred); bars = mean ± SD over seeds, dots = seeds; two-sided paired t-test over seeds, italic P
where P < 0.05, NA otherwise; RECIPE blue, Ribo-seq orange).
  R1   PPI perturbation (ppi_robustness_20261021: runs/*/test_predictions_KD.csv + reference retrain predictions)
  R5   pausing threshold tau (pause_tau_sensitivity_preds_20261026, validation and test predictions)
  R6   single-cell kNN k (tables/b2_ppiv2/knn_four_metrics.csv)
  R8   KD/NC log2FC concordance, Fig. 2 model = Module B retrained on STRING v2 (log2fc_concordance_20261021)
  R9   MS-undetected proteins vs OpenCell (undetected_public_validation_20261021)
  R10  abundance-stratified accuracy with bootstrap CIs (model_v2_freeze reference retrains)
  R16  task-matched baselines (task_matched_baselines_20261021/baselines_four_metrics_by_seed.csv)
  R20  single-cell seed stability (tables/b2_ppiv2/seeds_four_metrics.csv, seeds_agreement_four_metrics.csv)
Usage: figs_v5.py OUT_DIR R1 [R5 ...]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pearsonr, spearmanr, ttest_rel  # noqa: E402
import glob, json  # noqa: E402,E401

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
SB = Path("/scratch/luyingsu/recipe/revision/server_b")
BASE0 = SB / "results/v2_reruns/base"  # analyses that do not depend on the bulk pausing input (tau sweep, undetected proteins)
BASE = Path(__import__("os").environ.get("FIG_BASE", str(BASE0)))  # results/v2_reruns/pausefix = corrected pausing
TAB = SB / "deliverables_round2/tables"
FREEZE = BASE / "model_v2_freeze_20261021/module_A_reference_retrain"
SEEDS = (0, 1, 8, 12, 48)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "mathtext.fontset": "custom",
                     "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "pdf.fonttype": 42, "font.size": 7,
                     "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False})
METRICS = (("r2", r"$R^2$"), ("pearson", r"Pearson $r$"), ("spearman", r"Spearman $r$"), ("cosine", "Cosine similarity"))
BLUE, LBLUE, ORANGE, GREY, BLACK = "#2a78d6", "#86b6ef", "#eb6834", "#8a8984", "#0b0b0b"
SP = {"human": "Human (HEK293T)", "mouse": "Mouse (C18-4)"}
EB = {"elinewidth": 0.6, "capsize": 1.5, "capthick": 0.6}


def four(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"r2": 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), "pearson": pearsonr(y, p)[0],
            "spearman": spearmanr(y, p)[0], "cosine": float(y @ p / (np.linalg.norm(y) * np.linalg.norm(p)))}


def ptxt(p, newline=False):
    if not np.isfinite(p) or p >= 0.05:
        return "NA"
    sep = "\n" if newline else " "
    if p >= 1e-3:
        return r"$\mathit{P}$ =" + sep + f"{p:.2g}"
    m, e = f"{p:.1e}".split("e")
    return r"$\mathit{P}$ =" + sep + rf"{m} × 10$^{{{int(e)}}}$"


def save(fig, name, stats):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(stats).to_csv(OUT / f"{name}_stats.csv", index=False)
    print(name, "written", flush=True)


def ref_test(species, seed):
    t = pd.read_csv(FREEZE / f"{species}/seed{seed}/predictions.csv")
    return t[t.split == "test"]


# ---------------------------------------------------------------- R1
def fig_r1():
    order = ["original", "remove_05", "remove_10", "remove_25", "add_05", "add_10", "add_25", "degree_rand", "no_ppi"]
    lab = {"original": "Unperturbed", "degree_rand": "Degree-preserving rewiring", "no_ppi": "No PPI",
           **{f"remove_{q}": f"−{int(q)}% edges" for q in ("05", "10", "25")},
           **{f"add_{q}": f"+{int(q)}% random edges" for q in ("05", "10", "25")}}
    col = [BLUE] + [LBLUE] * 3 + [ORANGE] * 3 + [GREY] * 2
    summ = pd.read_csv(BASE / "ppi_robustness_20261021/summary_long.csv")
    rows = []
    for sp in ("human", "mouse"):
        for s in SEEDS:
            t = ref_test(sp, s)
            rows.append({"species": sp, "setting": "original", "seed": s, **four(t.y_true_KD, t.recipe_KD)})
            for st in order[1:]:
                t = pd.read_csv(BASE / f"ppi_robustness_20261021/runs/{sp}/{st}/seed{s}/test_predictions_KD.csv")
                rows.append({"species": sp, "setting": st, "seed": s, **four(t.y_KD, t.p_KD)})
    d = pd.DataFrame(rows)
    chk = d.merge(summ[summ.cond == "KD"], on=["species", "setting", "seed"], suffixes=("", "_summary"))
    assert np.allclose(chk.pearson, chk.pearson_summary, atol=1e-4), "per-protein files do not match summary_long.csv"
    fig, axes = plt.subplots(4, 2, figsize=(7.2, 8.0), sharex=True)
    stats = []
    for j, sp in enumerate(("human", "mouse")):
        for i, (m, ylab) in enumerate(METRICS):
            ax = axes[i, j]; piv = d[d.species == sp].pivot_table(index="seed", columns="setting", values=m)[order]
            mu, sd = piv.mean(), piv.std(ddof=1); x = np.arange(len(order))
            ax.bar(x, mu, yerr=sd, color=col, width=0.75, error_kw=EB)
            for k, st in enumerate(order):
                ax.scatter(np.full(len(piv), k), piv[st], s=3, color=BLACK, zorder=3, linewidths=0)
            lo, hi = (mu - sd).min(), (mu + sd).max(); span = hi - lo
            for k, st in enumerate(order[1:], start=1):
                p = ttest_rel(piv[st], piv["original"]).pvalue
                stats.append({"species": sp, "metric": m, "setting": st, "mean": mu[st], "sd": sd[st],
                              "delta_vs_string_v2": (piv[st] - piv["original"]).mean(), "P": p, "label": ptxt(p)})
                ax.text(k, max(piv[st].max(), mu[st] + sd[st]) + 0.04 * span, ptxt(p, newline=True), ha="center", va="bottom",
                        fontsize=5, linespacing=1.0)
            stats.append({"species": sp, "metric": m, "setting": "original", "mean": mu["original"], "sd": sd["original"]})
            ax.set_ylim(lo - 0.5 * span, hi + 0.55 * span); ax.set_ylabel(ylab)
            if i == 0:
                ax.set_title(f"{SP[sp]}, KD", loc="left")
        axes[3, j].set_xticks(np.arange(len(order)), [lab[s] for s in order], rotation=45, ha="right")
    fig.tight_layout(h_pad=0.8, w_pad=1.5)
    save(fig, "FigR1_ppi_robustness_v2", stats)


def fig_r1db():
    """Figure R1 v3 (28 Oct): R1 + addition of independent-database interactions absent from the network (green) and the
    number-matched random addition; brackets = paired t-test vs the matched random addition, text above bars = vs unperturbed."""
    GREEN = "#2f9e5b"
    base = ["original", "remove_05", "remove_10", "remove_25", "add_05", "add_db_05", "add_10", "add_25", "degree_rand", "no_ppi",
            "add_db_all", "add_rand_dball", "add_db_BioGRIDHuRI", "add_db_CORUM", "add_db_BioPlex"]
    lab = {"original": "Unperturbed", "degree_rand": "Degree-preserving rewiring", "no_ppi": "No PPI",
           **{f"remove_{q}": f"−{int(q)}% edges" for q in ("05", "10", "25")},
           **{f"add_{q}": f"+{int(q)}% random edges" for q in ("05", "10", "25")},
           "add_db_05": "+5% database edges", "add_db_all": "+All database edges", "add_rand_dball": "+Random edges (n = all database)",
           "add_db_CORUM": "+CORUM edges", "add_db_BioPlex": "+BioPlex edges", "add_db_BioGRIDHuRI": "+BioGRID/HuRI (ENSP) edges"}
    colour = {"original": BLUE, "degree_rand": GREY, "no_ppi": GREY, **{f"remove_{q}": LBLUE for q in ("05", "10", "25")},
              **{f"add_{q}": ORANGE for q in ("05", "10", "25")}, "add_rand_dball": ORANGE,
              **{s: GREEN for s in ("add_db_05", "add_db_all", "add_db_BioGRIDHuRI", "add_db_CORUM", "add_db_BioPlex")}}
    pairs = [("add_05", "add_db_05"), ("add_db_all", "add_rand_dball")]
    rows = []
    for sp in ("human", "mouse"):
        for s in SEEDS:
            t = ref_test(sp, s)
            rows.append({"species": sp, "setting": "original", "seed": s, **four(t.y_true_KD, t.recipe_KD)})
            for st in base[1:]:
                f = BASE / f"ppi_robustness_20261021/runs/{sp}/{st}/seed{s}/test_predictions_KD.csv"
                if f.exists():
                    t = pd.read_csv(f)
                    rows.append({"species": sp, "setting": st, "seed": s, **four(t.y_KD, t.p_KD)})
    d = pd.DataFrame(rows)
    summ = pd.read_csv(BASE / "ppi_robustness_20261021/summary_add_db_20261028/summary_long.csv")
    chk = d.merge(summ[summ.cond == "KD"], on=["species", "setting", "seed"], suffixes=("", "_summary"))
    assert len(chk) == len(d) and np.allclose(chk.pearson, chk.pearson_summary, atol=1e-4), "per-protein files do not match summary_long.csv"
    fig, axes = plt.subplots(4, 2, figsize=(9.0, 8.6), sharex="col")
    stats = []
    for j, sp in enumerate(("human", "mouse")):
        order = [s for s in base if s in set(d[d.species == sp].setting)]
        for i, (m, ylab) in enumerate(METRICS):
            ax = axes[i, j]; piv = d[d.species == sp].pivot_table(index="seed", columns="setting", values=m)[order]
            mu, sd = piv.mean(), piv.std(ddof=1); x = np.arange(len(order))
            ax.bar(x, mu, yerr=sd, color=[colour[s] for s in order], width=0.75, error_kw=EB)
            for k, st in enumerate(order):
                ax.scatter(np.full(len(piv), k), piv[st], s=3, color=BLACK, zorder=3, linewidths=0)
            lo, hi = (mu - sd).min(), (mu + sd).max(); span = hi - lo
            top = {st: max(piv[st].max(), mu[st] + sd[st]) for st in order}
            for k, st in enumerate(order[1:], start=1):
                p = ttest_rel(piv[st], piv["original"]).pvalue
                stats.append({"species": sp, "metric": m, "setting": st, "mean": mu[st], "sd": sd[st], "comparison": "vs unperturbed",
                              "delta": (piv[st] - piv["original"]).mean(), "P": p, "label": ptxt(p)})
                ax.text(k, top[st] + 0.04 * span, ptxt(p, newline=True), ha="center", va="bottom", fontsize=5, linespacing=1.0)
            for a, b in pairs:
                if a in order and b in order:
                    db, rnd = (a, b) if a.startswith("add_db") else (b, a)
                    p = ttest_rel(piv[db], piv[rnd]).pvalue
                    stats.append({"species": sp, "metric": m, "setting": db, "mean": mu[db], "sd": sd[db], "comparison": f"vs {rnd}",
                                  "delta": (piv[db] - piv[rnd]).mean(), "P": p, "label": ptxt(p)})
                    ka, kb = order.index(a), order.index(b); yb = max(top[a], top[b]) + 0.30 * span
                    ax.plot([ka, ka, kb, kb], [yb, yb + 0.03 * span, yb + 0.03 * span, yb], color=BLACK, lw=0.5)
                    ax.text((ka + kb) / 2, yb + 0.05 * span, ptxt(p), ha="center", va="bottom", fontsize=5)
            stats.append({"species": sp, "metric": m, "setting": "original", "mean": mu["original"], "sd": sd["original"]})
            ax.set_ylim(lo - 0.5 * span, hi + 0.85 * span); ax.set_ylabel(ylab)
            if i == 0:
                ax.set_title(f"{SP[sp]}, KD", loc="left")
        axes[3, j].set_xticks(np.arange(len(order)), [lab[s] for s in order], rotation=45, ha="right")
    fig.tight_layout(h_pad=0.8, w_pad=1.5)
    save(fig, "FigR1_ppi_robustness_v3", stats)


def fig_r1ch():
    """T9 (28 Oct): STRING evidence-channel ablation of our network (code/ppi_small/build_channel_variants_v2.py) - co-expression-only
    pairs removed, text-mining-only pairs removed, only experimental / database pairs kept - each next to the number-matched random
    removal; brackets = paired t-test vs the matched random removal, text above bars = vs unperturbed. KD test set."""
    GREEN = "#2f9e5b"
    order = ["original", "ch_coexp_only", "chrand_coexp_only", "ch_text_only", "chrand_text_only", "ch_exp_db", "chrand_exp_db"]
    lab = {"original": "Unperturbed", "ch_coexp_only": "−Co-expression-only pairs", "chrand_coexp_only": "−Random pairs (matched)",
           "ch_text_only": "−Text-mining-only pairs", "chrand_text_only": "−Random pairs (matched)",
           "ch_exp_db": "Experimental / database\npairs only", "chrand_exp_db": "−Random pairs (matched)"}
    colour = {"original": BLUE, **{s: GREEN for s in order if s.startswith("ch_")}, **{s: LBLUE for s in order if s.startswith("chrand_")}}
    rows = []
    for sp in ("human", "mouse"):
        for s in SEEDS:
            t = ref_test(sp, s)
            rows.append({"species": sp, "setting": "original", "seed": s, **four(t.y_true_KD, t.recipe_KD)})
            for st in order[1:]:
                f = BASE / f"ppi_robustness_20261021/runs/{sp}/{st}/seed{s}/test_predictions_KD.csv"
                if f.exists():
                    t = pd.read_csv(f)
                    rows.append({"species": sp, "setting": st, "seed": s, **four(t.y_KD, t.p_KD)})
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(4, 2, figsize=(7.2, 8.6), sharex="col")
    stats = []
    for j, sp in enumerate(("human", "mouse")):
        od = [s for s in order if s in set(d[d.species == sp].setting)]
        for i, (m, ylab) in enumerate(METRICS):
            ax = axes[i, j]; piv = d[d.species == sp].pivot_table(index="seed", columns="setting", values=m)[od]
            mu, sd = piv.mean(), piv.std(ddof=1); x = np.arange(len(od))
            ax.bar(x, mu, yerr=sd, color=[colour[s] for s in od], width=0.75, error_kw=EB)
            for k, st in enumerate(od):
                ax.scatter(np.full(len(piv), k), piv[st], s=3, color=BLACK, zorder=3, linewidths=0)
            lo, hi = (mu - sd).min(), (mu + sd).max(); span = hi - lo
            top = {st: max(piv[st].max(), mu[st] + sd[st]) for st in od}
            for k, st in enumerate(od[1:], start=1):
                p = ttest_rel(piv[st], piv["original"]).pvalue
                stats.append({"species": sp, "metric": m, "setting": st, "mean": mu[st], "sd": sd[st], "comparison": "vs unperturbed",
                              "delta": (piv[st] - piv["original"]).mean(), "P": p, "label": ptxt(p)})
                ax.text(k, top[st] + 0.04 * span, ptxt(p, newline=True), ha="center", va="bottom", fontsize=5, linespacing=1.0)
            for st in [s for s in od if s.startswith("ch_")]:
                rnd = st.replace("ch_", "chrand_")
                if rnd in od:
                    p = ttest_rel(piv[st], piv[rnd]).pvalue
                    stats.append({"species": sp, "metric": m, "setting": st, "mean": mu[st], "sd": sd[st], "comparison": f"vs {rnd}",
                                  "delta": (piv[st] - piv[rnd]).mean(), "P": p, "label": ptxt(p)})
                    ka, kb = od.index(st), od.index(rnd); yb = max(top[st], top[rnd]) + 0.30 * span
                    ax.plot([ka, ka, kb, kb], [yb, yb + 0.03 * span, yb + 0.03 * span, yb], color=BLACK, lw=0.5)
                    ax.text((ka + kb) / 2, yb + 0.05 * span, ptxt(p), ha="center", va="bottom", fontsize=5)
            stats.append({"species": sp, "metric": m, "setting": "original", "mean": mu["original"], "sd": sd["original"]})
            ax.set_ylim(lo - 0.5 * span, hi + 0.85 * span); ax.set_ylabel(ylab)
            if i == 0:
                ax.set_title(f"{SP[sp]}, KD", loc="left")
        axes[3, j].set_xticks(np.arange(len(od)), [lab[s] for s in od], rotation=45, ha="right")
    fig.tight_layout(h_pad=0.8, w_pad=1.5)
    save(fig, "FigR1_ppi_channels_v1", stats)


# ---------------------------------------------------------------- R5
def fig_r5():
    root = BASE0 / "pause_tau_sensitivity_oldppi_20261130"
    taus = [2.5, 3.0, 3.3, 4.0, 5.0]
    rows = []
    for sp in ("human", "mouse"):
        for tau in taus:
            for s in SEEDS:
                for part in ("val", "test"):
                    t = pd.read_csv(root / sp / f"tau{tau}" / f"seed{s}_{part}_predictions.csv")
                    rows.append({"species": sp, "tau": tau, "seed": s, "part": part, **four(t.y_KD, t.p_KD)})
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.8))
    stats = []
    for i, sp in enumerate(("human", "mouse")):
        for j, (m, ylab) in enumerate(METRICS):
            ax = axes[i, j]
            for part, c, ls, lab_ in (("val", BLUE, "-", "Validation proteins"), ("test", GREY, "--", "Test proteins")):
                piv = d[(d.species == sp) & (d.part == part)].pivot_table(index="seed", columns="tau", values=m)[taus]
                x = np.arange(len(taus)) + (-0.08 if part == "val" else 0.08)
                ax.errorbar(x, piv.mean(), yerr=piv.std(ddof=1), color=c, ls=ls, lw=0.8, marker="o", ms=2.5, label=lab_, **EB)
                for k, tau in enumerate(taus):
                    ax.scatter(np.full(len(piv), x[k]), piv[tau], s=2, color=c, alpha=0.6, linewidths=0, zorder=3)
                    stats.append({"species": sp, "metric": m, "part": part, "tau": tau, "mean": piv[tau].mean(), "sd": piv[tau].std(ddof=1)})
            ax.axvline(taus.index(3.3), color="#bbbbbb", lw=0.5, ls=":", zorder=0)
            ax.set_xticks(range(len(taus)), [str(t) for t in taus]); ax.set_ylabel(ylab)
            ax.set_xlabel(r"Pausing threshold $\tau$" if i == 1 else "")
            if j == 0:
                ax.set_title(f"{SP[sp]}, KD", loc="left")
            yl = ax.get_ylim(); ax.set_ylim(yl[0], yl[1] + 0.25 * (yl[1] - yl[0]))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(h_pad=1.0, w_pad=1.0, rect=(0, 0, 1, 0.94))
    fig.legend(h, l, frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=2)
    save(fig, "FigR5_pausing_tau_v2", stats)


# ---------------------------------------------------------------- R6
def fig_r6():
    d = pd.read_csv(TAB / "b2_ppiv2/knn_four_metrics.csv")
    ncol = int(d.collapsed.sum()); d = d[~d.collapsed]
    ks = sorted(d.k.unique())
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.9))
    stats = []
    for ax, (m, ylab) in zip(axes, METRICS):
        g = d.groupby("k")[m]
        ax.bar(range(len(ks)), g.mean()[ks], yerr=g.std(ddof=1)[ks], color=[BLUE if k == 3 else LBLUE for k in ks], width=0.7, error_kw=EB)
        for i, k in enumerate(ks):
            v = d[d.k == k][m]; ax.scatter(np.full(len(v), i), v, s=3, color=BLACK, zorder=3, linewidths=0)
            stats.append({"metric": m, "k": k, "n_runs": len(v), "mean": v.mean(), "sd": v.std(ddof=1)})
        ax.set_xticks(range(len(ks)), ks); ax.set_xlabel("Neighbours k of the gene kNN graph"); ax.set_ylabel(ylab)
        lo = min(0, d[m].min()); ax.set_ylim(lo, 1.0 if m != "r2" else max(1.0, d[m].max()))
    fig.tight_layout(w_pad=1.0)
    stats.append({"metric": "collapsed_runs_excluded", "n_runs": ncol})
    save(fig, "FigR6_single_cell_knn_v2", stats)


# ---------------------------------------------------------------- R8
def fig_r8():
    root = BASE / "log2fc_concordance_20261021"
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0))
    stats = []
    for i, sp in enumerate(("human", "mouse")):
        meas = pd.read_csv(root / f"{sp}_limma_measured.csv", index_col=0).logFC
        for j, (name, f, c) in enumerate((("RECIPE", f"{sp}_limma_B_fig2.csv", BLUE), ("Ribo-seq", f"{sp}_limma_riboseq.csv", ORANGE))):
            pr = pd.read_csv(root / f, index_col=0).logFC.reindex(meas.index)
            ok = pr.notna() & meas.notna(); x, y = meas[ok].to_numpy(), pr[ok].to_numpy()
            r, rho = pearsonr(x, y)[0], spearmanr(x, y)[0]
            ax = axes[2 * i + j]
            ax.scatter(x, y, s=1.2, color=c, alpha=0.35, linewidths=0, rasterized=True)
            lim = np.nanpercentile(np.abs(np.r_[x, y]), 99.8)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
            ax.axhline(0, color="#cccccc", lw=0.4, zorder=0); ax.axvline(0, color="#cccccc", lw=0.4, zorder=0)
            ax.plot([-lim, lim], [-lim, lim], color=BLACK, lw=0.5, ls="--")
            ax.set_title(f"{SP[sp]}: {name}", loc="left")
            ax.text(0.03, 0.97, f"Pearson $r$ = {r:.3f}\nSpearman $r$ = {rho:.3f}\n$n$ = {ok.sum():,}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=5.5,
                    bbox={"boxstyle": "square,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85})
            ax.set_xlabel("Measured log$_2$FC (KD/NC, MS)"); ax.set_ylabel(f"{name} log$_2$FC (KD/NC)")
            stats.append({"species": sp, "method": name, "n": int(ok.sum()), "pearson": r, "spearman": rho})
    fig.tight_layout(w_pad=0.9)
    save(fig, "FigR8_log2fc_v2", stats)


# ---------------------------------------------------------------- R8 (measured DEPs)
def fig_r8dep():
    """R8, RECIPE only (user 2026-10-26), with the correlation reported on measured DEPs (limma P < 0.05 and |log2FC| > 0.25, the
    manuscript DEP rule); all proteins are drawn in grey and their r is given as well, because selecting proteins on the measured
    change raises r for any predictor. Ribo-seq values stay in the stats table."""
    root = BASE / "log2fc_concordance_20261021"
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.3))
    stats = []
    for i, sp in enumerate(("human", "mouse")):
        meas = pd.read_csv(root / f"{sp}_limma_measured.csv", index_col=0)
        dep = (meas["P.Value"] < 0.05) & (meas.logFC.abs() > 0.25)
        for j, (name, f, c) in enumerate((("RECIPE", f"{sp}_limma_B_fig2.csv", BLUE), ("Ribo-seq", f"{sp}_limma_riboseq.csv", ORANGE))):
            pr = pd.read_csv(root / f, index_col=0).logFC.reindex(meas.index)
            x, y = meas.logFC, pr
            r_dep, rho_dep = pearsonr(x[dep], y[dep])[0], spearmanr(x[dep], y[dep])[0]
            r_all = pearsonr(x, y)[0]; direction = (np.sign(x[dep]) == np.sign(y[dep])).mean()
            ax = axes[i] if name == "RECIPE" else None
            if ax is None:  # Ribo-seq: numbers only
                stats.append({"species": sp, "method": name, "n_dep": int(dep.sum()), "pearson_dep": r_dep, "spearman_dep": rho_dep,
                              "direction_correct_dep": direction, "n_all": len(meas), "pearson_all": r_all})
                continue
            ax.scatter(x[~dep], y[~dep], s=0.8, color="#d4d3cf", alpha=0.5, linewidths=0, rasterized=True)
            ax.scatter(x[dep], y[dep], s=2.0, color=c, alpha=0.75, linewidths=0, rasterized=True)
            lim = np.nanpercentile(np.abs(np.r_[x, y]), 99.8)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
            ax.axhline(0, color="#cccccc", lw=0.4, zorder=0); ax.axvline(0, color="#cccccc", lw=0.4, zorder=0)
            ax.plot([-lim, lim], [-lim, lim], color=BLACK, lw=0.5, ls="--")
            ax.set_title(SP[sp], loc="left")
            ax.text(0.03, 0.97, f"DEPs ($n$ = {dep.sum():,})\nPearson $r$ = {r_dep:.3f}\nSpearman $r$ = {rho_dep:.3f}\nDirection correct {direction:.0%}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=5.3,
                    bbox={"boxstyle": "square,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85})
            ax.text(0.97, 0.03, f"All proteins: $r$ = {r_all:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=5, color=GREY)
            ax.set_xlabel("Measured log$_2$FC (KD/NC, MS)"); ax.set_ylabel("Predicted log$_2$FC (KD/NC, RECIPE)")
            stats.append({"species": sp, "method": name, "n_dep": int(dep.sum()), "n_dep_down": int((dep & (meas.logFC < 0)).sum()),
                          "n_dep_up": int((dep & (meas.logFC > 0)).sum()), "pearson_dep": r_dep, "spearman_dep": rho_dep,
                          "direction_correct_dep": direction, "n_all": len(meas), "pearson_all": r_all})
    fig.tight_layout(w_pad=1.5)
    save(fig, "FigR8_log2fc_DEP_v2", stats)


# ---------------------------------------------------------------- R9
def fig_r9():
    t = pd.read_csv(BASE0 / "undetected_public_validation_oldppi_20261130/node_table_with_predictions.csv")
    q = t[(t.status == "MS-undetected") & (t.rNC2 > 0)].dropna(subset=["opencell_log2_ibaq"])
    m = t[t.status == "measured (model label)"].dropna(subset=["opencell_log2_ibaq"])
    y = q.opencell_log2_ibaq.to_numpy(); a, b = q.recipe_pred_mean.to_numpy(), q.ribo_log2.to_numpy()
    rng = np.random.default_rng(0); B = 2000; boots = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y)); boots.append((spearmanr(a[i], y[i])[0], spearmanr(b[i], y[i])[0]))
    boots = np.array(boots); dlt = boots[:, 0] - boots[:, 1]
    ceil = spearmanr(m.our_ms_log2, m.opencell_log2_ibaq)[0]
    stats = [{"set": "undetected", "n": len(y), "method": "RECIPE", "spearman": spearmanr(a, y)[0], "pearson": pearsonr(a, y)[0],
              "ci_low": np.percentile(boots[:, 0], 2.5), "ci_high": np.percentile(boots[:, 0], 97.5)},
             {"set": "undetected", "n": len(y), "method": "Ribo-seq", "spearman": spearmanr(b, y)[0], "pearson": pearsonr(b, y)[0],
              "ci_low": np.percentile(boots[:, 1], 2.5), "ci_high": np.percentile(boots[:, 1], 97.5)},
             {"set": "undetected", "n": len(y), "method": "paired difference RECIPE − Ribo-seq", "spearman": spearmanr(a, y)[0] - spearmanr(b, y)[0],
              "ci_low": np.percentile(dlt, 2.5), "ci_high": np.percentile(dlt, 97.5), "p_two_sided_boot": 2 * min((dlt <= 0).mean(), (dlt >= 0).mean())},
             {"set": "measured (ceiling: our MS vs OpenCell)", "n": len(m), "method": "our MS", "spearman": ceil}]
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.3))
    for ax, x, name, c, s in ((axes[0], a, "RECIPE prediction", BLUE, stats[0]), (axes[1], b, "Ribo-seq (log$_2$)", ORANGE, stats[1])):
        ax.scatter(x, y, s=1.5, color=c, alpha=0.35, linewidths=0, rasterized=True)
        ax.set_xlabel(name); ax.set_ylabel("OpenCell log$_2$ iBAQ")
        ax.text(0.03, 0.97, f"Spearman $r$ = {s['spearman']:.3f}\n(95% CI {s['ci_low']:.3f}–{s['ci_high']:.3f})\n"
                f"Pearson $r$ = {s['pearson']:.3f}\n$n$ = {len(y):,}", transform=ax.transAxes, ha="left", va="top", fontsize=5.5,
                    bbox={"boxstyle": "square,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85})
    fig.tight_layout(w_pad=1.5)
    save(fig, "FigR9_undetected_opencell_v2", stats)


# ---------------------------------------------------------------- R10
def fig_r10():
    rng = np.random.default_rng(0); B = 2000
    labels = ["All", "Q1\n(lowest)", "Q2", "Q3", "Q4", "Q5\n(highest)"]
    meth = (("RECIPE", "recipe_KD", BLUE), ("Ribo-seq", "linear_KD", ORANGE))
    stats = []
    for sp in ("human", "mouse"):
        tabs = {s: pd.read_csv(FREEZE / f"{sp}/seed{s}/predictions.csv") for s in SEEDS}
        q = pd.qcut(tabs[SEEDS[0]].ms_abundance_mean, 5, labels=[f"Q{i}" for i in range(1, 6)])
        for si, stratum in enumerate(["All"] + [f"Q{i}" for i in range(1, 6)]):
            per = []
            for s, t in tabs.items():
                mk = (t.split == "test") & ((q == stratum) if stratum != "All" else True)
                per.append((t.loc[mk, "y_true_KD"].to_numpy(), {k: t.loc[mk, c].to_numpy() for k, c, _ in meth}))
            point = {k: {m: np.mean([four(y, p[k])[m] for y, p in per]) for m, _ in METRICS} for k, _, _ in meth}
            bs = {k: {m: [] for m, _ in METRICS} for k, _, _ in meth}
            for _ in range(B):
                acc = {k: {m: [] for m, _ in METRICS} for k, _, _ in meth}
                for y, p in per:
                    i = rng.integers(0, len(y), len(y))
                    for k, _, _ in meth:
                        for m, v in four(y[i], p[k][i]).items():
                            acc[k][m].append(v)
                for k, _, _ in meth:
                    for m, _ in METRICS:
                        bs[k][m].append(np.mean(acc[k][m]))
            for m, _ in METRICS:
                dl = np.array(bs["RECIPE"][m]) - np.array(bs["Ribo-seq"][m])
                for k, _, _ in meth:
                    v = np.array(bs[k][m])
                    stats.append({"species": sp, "stratum": stratum, "metric": m, "method": k, "n_per_seed": int(np.mean([len(y) for y, _ in per])),
                                  "estimate": point[k][m], "ci_low": np.percentile(v, 2.5), "ci_high": np.percentile(v, 97.5)})
                stats.append({"species": sp, "stratum": stratum, "metric": m, "method": "difference RECIPE − Ribo-seq",
                              "estimate": point["RECIPE"][m] - point["Ribo-seq"][m], "ci_low": np.percentile(dl, 2.5),
                              "ci_high": np.percentile(dl, 97.5), "p_two_sided_boot": 2 * min((dl <= 0).mean(), (dl >= 0).mean())})
            print(sp, stratum, "done", flush=True)
    st = pd.DataFrame(stats)
    # within a quintile, R² and cosine mainly reflect the offset of the quintile mean (R² far below 0 for both predictors);
    # they stay in the source table, the panels show the correlations discussed in the text
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2))
    for i, sp in enumerate(("human", "mouse")):
        for j, (m, ylab) in enumerate(METRICS[1:3]):
            ax = axes[2 * i + j]
            for k, (name, _, c) in enumerate(meth):
                s = st[(st.species == sp) & (st.metric == m) & (st.method == name)].set_index("stratum").loc[["All"] + [f"Q{n}" for n in range(1, 6)]]
                x = np.arange(len(s)) + (k - 0.5) * 0.3
                ax.errorbar(x, s.estimate, yerr=[s.estimate - s.ci_low, s.ci_high - s.estimate], fmt="o", ms=2.5, color=c, label=name, **EB)
            ax.axvline(0.5, color="#cccccc", lw=0.5); ax.axhline(0, color="#cccccc", lw=0.4, zorder=0)
            ax.set_ylabel(ylab); ax.set_xticks(range(len(labels)), labels, fontsize=5.5); ax.set_ylim(-0.15, 0.85)
            ax.set_title(f"{SP[sp]}, KD", loc="left", fontsize=6.5)
    axes[0].legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(0, 1.35), ncol=2)
    fig.supxlabel("Independent test proteins: all, and quintiles of measured abundance", fontsize=7)
    fig.tight_layout(w_pad=1.0)
    save(fig, "FigR10_stratified_v2", stats)


# ---------------------------------------------------------------- R16
def fig_r16():
    d = pd.read_csv(BASE / "task_matched_baselines_20261021/baselines_four_metrics_by_seed.csv")
    order = [("recipe", "RECIPE"), ("rna_ribo_linear", "RNA-seq + Ribo-seq (linear)"), ("graphsage_degree_rand", "GraphSAGE, degree-preserving\nrewired graph"),
             ("ribo_plus_neighbor", "Ribo-seq + neighbour mean (linear)"), ("graphsage_no_ppi", "RECIPE without PPI"),
             ("linear", "Ribo-seq (calibrated)"), ("rna_linear", "RNA-seq (calibrated)"), ("ppi_neighbor_mean", "PPI neighbour averaging"),
             ("label_propagation", "Label propagation"), ("te_linear", "Translation efficiency (calibrated)")]
    col = {"recipe": BLUE, "linear": ORANGE}
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 5.0), sharey=True)
    stats = []
    for i, sp in enumerate(("human", "mouse")):
        for j, (m, ylab) in enumerate(METRICS):
            ax = axes[i, j]; yy = np.arange(len(order))[::-1]
            rec = d[(d.species == sp) & (d.method == "recipe")].set_index("seed")[m]
            for y_, (key, _) in zip(yy, order):
                v = d[(d.species == sp) & (d.method == key)].set_index("seed")[m]
                if v.empty:
                    ax.text(0.01, y_, "n/a (no RNA-seq)", va="center", fontsize=5, color=GREY, transform=ax.get_yaxis_transform())
                    continue
                ax.barh(y_, v.mean(), xerr=v.std(ddof=1), color=col.get(key, "#b5b4af"), height=0.7, error_kw=EB)
                ax.scatter(v, np.full(len(v), y_), s=2.5, color=BLACK, zorder=3, linewidths=0)
                p = np.nan if key == "recipe" else ttest_rel(rec.loc[v.index], v).pvalue
                stats.append({"species": sp, "metric": m, "method": key, "mean": v.mean(), "sd": v.std(ddof=1),
                              "recipe_minus_method": rec.mean() - v.mean(), "P_vs_recipe": p, "seeds_recipe_better": int((rec.loc[v.index] > v).sum())})
                ax.text(v.mean() + v.std(ddof=1) + 0.02, y_, f"{v.mean():.3f}", va="center", fontsize=5)
            ax.set_xlim(0, 1.12); ax.set_xlabel(ylab)
            ax.set_yticks(yy, [lab for _, lab in order], fontsize=5.8)
            if j == 0:
                ax.set_title(SP[sp], loc="left", fontweight="bold")
    fig.tight_layout(h_pad=1.2, w_pad=0.6)
    save(fig, "FigR16_baselines_v2", stats)


def fig_r16_norna():
    """R3C6 without the RNA-seq-based baselines (28 Oct, user): RNA-seq, RNA-seq + Ribo-seq and translation efficiency (needs RNA-seq)
    are removed; everything else as fig_r16()."""
    d = pd.read_csv(BASE / "task_matched_baselines_oldppi_orig/baselines_four_metrics_by_seed.csv")
    order = [("recipe", "RECIPE"), ("graphsage_degree_rand", "GraphSAGE, degree-preserving\nrewired graph"),
             ("ribo_plus_neighbor", "Ribo-seq + neighbour mean (linear)"), ("graphsage_no_ppi", "RECIPE without PPI"),
             ("linear", "Ribo-seq (calibrated)"), ("ppi_neighbor_mean", "PPI neighbour averaging"), ("label_propagation", "Label propagation")]
    col = {"recipe": BLUE, "linear": ORANGE}
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.2), sharey=True)
    stats = []
    for i, sp in enumerate(("human", "mouse")):
        for j, (m, ylab) in enumerate(METRICS):
            ax = axes[i, j]; yy = np.arange(len(order))[::-1]
            rec = d[(d.species == sp) & (d.method == "recipe")].set_index("seed")[m]
            for y_, (key, _) in zip(yy, order):
                v = d[(d.species == sp) & (d.method == key)].set_index("seed")[m]
                ax.barh(y_, v.mean(), xerr=v.std(ddof=1), color=col.get(key, "#b5b4af"), height=0.7, error_kw=EB)
                ax.scatter(v, np.full(len(v), y_), s=2.5, color=BLACK, zorder=3, linewidths=0)
                p = np.nan if key == "recipe" else ttest_rel(rec.loc[v.index], v).pvalue
                stats.append({"species": sp, "metric": m, "method": key, "mean": v.mean(), "sd": v.std(ddof=1),
                              "recipe_minus_method": rec.mean() - v.mean(), "P_vs_recipe": p, "seeds_recipe_better": int((rec.loc[v.index] > v).sum())})
                ax.text(v.mean() + v.std(ddof=1) + 0.02, y_, f"{v.mean():.3f}", va="center", fontsize=5)
            ax.set_xlim(0, 1.12); ax.set_xlabel(ylab)
            ax.set_yticks(yy, [lab for _, lab in order], fontsize=5.8)
            if j == 0:
                ax.set_title(SP[sp], loc="left", fontweight="bold")
    fig.tight_layout(h_pad=1.2, w_pad=0.6)
    save(fig, "FigR16_baselines_noRNA", stats)


# ---------------------------------------------------------------- R20
def fig_r20():
    s = pd.read_csv(TAB / "b2_ppiv2/seeds_four_metrics.csv"); ag = pd.read_csv(TAB / "b2_ppiv2/seeds_agreement_four_metrics.csv")
    first = s.get("first_run_collapsed", pd.Series(False, index=s.index)).astype("boolean").fillna(False).astype(bool)
    status = np.where(s.collapsed, "collapsed after restart", np.where(first, "restarted (seed + 1,000)", "first run"))
    cmap = {"first run": BLUE, "restarted (seed + 1,000)": LBLUE, "collapsed after restart": GREY}
    fig = plt.figure(figsize=(7.2, 3.9)); gs = fig.add_gridspec(2, 4, height_ratios=[1, 1])
    ax = fig.add_subplot(gs[0, 0])
    cnt = pd.Series(status).value_counts().reindex(list(cmap)).fillna(0)
    ax.bar(range(3), cnt, color=list(cmap.values()), width=0.7)
    ax.set_xticks(range(3), ["First\nrun", "Restarted\n(+1,000)", "Collapsed\nafter restart"], fontsize=5)
    ax.set_ylabel("Seeds"); ax.set_title(f"Training runs ({len(s)} seeds)", loc="left")
    for i, v in enumerate(cnt):
        ax.text(i, v + 0.15, int(v), ha="center", fontsize=5.5)
    ax = fig.add_subplot(gs[0, 1:3])
    ax.boxplot([ag.overall_r, ag.median_per_gene_r], showfliers=False, widths=0.5, medianprops={"color": BLACK, "lw": 0.8},
               boxprops={"lw": 0.6}, whiskerprops={"lw": 0.6}, capprops={"lw": 0.6})
    for i, c in enumerate(("overall_r", "median_per_gene_r"), start=1):
        ax.scatter(np.random.default_rng(i).normal(i, 0.04, len(ag)), ag[c], s=2, color=BLUE, alpha=0.6, linewidths=0, zorder=3)
    ax.set_xticks([1, 2], ["All values", "Per gene across cells\n(median)"]); ax.set_ylabel("Pearson $r$ between seeds")
    ax.set_title(f"Agreement of predicted single-cell matrices ({len(ag)} seed pairs)", loc="left")
    ax = fig.add_subplot(gs[0, 3])
    ok = ~s.collapsed
    v = s.loc[ok, ["pseudobulk_vs_NC1_test_r", "pseudobulk_vs_NC2_test_r", "pseudobulk_vs_NC3_test_r"]]
    ax.bar(range(3), v.mean(), yerr=v.std(ddof=1), color=BLUE, width=0.6, error_kw=EB)
    for i, c in enumerate(v.columns):
        ax.scatter(np.full(len(v), i), v[c], s=2.5, color=BLACK, zorder=3, linewidths=0)
    ax.set_xticks(range(3), ["NC1", "NC2", "NC3"]); ax.set_ylim(0, 1.05); ax.set_ylabel("Pseudo-bulk Pearson $r$")
    ax.set_title("Pseudo-bulk vs bulk MS", loc="left")
    stats = [{"panel": "status", "status": k, "n": int(n)} for k, n in cnt.items()]
    stats += [{"panel": "agreement", "measure": c, "median": ag[c].median(), "min": ag[c].min(), "max": ag[c].max()} for c in ("overall_r", "median_per_gene_r")]
    for j, (m, ylab) in enumerate(METRICS):
        ax = fig.add_subplot(gs[1, j]); w = s[ok]
        ax.bar(range(len(w)), w[m], color=[cmap[x] for x in status[ok]], width=0.7)
        ax.set_xticks(range(len(w)), w.seed.astype(int), rotation=90, fontsize=5); ax.set_xlabel("Seed"); ax.set_ylabel(ylab)
        ax.set_ylim(0, 1.0)
        stats.append({"panel": "held-out genes", "metric": m, "n_seeds": int(ok.sum()), "mean": w[m].mean(), "sd": w[m].std(ddof=1),
                      "min": w[m].min(), "max": w[m].max()})
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    save(fig, "FigR20_single_cell_seeds_v2", stats)


# ---------------------------------------------------------------- R23
def fig_r23():
    from matplotlib_venn import venn2
    root = BASE / "topn_overlap_venn_20261022"
    tn = pd.read_csv(root / "topn_overlap.csv"); tn = tn[(tn.species == "human") & (tn.setting == "Fig2_moduleB")]
    dp = pd.read_csv(root / "dep_overlap_table.csv").set_index(["setting", "comparison"])
    fig = plt.figure(figsize=(7.2, 2.0)); gs = fig.add_gridspec(1, 6, width_ratios=[1.25, 1.25, 1, 1, 1, 1])
    stats = []
    for j, dr in enumerate(("up", "down")):
        ax = fig.add_subplot(gs[0, j])
        for name, c in (("RECIPE", BLUE), ("Ribo-seq", ORANGE)):
            s = tn[(tn.method == name) & (tn.direction == dr)].sort_values("N")
            ax.plot(range(len(s)), s.overlap_fraction, "-o", color=c, ms=2.5, lw=0.8, label=name)
            stats += [{"panel": f"top-N {dr}", "method": name, "N": n, "overlap_fraction": v} for n, v in zip(s.N, s.overlap_fraction)]
        ax.plot(range(len(s)), s.random_expectation, "--", color=GREY, lw=0.7, label="Random expectation")
        ax.set_xticks(range(len(s)), s.N.astype(int), fontsize=5); ax.set_ylim(0, 0.8)
        ax.set_xlabel("Top-N proteins (limma t)"); ax.set_ylabel("Overlap with measured top-N")
        ax.set_title(f"{'Up' if dr == 'up' else 'Down'}-regulated", loc="left")
        if j == 0:
            ax.legend(frameon=False, fontsize=5, loc="upper left", handlelength=1.5)
    for k, (dr, name, c) in enumerate((("down", "RECIPE", BLUE), ("down", "Ribo-seq", ORANGE), ("up", "RECIPE", BLUE), ("up", "Ribo-seq", ORANGE))):
        ax = fig.add_subplot(gs[0, 2 + k]); r = dp.loc[("human_Fig2_moduleB", f"{name}_{dr}_P")]
        meas, pred, ov = int(r.measured), int(r.predicted), int(r.overlap)
        v = venn2(subsets=(meas - ov, pred - ov, ov), set_labels=("Measured", name), set_colors=("#b5b4af", c), alpha=0.6, ax=ax)
        for t in v.set_labels:
            if t: t.set_fontsize(6)
        for t in v.subset_labels:
            if t: t.set_fontsize(5.5)
        ax.set_title(f"{'Down' if dr == 'down' else 'Up'} DEPs: {name}\nprecision {r.precision:.2f}, recall {r.recall:.2f}\nJaccard {r.jaccard:.2f}", fontsize=5.8)
        stats.append({"panel": f"Venn {dr}", "method": name, "measured": meas, "predicted": pred, "overlap": ov,
                      "precision": r.precision, "recall": r.recall, "jaccard": r.jaccard})
    fig.tight_layout(w_pad=0.5)
    save(fig, "FigR23_topn_venn_v2", stats)

# ---------------------------------------------------------------- R11
def fig_r11():
    M = BASE / "ppi_module_v2_threshold_sweep_ppi-string_v2"
    names = {"withheld_known_edges": "Withheld STRING edges (10%)", "CORUM_complexes": "CORUM complexes", "ligand_receptor": "Ligand–receptor",
             "ligand_receptor_gene_level": "Ligand–receptor", "IntAct_all": "IntAct (all)", "IntAct_miscore_gt_0.4": "IntAct (MI score > 0.4)",
             "BioGRID_HuRI_ENSP": "BioGRID + HuRI", "BioGRID_gene_level": "BioGRID", "BioPlex_293T_APMS": "BioPlex 3.0 (AP-MS)", "HuRI_Y2H": "HuRI (Y2H)"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    stats = []
    for ax, sp in zip(axes, ("human", "mouse")):
        runs = [json.load(open(f))["eval"]["uniform"] for f in sorted(glob.glob(str(M / sp / "q10" / "seed*.json")))]
        keys = list(runs[0])
        for i, k in enumerate(keys):
            for j, (neg, col, lab) in enumerate((("uniform", "#b5b4af", "Uniform negatives"), ("degree_matched", BLUE, "Degree-matched negatives"))):
                v = np.array([r[k][neg]["auroc"] for r in runs]); y = i + (-0.2 if j == 0 else 0.2)
                ax.barh(y, v.mean(), xerr=v.std(ddof=1), height=0.38, color=col, label=lab if i == 0 else None, error_kw=EB)
                ax.scatter(v, np.full(len(v), y), s=2.5, color=BLACK, zorder=3, linewidths=0)
                ax.text(max(v.mean() + v.std(ddof=1), 0.5) + 0.01, y, f"{v.mean():.2f}", va="center", fontsize=5)
                stats.append({"species": sp, "set": k, "negatives": neg, "n_pos": runs[0][k]["uniform"]["n_pos"], "auroc_mean": v.mean(),
                              "auroc_sd": v.std(ddof=1), "n_runs": len(v)})
        ax.axvline(0.5, ls="--", color=BLACK, lw=0.5)
        ax.set_yticks(range(len(keys)), [f"{names.get(k, k)} (n = {runs[0][k]['uniform']['n_pos']:,})" for k in keys], fontsize=5.5)
        ax.invert_yaxis(); ax.set_xlim(0.3, 1.0); ax.set_xlabel("AUROC (10 negatives per positive)")
        ax.set_title(SP[sp], loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.5, rect=(0, 0, 1, 0.92)); fig.legend(h, l, frameon=False, fontsize=6, loc="upper left", ncol=2, bbox_to_anchor=(0.05, 1.0))
    save(fig, "FigR11_moduleC_v2", stats)


FIGS = {"R1": fig_r1, "R1db": fig_r1db, "R1ch": fig_r1ch, "R5": fig_r5, "R6": fig_r6, "R8": fig_r8, "R8dep": fig_r8dep, "R9": fig_r9, "R10": fig_r10, "R16": fig_r16, "R16noRNA": fig_r16_norna, "R20": fig_r20, "R23": fig_r23, "R11": fig_r11}
for w in sys.argv[2:]:
    FIGS[w]()
