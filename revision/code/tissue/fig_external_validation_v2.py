"""7 Dec (user: update the external validation figure after the same-tissue phase 0 runs, the additional pre-specified truths (A) and the
better-input datasets (B)). Summary figure over all external validations; reads eval outputs and ceilings only (never recomputes).
Entries (dataset / truth -> eval directory); PHASE0=sametissue (default) uses the same-tissue phase 0 runs where they exist:
  brain   RIBOmap mouse brain, 4 cell types    / Sharma 2015 isolated cells
  HeLa    RIBOmap HeLa-FUCCI, G1 / S / G2M     / Herr 2020 (TMT)  and  Aviner 2015 (LFQ)
  embryo  Ribo-ITP oocytes / embryos, 6 stages / Kakihara 2025     and  Zhu 2025 (5 stages, no GV)
  sperm   Ribo-seq of purified spermatogenic cells (Wang 2020), 3 stages / Li 2022 TMT        (phase 0 = C18-4; no same-tissue bulk)
  HSPC    160-cell Ribo-seq of sorted bone-marrow progenitors (Wang 2025), 6 types / Zaro 2020 (phase 0 = C18-4)
(a) abundance r: mean over states (whiskers = range over states) for RNA, raw translatome, RECIPE (mean of 3 seeds), RECIPE no head;
    grey bar = training-label proteome used as the predictor (abundance ceiling for a pooled predictor).
(b) between-state r (pooled Pearson of state-centred values); grey bar = split-half replicate agreement of the truth proteome
    (results/external_ceiling/ceiling_between.csv); text = RECIPE minus raw translatome, bootstrap 95% CI.
Colours: validated categorical palette slots 1-4 (blue, orange, aqua, yellow) + marker shapes + legend; ceilings in neutral grey.
Outputs deliverables_round2/revised_figures/External_validation/FigExt_validation_v2{,_originalphase0}.{pdf,png} + _table.csv"""
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
SB = Path("/lustre10/scratch/luyingsu/recipe/revision/server_b"); RS = SB / "results"; OUT = SB / "deliverables_round2/revised_figures/External_validation"; OUT.mkdir(parents=True, exist_ok=True)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 7,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
TXT, GRID, CEIL = "#191919", "#e6e6e6", "#9c9c9c"
VAR = os.environ.get("PHASE0", "sametissue"); SUF = "" if VAR == "sametissue" else "_originalphase0"
RUN = {"sametissue": {"brain": "tissue_ribomap/s0_p42brain", "hela": "tissue_ribomap_hela/cv5_sametissue", "embryo": "tissue_riboitp_embryo/cv5_sametissue"},
       "original": {"brain": "tissue_ribomap/s0_v2", "hela": "tissue_ribomap_hela/cv5_gencode", "embryo": "tissue_riboitp_embryo/cv5"}}[VAR]
RSUF = os.environ.get("RUN_SUFFIX", "")  # 8 Dec: e.g. _r4 = runs with the revised single-cell code (head_mode gene, DEV_SMOOTH=none); output name gets the suffix
RUN = {k: v + RSUF for k, v in RUN.items()}; SUF += RSUF
HSPC_DIR = os.environ.get("HSPC_RUN", "hspc_wang2025/cv5" + RSUF)
E = [  # label, eval dir, filter, raw / rna method names, states, between-state column, ceiling_between truth key
    ("Mouse brain · 4 cell types\nRIBOmap vs Sharma 2015", f"{RUN['brain']}/eval", {"truth": "isolated", "genes": "test"}, "RIBOmap (raw)", "STARmap RNA",
     ["Astrocyte", "Microglia", "Neuron", "Oligodendrocyte"], "specificity_r_pooled", "brain / Sharma 2015 isolated", {"truth": "isolated"}),
    ("HeLa · cell-cycle phase\nRIBOmap vs Herr 2020", f"{RUN['hela']}/eval", {}, "RIBOmap (raw)", "STARmap RNA", ["G1", "S", "G2M"], "phase_spec_r_pooled",
     "HeLa / Herr 2020 TMT", {}),
    ("HeLa · cell-cycle phase\nRIBOmap vs Aviner 2015", f"{RUN['hela']}/eval_aviner2015", {}, "RIBOmap (raw)", "STARmap RNA", ["G1", "S", "G2M"],
     "phase_spec_r_pooled", "HeLa / Aviner 2015 LFQ", {}),
    ("Mouse oocyte / embryo · stage\nRibo-ITP vs Kakihara 2025", f"{RUN['embryo']}/eval", {}, "Ribo-ITP (raw)", "RNA-seq",
     ["GV", "MII", "1cell", "2cell", "4cell", "8cell"], "stage_spec_r_pooled", "embryo / Kakihara 2025 LFQ", {}),
    ("Mouse oocyte / embryo · stage\nRibo-ITP vs Zhu 2025", f"{RUN['embryo']}/eval_zhu2025", {}, "Ribo-ITP (raw)", "RNA-seq",
     ["MII", "1cell", "2cell", "4cell", "8cell"], "stage_spec_r_pooled", "embryo / Zhu 2025 DIA", {}),
    ("Spermatogenesis · 3 stages\nRibo-seq (Wang 2020) vs Li 2022", f"sperm_wang2020/cv5{RSUF}/eval", {}, "Ribo-seq (raw)", "RNA-seq",
     ["Spermatocyte", "Round", "Elongated"], "stage_spec_r_pooled", "sperm / Li 2022 TMT (group 1 vs 2)", {}),
    ("Haematopoiesis · 6 progenitors\n160-cell Ribo-seq (Wang 2025) vs Zaro 2020", f"{HSPC_DIR}/eval", {}, "Ribo-seq (raw)", "RNA-seq",
     ["LT.HSC", "MPP", "CLP", "CMP", "GMP", "MEP"], "stage_spec_r_pooled", "HSPC / Zaro 2020", {}),
]
M = [("RNA", "#f2a600", "s"), ("Translatome (input)", "#257de0", "o"), ("RECIPE", "#f47230", "D"), ("RECIPE no head", "#00b894", "^")]
CB = pd.read_csv(RS / "external_ceiling/ceiling_between.csv").set_index("truth").split_half_between_state_r
def sel(df, f):
    for k, v in f.items(): df = df[df[k] == v]
    return df
rows, table, skipped = [], [], []
for lab, d, filt, raw, rna, states, spec, ckey, bfilt in E:
    if not (RS / d / "metrics.csv").exists(): skipped.append(lab.split("\n")[0] + " (" + d + ")"); continue
    mt = sel(pd.read_csv(RS / d / "metrics.csv"), filt); bs = sel(pd.read_csv(RS / d / "bootstrap.csv"), bfilt)
    grp = {"RNA": mt[mt.method == rna], "Translatome (input)": mt[mt.method == raw], "RECIPE": mt[mt.method.str.startswith("RECIPE seed")],
           "RECIPE no head": mt[mt.method == "RECIPE no head"], "ceiling": mt[mt.method == "Label proteome (ceiling)"]}
    lv = {k: g[[f"level_r_{s}" for s in states]].to_numpy(float).mean(0) if len(g) else None for k, g in grp.items()}
    sp_ = {k: float(g[spec].astype(float).mean()) if len(g) else np.nan for k, g in grp.items()}
    rec = bs[bs.method.str.startswith("RECIPE seed")]
    rows.append({"label": lab, "n": int(mt.n_genes.iloc[0]), "lv": lv, "sp": sp_, "cb": float(CB.get(ckey, np.nan)),
                 "diff": (rec.diff_mean.mean(), rec.ci_low.mean(), rec.ci_high.mean())})
    for k in lv:
        if lv[k] is not None:
            table.append({"entry": lab.replace("\n", " | "), "method": k, "abundance_r_mean": round(float(lv[k].mean()), 4), "abundance_r_min": round(float(lv[k].min()), 4),
                          "abundance_r_max": round(float(lv[k].max()), 4), "between_state_r": round(sp_[k], 4) if np.isfinite(sp_[k]) else None, "n_test_genes": rows[-1]["n"]})
    table.append({"entry": lab.replace("\n", " | "), "method": "truth split-half (between-state ceiling)", "between_state_r": rows[-1]["cb"], "n_test_genes": rows[-1]["n"]})
    table.append({"entry": lab.replace("\n", " | "), "method": "RECIPE - translatome (bootstrap)", "between_state_r": round(rec.diff_mean.mean(), 4),
                  "ci_low": round(rec.ci_low.mean(), 4), "ci_high": round(rec.ci_high.mean(), 4)})
n = len(rows); fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.62 * n + 1.1), gridspec_kw={"width_ratios": [1, 1.15]}, sharey=True)
y = np.arange(n)[::-1]
for ax, key in zip(axes, ("lv", "sp")):
    for i, r in enumerate(rows):
        c = r["lv"]["ceiling"].mean() if key == "lv" and r["lv"]["ceiling"] is not None else (r["cb"] if key == "sp" else np.nan)
        if np.isfinite(c): ax.plot([c, c], [y[i] - 0.36, y[i] + 0.36], color=CEIL, lw=2.2, solid_capstyle="butt", zorder=1)
        for j, (nm, col, mk) in enumerate(M):
            off = (1.5 - j) * 0.16
            if key == "lv":
                v = r["lv"][nm]
                if v is None: continue
                ax.hlines(y[i] + off, v.min(), v.max(), color=col, lw=1.0, zorder=2); ax.plot(v.mean(), y[i] + off, marker=mk, color=col, ms=4.5, mec="white", mew=0.6, ls="none", zorder=3)
            else:
                v = r["sp"][nm]
                if np.isfinite(v): ax.plot(v, y[i] + off, marker=mk, color=col, ms=4.5, mec="white", mew=0.6, ls="none", zorder=3)
        if key == "sp":
            dm, lo, hi = r["diff"]; ax.text(1.02, y[i], f"{dm:+.2f}\n[{lo:+.2f}, {hi:+.2f}]", transform=ax.get_yaxis_transform(), fontsize=5.5, va="center", ha="left",
                                            color=TXT if (lo > 0 or hi < 0) else "#666666", fontweight="bold" if (lo > 0 or hi < 0) else "normal")
    ax.set_xlim(-0.1 if key == "sp" else 0, 1.0); ax.axvline(0, color="#666666", lw=0.5); ax.grid(axis="x", color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for yy in y[:-1] - 0.5: ax.axhline(yy, color=GRID, lw=0.5)
axes[0].set_yticks(y, [f"{r['label']}\n{r['n']} held-out genes" for r in rows], fontsize=6); axes[0].set_ylim(-0.6, n - 0.4)
axes[0].set_xlabel("Abundance r (mean over states; bar = range)"); axes[1].set_xlabel("Between-state difference r")
axes[0].set_title("a  Abundance within each state", loc="left", fontsize=7.5, fontweight="bold", color=TXT)
axes[1].set_title("b  Differences between states", loc="left", fontsize=7.5, fontweight="bold", color=TXT)
axes[1].text(1.02, 1.0, "RECIPE − input\n[95% CI]", transform=axes[1].transAxes, fontsize=5.5, va="bottom", ha="left", color="#666666")
h = [plt.Line2D([], [], color=c, marker=m, ms=5, mec="white", lw=0, label=nm) for nm, c, m in M] + \
    [plt.Line2D([], [], color=CEIL, lw=2.2, label="Ceiling: (a) training-label proteome as predictor; (b) truth split-half agreement")]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.06, 0.93, 1))
for ext in ("pdf", "png"): fig.savefig(OUT / f"FigExt_validation_v2{SUF}.{ext}", dpi=300, bbox_inches="tight")
pd.DataFrame(table).to_csv(OUT / f"FigExt_validation_v2{SUF}_table.csv", index=False)
print("saved", OUT, "| entries", n, "| skipped (no eval yet):", skipped)
