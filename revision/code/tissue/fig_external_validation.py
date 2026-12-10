"""7 Dec (user: figure of the three external validations). Reads the eval outputs (never recomputes):
  brain : results/tissue_ribomap/s0_v2/eval (RIBOmap mouse brain vs Sharma 2015 acutely isolated cell types; 182 test genes)
  HeLa  : results/tissue_ribomap_hela/cv5/eval (RIBOmap HeLa-FUCCI vs Herr 2020 G1 / S / G2M; 387 test genes, 5-fold CV)
  embryo: results/tissue_riboitp_embryo/cv5/eval (Ribo-ITP oocytes / embryos vs Kakihara 2025 stages; 731 test genes, 5-fold CV)
Rows = datasets; columns: (a) per-state protein abundance r (log levels, test genes) per state; (b) between-state differences
(values centred across states per gene; pooled Pearson r) with the bootstrap 95% CI of RECIPE minus raw translatome; (c) marker
proteins (most state-specific measured proteins) -> one-sided Mann-Whitney -log10 P. RECIPE = mean over 3 phase-2 seeds, whiskers
= seed range. Colours: default validated categorical palette (blue, orange, aqua, yellow) + marker shapes + legend.
Outputs deliverables_round2/revised_figures/External_validation/{FigExt_validation.pdf,.png,FigExt_validation_table.csv}"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
SB = Path("/lustre10/scratch/luyingsu/recipe/revision/server_b"); OUT = SB / "deliverables_round2/revised_figures/External_validation"; OUT.mkdir(parents=True, exist_ok=True)
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 7,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
TXT, GRID = "#191919", "#e6e6e6"
import os  # noqa: E402
# 7 Dec: PHASE0=sametissue (default; phase 0 = bulk RECIPE trained on same-tissue Ribo-seq + proteome) or original (C18-4 / HEK293T phase 0)
VARIANT = os.environ.get("PHASE0", "sametissue")
RUNS_ALL = {"original": {"brain": "tissue_ribomap/s0_v2/eval", "hela": "tissue_ribomap_hela/cv5_gencode/eval", "embryo": "tissue_riboitp_embryo/cv5/eval"},
            "sametissue": {"brain": "tissue_ribomap/s0_p42brain/eval", "hela": "tissue_ribomap_hela/cv5_sametissue/eval", "embryo": "tissue_riboitp_embryo/cv5_sametissue/eval"}}
RUNS = RUNS_ALL[VARIANT]; SUF = "" if VARIANT == "sametissue" else "_originalphase0"
M = [("RNA", "#f2a600", "s"), ("translatome", "#257de0", "o"), ("RECIPE", "#f47230", "D"), ("RECIPE no head", "#00b894", "^")]
DS = [
    {"name": "Mouse brain · cell types\nRIBOmap vs isolated-cell proteome", "dir": RUNS["brain"], "filt": {"truth": "isolated", "genes": "test"},
     "raw": "RIBOmap (raw)", "rna": "STARmap RNA", "states": ["Astrocyte", "Microglia", "Neuron", "Oligodendrocyte"], "slabel": ["Astro", "Micro", "Neuron", "Oligo"],
     "spec": "specificity_r_pooled", "boot": {"truth": "isolated"}, "mk_state": "type", "mk_p": "P_markers_higher", "mk_filt": {"truth": "isolated"}},
    {"name": "HeLa · cell-cycle phase\nRIBOmap vs FUCCI-sorted proteome", "dir": RUNS["hela"], "filt": {},
     "raw": "RIBOmap (raw)", "rna": "STARmap RNA", "states": ["G1", "S", "G2M"], "slabel": ["G1", "S", "G2/M"], "spec": "phase_spec_r_pooled",
     "boot": {}, "mk_state": "set", "mk_p": "P", "mk_filt": {}},
    {"name": "Mouse oocyte / embryo · stage\nRibo-ITP vs stage proteome", "dir": RUNS["embryo"], "filt": {},
     "raw": "Ribo-ITP (raw)", "rna": "RNA-seq", "states": ["GV", "MII", "1cell", "2cell", "4cell", "8cell"], "slabel": ["GV", "MII", "1C", "2C", "4C", "8C"],
     "spec": "stage_spec_r_pooled", "boot": {}, "mk_state": "set", "mk_p": "P", "mk_filt": {}},
]
def sel(df, f):
    for k, v in f.items(): df = df[df[k] == v]
    return df
def method_rows(mt, d):
    seeds = mt[mt.method.str.startswith("RECIPE seed")]
    return {"RNA": mt[mt.method == d["rna"]], "translatome": mt[mt.method == d["raw"]], "RECIPE": seeds, "RECIPE no head": mt[mt.method == "RECIPE no head"]}
fig, axes = plt.subplots(3, 3, figsize=(7.4, 7.0), gridspec_kw={"width_ratios": [1.35, 0.9, 1.1]}); table = []
for i, d in enumerate(DS):
    E = SB / "results" / d["dir"]; mt = sel(pd.read_csv(E / "metrics.csv"), d["filt"]); bs = sel(pd.read_csv(E / "bootstrap.csv"), d["boot"])
    mk = sel(pd.read_csv(E / "markers.csv"), d["mk_filt"]); MR = method_rows(mt, d); n = int(mt.n_genes.iloc[0])
    # (a) per-state abundance
    ax = axes[i, 0]; x = np.arange(len(d["states"]))
    for j, (nm, col, mkr) in enumerate(M):
        v = MR[nm][[f"level_r_{s}" for s in d["states"]]].to_numpy(float); mean = v.mean(0); off = (j - 1.5) * 0.09
        ax.plot(x + off, mean, color=col, lw=1.2, marker=mkr, ms=4.5, mec="white", mew=0.6, label=nm, zorder=3)
        if len(v) > 1: ax.vlines(x + off, v.min(0), v.max(0), color=col, lw=1.0, zorder=2)
        for s, val in zip(d["states"], mean): table.append({"dataset": d["name"].split("\n")[0], "panel": "a abundance r", "state": s, "method": nm, "value": round(float(val), 4)})
    ax.set_xticks(x, d["slabel"]); ax.set_ylabel("Abundance r (per state)"); ax.set_ylim(0, 0.7)
    ax.set_title(f"{d['name']}\n{n} held-out genes", fontsize=6.5, loc="left", color=TXT)
    # (b) differences between states
    ax = axes[i, 1]
    for j, (nm, col, mkr) in enumerate(M):
        v = MR[nm][d["spec"]].to_numpy(float); ax.plot([v.mean()], [j], marker=mkr, color=col, ms=6, mec="white", mew=0.6, ls="none", zorder=3)
        if len(v) > 1: ax.hlines(j, v.min(), v.max(), color=col, lw=1.2, zorder=2)
        ax.text(v.mean(), j + 0.32, f"{v.mean():.2f}", ha="center", va="bottom", fontsize=5.5, color=TXT)
        table.append({"dataset": d["name"].split("\n")[0], "panel": "b difference r", "state": "pooled", "method": nm, "value": round(float(v.mean()), 4)})
    rec = bs[bs.method.str.startswith("RECIPE seed")]; nh = bs[bs.method == "RECIPE no head"]
    ax.text(0.98, 0.02, f"RECIPE − translatome: {rec.diff_mean.mean():+.2f} [{rec.ci_low.mean():+.2f}, {rec.ci_high.mean():+.2f}]\n"
            f"no head − translatome: {nh.diff_mean.iloc[0]:+.2f} [{nh.ci_low.iloc[0]:+.2f}, {nh.ci_high.iloc[0]:+.2f}]",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5, color="#666666") if False else ax.set_title(
        f"Δr vs translatome [95% CI]\nRECIPE {rec.diff_mean.mean():+.2f} [{rec.ci_low.mean():+.2f}, {rec.ci_high.mean():+.2f}]\n"
        f"no head {nh.diff_mean.iloc[0]:+.2f} [{nh.ci_low.iloc[0]:+.2f}, {nh.ci_high.iloc[0]:+.2f}]", fontsize=5.5, color="#666666", loc="left")
    ax.set_yticks(range(len(M)), [m[0] for m in M]); ax.set_ylim(-0.9, len(M) - 0.2); ax.set_xlim(0, 0.5); ax.invert_yaxis()
    ax.set_xlabel("Between-state difference r"); ax.axvline(0, color="#666666", lw=0.5)
    # (c) markers
    ax = axes[i, 2]; sets = list(dict.fromkeys(mk[d["mk_state"]])); xs = np.arange(len(sets))
    lab = {s: s.replace("G2M-G1 top30 ", "G2/M ").replace("8cell-GV top30 ", "8C vs GV ").replace("Oligodendrocyte", "Oligo").replace("Astrocyte", "Astro").replace("Microglia", "Micro") for s in sets}
    for j, (nm, col, mkr) in enumerate(M):
        rows = mk[mk.method.isin([d["rna"]] if nm == "RNA" else [d["raw"]] if nm == "translatome" else ["RECIPE no head"] if nm == "RECIPE no head" else
                                 [m for m in mk.method.unique() if m.startswith("RECIPE seed")])]
        v = np.array([[-np.log10(r[d["mk_p"]]) for _, r in rows[rows[d["mk_state"]] == s].iterrows()] for s in sets]); off = (j - 1.5) * 0.12
        ax.plot(xs + off, v.mean(1), marker=mkr, color=col, ms=4.5, mec="white", mew=0.6, ls="none", zorder=3)
        if v.shape[1] > 1: ax.vlines(xs + off, v.min(1), v.max(1), color=col, lw=1.0, zorder=2)
        for s, val in zip(sets, v.mean(1)): table.append({"dataset": d["name"].split("\n")[0], "panel": "c marker -log10 P", "state": s, "method": nm, "value": round(float(val), 3)})
    ax.axhline(-np.log10(0.05), color="#666666", lw=0.6, ls="--"); ax.text(len(sets) - 0.5, -np.log10(0.05) + 0.1, "P = 0.05", fontsize=5, color="#666666", ha="right")
    ax.set_xticks(xs, [lab[s] for s in sets], fontsize=6); ax.set_ylabel("Marker proteins −log$_{10}$ P")
    for a in axes[i]:
        a.spines[["top", "right"]].set_visible(False); a.grid(axis="y" if a is not axes[i, 1] else "x", color=GRID, lw=0.5, zorder=0); a.set_axisbelow(True)
for a, t in zip(axes[0], ("a  Protein abundance within each state", "b  Differences between states", "c  State-specific proteins")):
    a.annotate(t, xy=(0, 1.32), xycoords="axes fraction", fontsize=7.5, fontweight="bold", color=TXT)
h = [plt.Line2D([], [], color=c, marker=m, ms=5, mec="white", lw=1.2, label=n) for n, c, m in M]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.03, 1, 1))
for ext in ("pdf", "png"): fig.savefig(OUT / f"FigExt_validation{SUF}.{ext}", dpi=300, bbox_inches="tight")
pd.DataFrame(table).to_csv(OUT / f"FigExt_validation{SUF}_table.csv", index=False); print("saved", OUT)
