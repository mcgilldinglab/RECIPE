"""T18 copy (14 Dec, user: no specific seed in figures or text): panel titles without the seed number; data and settings unchanged.
T18 copy (30 Nov, letter v9): Supplementary Fig. S16 (RRHO maps of Figure 2 with statistics) drawn from the RRHO matrices of the final Figure 2
(results/r2c2_rrho_oldppi_nbsl20_h12m7_oldorient: rrho_hypermat_oldorient.R, Module B nbsl human seed 12 / mouse seed 7, two-sided RRHO,
measured = limma on three KD vs three NC MS replicates, predicted = limma on the median-aligned per-replicate predictions; lists ranked by logFC
(KD - NC) increasing, so the NC end is at the origin, as in Figure 2c/h; 100 permutations). Same palette as r2c2_rrho_user_oldppi_orig3.R and the
same matrix orientation as fig2_oldstyle.py (imshow(h.T, origin='lower')). Minimal new plotting script (the R script ranks from the KD end and
recomputes RRHO). Usage: s16_rrho_stats_v9.py OUT_DIR"""
import sys
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
RR = Path("/scratch/luyingsu/recipe/revision/server_b/results/r2c2_rrho_oldppi_nbsl20_h12m7_oldorient")
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"]})
pal = LinearSegmentedColormap.from_list("rrho", ["#A9D2E0", "#99BED2", "#C88ABE", "#D384CA"], N=100)
st = pd.read_csv(RR / "rrho_oldorient_stats.csv").set_index("species")
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), gridspec_kw={"wspace": 0.45}); rows = []
for ax, (sp, title, seed) in zip(axes, (("human", "Human (HEK293T)", 12), ("mouse", "Mouse (C18-4)", 7))):
    h = pd.read_csv(RR / f"{sp}_rrho_hypermat_NCorigin.csv").to_numpy(float); s = st.loc[sp]
    im = ax.imshow(h.T, origin="lower", cmap=pal, aspect="auto", extent=(0, 1, 0, 1), vmin=0, vmax=np.nanmax(h))
    ax.set_xticks([0, 1], ["NC", "KD"]); ax.set_yticks([0, 1], ["NC", "KD"])
    ax.set_xlabel("Rank in measured data (MS)"); ax.set_ylabel("Rank in predicted data (RECIPE)")
    ax.set_title(f"{title}, Figure 2 model", fontsize=11)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("Overlap significance (−log$_{10}$ $P$)")
    p = "< 0.01" if s.perm_P_max == 0 else f"= {s.perm_P_max:.2g}"
    ax.text(0.02, 0.98, f"n = {int(s.n):,}; step = {int(s.stepsize)}\nmax −log$_{{10}}$ $P$ = {s['max']:.0f}\npermutation $P$ {p} ({int(s.n_perm)} perm.)",
            transform=ax.transAxes, va="top", fontsize=8.5)
    rows.append({"species": sp, "seed": seed, "n": int(s.n), "stepsize": int(s.stepsize), "max_minus_log10P": s["max"], "min": s["min"],
                 "max_at_measured_from_NC": int(s.max_at_top_measured_from_NC), "max_at_predicted_from_NC": int(s.max_at_top_predicted_from_NC),
                 "perm_P_max": s.perm_P_max, "n_perm": int(s.n_perm)})
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"FigS16_RRHO_fig2.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
pd.DataFrame(rows).to_csv(OUT / "FigS16_RRHO_stats.csv", index=False); print(pd.DataFrame(rows).to_string(index=False))
