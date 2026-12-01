# T18 copy (30 Nov, letter v9): GO tables of the final Figure 2 (human 12 / mouse 7, mouse GO, matched N), output rebuttal_v9/figs/S29. Otherwise identical to go_topk_venn.py.
"""T18 (11 Nov, user: R5.M2 point 2 figure as Venn diagrams of the top-10 and top-20 pathways). Same inputs as go_topk_backtoback.py:
g:Profiler GO:MF tables of the measured and predicted down-regulated DEPs (matched N, g:SCS, annotated background) of revised Figure 2
(human seed 10, mouse seed 15; revised_figures_oldppi_orig3/Fig2/{d,i}_go_mf_{real,predicted}_down.csv). Top K = the K terms with the
smallest adjusted P on each side; area-proportional Venn; one-sided hypergeometric P over all terms tested in either analysis.
Panels: a human top 10, b human top 20, c mouse top 10, d mouse top 20. Output: rebuttal_v8/result/R5C2_topk_venn (new folder)."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib_venn import venn2
import pandas as pd
from scipy.stats import hypergeom

OUT = Path("/scratch/luyingsu/recipe/revision/server_b/deliverables_round2/rebuttal_v9/figs/S29"); OUT.mkdir(parents=True, exist_ok=False)  # v2: overlap colour
F = Path("/scratch/luyingsu/recipe/revision/server_b/deliverables_round2/revised_figures_oldppi_nbsl20_h12m7_mouseGO_oldstyle/Fig2")
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 7})
GREEN, BLUE = "#9DBF8E", "#8DB8CF"
fig, axes = plt.subplots(2, 2, figsize=(4.6, 4.4)); rows, terms = [], []
for i, (p, sp, title) in enumerate((("d", "human", "HEK293T"), ("i", "mouse", "C18-4"))):
    r = pd.read_csv(F / f"{p}_go_mf_real_down.csv").sort_values("p_value"); q = pd.read_csv(F / f"{p}_go_mf_predicted_down.csv").sort_values("p_value")
    bg = len(set(r.native) | set(q.native)); name = dict(zip(r.native, r.name)) | dict(zip(q.native, q.name))
    for j, K in enumerate((10, 20)):
        tr, tq = set(r.native[:K]), set(q.native[:K]); k = len(tr & tq); P = hypergeom.sf(k - 1, bg, K, K)
        ax = axes[i, j]; v = venn2([tr, tq], set_labels=("Measured (MS)", "Predicted (RECIPE)"), set_colors=(GREEN, BLUE), alpha=0.8, ax=ax)
        v.get_patch_by_id("11") and v.get_patch_by_id("11").set_color("#95BCB0")  # v2: muted overlap instead of the alpha blend
        for t in v.set_labels: t and t.set_fontsize(7)
        for t in v.subset_labels: t and t.set_fontsize(8)
        mm, ee = f"{P:.1e}".split("e")
        ax.set_title(f"{title}, top {K} GO:MF terms\n{k} of {K} shared, " + rf"$P$ = {mm} × 10$^{{{int(ee)}}}$", fontsize=7.5)
        ax.text(-0.05, 1.08, "abcd"[2 * i + j], transform=ax.transAxes, fontsize=11, fontweight="bold")
        rows.append({"species": sp, "K": K, "shared": k, "background": bg, "P_hypergeom": P})
        terms += [{"species": sp, "K": K, "term": t, "name": name[t], "measured_topK": t in tr, "predicted_topK": t in tq} for t in sorted(tr | tq)]
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"FigR5C2_topk_venn.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
pd.DataFrame(terms).to_csv(OUT / "topk_terms.csv", index=False); S = pd.DataFrame(rows); S.to_csv(OUT / "summary.csv", index=False); print(S.to_string(index=False))
