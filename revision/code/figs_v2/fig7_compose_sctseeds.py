"""T18 (1 Dec, user: "先用这个, 按着我之前的图的风格大小出figure7"): revised Figure 7 a-f composed exactly like the previous overview
(rebuttal_v9/figs/Fig7/Fig7_af_overview.pdf: page 727.75 x 360.46 pt; placements read from its form XObjects), with
  a-d = rebuttal_v9/figs/Fig7_sctseeds (fig7_panels_v9_sctseeds.py: a/c RECIPE seeds 0 5 12 1105 1, b/d seeds 0-4),
  e, f, legend = rebuttal_v9/figs/Fig7 (unchanged: Figure 6 chain scold_s15, stage-2 seeds 0 8 12 24 48).
Panels are copied as vectors (no rasterising), same sizes and positions. Output folder (new): OUT_DIR, with the single panels, the
composite Fig7.pdf / Fig7.png and the statistics tables.
Usage: fig7_compose_sctseeds.py OUT_DIR"""
import shutil, sys
from pathlib import Path
import fitz

F = Path("/scratch/luyingsu/recipe/revision/server_b/deliverables_round2/rebuttal_v9/figs")
NEW, OLD = F / "Fig7_sctseeds", F / "Fig7"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
W, H = 727.7496337890625, 360.4615478515625
# (file, scale, tx, ty) from the previous overview (PDF coordinates, origin bottom-left)
PLACE = [(NEW / "Fig7a.pdf", 1.0, 2.67188, 195.23078), (NEW / "Fig7b.pdf", 1.0213, 242.7279, 195.23078),
         (NEW / "Fig7c.pdf", 1.0, 487.83827, 195.23078), (NEW / "Fig7d.pdf", 1.0213, 0.1447, 30.0),
         (OLD / "Fig7e.pdf", 1.0, 245.25508, 30.0), (OLD / "Fig7f.pdf", 1.0, 485.1664, 30.00001),
         (OLD / "Fig7_legend.pdf", 0.90229, 60.7843, 2.0)]
doc = fitz.open(); page = doc.new_page(width=W, height=H)
for f, s, tx, ty in PLACE:
    r = fitz.open(f)[0].rect
    page.show_pdf_page(fitz.Rect(tx, H - ty - s * r.height, tx + s * r.width, H - ty), fitz.open(f), 0)
    shutil.copy(f, OUT / f.name)
for t in ("Fig7abcd_stats.csv", "Fig7abcd_RECIPE_values.csv"):
    shutil.copy(NEW / t, OUT / t)
for t in ("Fig7ef_stats.csv", "Fig7ef_RECIPE_runs.csv"):
    shutil.copy(OLD / t, OUT / t)
doc.save(OUT / "Fig7.pdf", garbage=4, deflate=True)
page.get_pixmap(dpi=300).save(OUT / "Fig7.png")
print("saved", OUT / "Fig7.pdf")
