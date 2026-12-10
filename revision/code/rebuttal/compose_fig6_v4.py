"""8 Dec: draft of the new Figure 6 (one page) from panel PDFs. a 293T pseudo-bulk (split 6, representative); b UMAP of predicted
single-cell proteome (brain, all cells); c 4x4 predicted vs measured cell-type matrix; d brain leave-one-cell-type-out, training genes
(known); e same, test genes (unknown); f clustered heatmap; g spatial maps (cell types + 4 proteins); h/i scRNA-seq (unchanged).
Usage: compose_fig6_v4.py OUT_PDF"""
import sys
from pathlib import Path
import fitz
RF = Path("/lustre10/scratch/luyingsu/recipe/revision/server_b/deliverables_round2/revised_figures")
import os; A, L, X, S, F = RF / "Fig6a_alt_r4L1_split6_seed15", RF / os.environ.get("FIG6_DE", "Fig6_brain_r5_loo"), RF / "Fig6_brain_r5_extra", RF / "Fig6_brain_r5_spatial", RF / "Fig6_final_r4L1_split10_seed15"
T = ["Astrocyte", "Microglia", "Neuron", "Oligodendrocyte"]
doc = fitz.open(); W, H = 612, 792; pg = doc.new_page(width=W, height=H)
def put(f, x, y, h=None, w=None):
    d = fitz.open(f); r = d[0].rect; ar = r.width / r.height
    if h is None: h = w / ar
    if w is None: w = h * ar
    pg.show_pdf_page(fitz.Rect(x, y, x + w, y + h), d, 0); return x + w, y + h
def lab(c, x, y): pg.insert_text((x, y), c, fontname="hebo", fontsize=11)
x0, y = 30, 30
lab("a", x0, y + 8); x, _ = put(A / "Fig6a_all.pdf", x0 + 8, y, h=125); x, _ = put(A / "Fig6a_unmeasured.pdf", x, y, h=125)
lab("b", x + 4, y + 8); x, _ = put(X / "Fig6e4_umap.pdf", x + 12, y + 4, h=118)
lab("c", x + 4, y + 8); put(X / "Fig6e1_celltype_matrix.pdf", x + 12, y + 4, h=118)
y += 135; lab("d", x0, y + 8); x = x0 + 8
for t in T: x, _ = put(L / f"Fig6b_known_{t}.pdf", x, y, h=108)
xh = x + 6; lab("f", xh, y + 8); put(X / "Fig6e3_heatmap.pdf", xh + 10, y, h=226)
y += 116; lab("e", x0, y + 8); x = x0 + 8
for t in T: x, _ = put(L / f"Fig6c_unknown_{t}.pdf", x, y, h=108)
y += 118; lab("g", x0, y + 8); x, _ = put(S / "Fig6f1_spatial_celltypes.pdf", x0 + 8, y + 10, h=110); put(S / "Fig6f2_spatial_proteins.pdf", x + 6, y, h=150)
y += 160; lab("h", x0, y + 8); x, _ = put(F / "Fig6d_SVEC.pdf", x0 + 8, y, h=112); x, _ = put(F / "Fig6d_C10.pdf", x, y, h=112)
lab("i", x + 6, y + 8); x, _ = put(F / "Fig6e_SVEC_to_C10_unseen.pdf", x + 16, y, h=112); put(F / "Fig6e_C10_to_SVEC_unseen.pdf", x, y, h=112)
doc.save(sys.argv[1], garbage=4, deflate=True); fitz.open(sys.argv[1])[0].get_pixmap(dpi=170).save(sys.argv[1].replace(".pdf", "_preview.png")); print("bottom y", y + 112)
