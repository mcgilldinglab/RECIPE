"""9 Dec: final layout of Figure 6 (user: a 293T + brain cell types known / unknown + scRNA-seq).
a  HEK293T single-cell Ribo-seq, pseudo-bulk prediction vs bulk proteome (all / unmeasured genes; split 6 = representative split)
b  mouse brain RIBOmap, own-type design, training genes (known) per cell type
c  same, test genes (unmeasured)
d  scRNA-seq (nanoSPINS) within-condition, e  cross-condition (SCRNA_DIR; gene-level split rerun when available)
Usage (env A_DIR, BC_DIR, SCRNA_DIR): compose_fig6_v6.py OUT_PDF"""
import os, sys
from pathlib import Path
import fitz
RF = Path("/lustre10/scratch/luyingsu/recipe/revision/server_b/deliverables_round2/revised_figures")
A = RF / os.environ.get("A_DIR", "Fig6a_alt_r4L1_split6_seed15"); BC = RF / os.environ.get("BC_DIR", "Fig6_brain_r5_own_style"); SC = RF / os.environ.get("SCRNA_DIR", "Fig6_final_r4L1_split10_seed15")
T = ["Astrocyte", "Microglia", "Neuron", "Oligodendrocyte"]
doc = fitz.open(); W, H = 612, 792; pg = doc.new_page(width=W, height=H)
def size(f): r = fitz.open(f)[0].rect; return r.width / r.height
def put(f, x, y, h): w = h * size(f); pg.show_pdf_page(fitz.Rect(x, y, x + w, y + h), fitz.open(f), 0); return x + w
def lab(c, x, y): pg.insert_text((x, y + 9), c, fontname="hebo", fontsize=12)
def row(files, y, h, x0=48, x1=592, mingap=8):
    h = min(h, (x1 - x0 - mingap * (len(files) - 1)) / sum(size(f) for f in files))  # 10 Dec: shrink to fit the page width
    tot = sum(size(f) * h for f in files); gap = max(0, (x1 - x0 - tot) / max(len(files) - 1, 1)); x = x0
    for f in files: x = put(f, x, y, h) + gap
L, y = 34, 36
if os.environ.get("LAYOUT", "v6") == "v6b":  # 10 Dec (user): brain known row removed; a / b brain unmeasured / c, d scRNA-seq
    lab("a", L, y); row([A / "Fig6a_all.pdf", A / "Fig6a_unmeasured.pdf"], y, 215, 80, 560); y += 232
    lab("b", L, y); row([BC / f"Fig6c_unknown_{t}.pdf" for t in T], y, 150, 48, 586); y += 165
    lab("c", L, y); row([SC / "Fig6d_SVEC.pdf", SC / "Fig6d_C10.pdf"], y, 140, 48, 306)
    lab("d", 318, y); row([SC / "Fig6e_SVEC_to_C10_unseen.pdf", SC / "Fig6e_C10_to_SVEC_unseen.pdf"], y, 140, 330, 586); y += 155
else:
    lab("a", L, y); row([A / "Fig6a_all.pdf", A / "Fig6a_unmeasured.pdf"], y, 200, 80, 560); y += 214
    lab("b", L, y); row([BC / f"Fig6b_known_{t}.pdf" for t in T], y, 138, 48, 600); y += 150
    lab("c", L, y); row([BC / f"Fig6c_unknown_{t}.pdf" for t in T], y, 138, 48, 600); y += 156
    lab("d", L, y); row([SC / "Fig6d_SVEC.pdf", SC / "Fig6d_C10.pdf"], y, 128, 48, 312)
    lab("e", 318, y); row([SC / "Fig6e_SVEC_to_C10_unseen.pdf", SC / "Fig6e_C10_to_SVEC_unseen.pdf"], y, 128, 330, 586); y += 142
doc.save(sys.argv[1], garbage=4, deflate=True); fitz.open(sys.argv[1])[0].get_pixmap(dpi=170).save(sys.argv[1].replace(".pdf", "_preview.png")); print("bottom y", y)
