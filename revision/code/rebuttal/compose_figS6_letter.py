"""12 Dec: Supplementary Fig. S6 on one Letter-width page (7.5 in wide), panels placed 1:1 as vectors (no scaling, 7 pt text kept).
Layout: a (RECIPE cell cycle) | b (scRibo-seq cell cycle) on row 1; c (Arg) row 2; d (Leu) row 3. Panel letters 8 pt bold.
Usage: compose_figS6_letter.py PANEL_DIR OUT_PDF"""
import sys
from pathlib import Path
import fitz

D, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.parent.mkdir(parents=True, exist_ok=True)
PT = 72.0; W = 7.5 * PT; GAP = 0.12 * PT; LAB = 0.18 * PT
src = {p: fitz.open(D / f"FigS6{p}.pdf") for p in "abcd"}
rect = {p: src[p][0].rect for p in "abcd"}
h1 = max(rect["a"].height, rect["b"].height)
H = LAB + h1 + GAP + LAB + rect["c"].height + GAP + LAB + rect["d"].height
doc = fitz.open(); page = doc.new_page(width=W, height=H)
FONT = "/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts/LiberationSans-Bold.ttf"
page.insert_font(fontname="arialb", fontfile=FONT)


def put(p, x, y):
    r = rect[p]; page.show_pdf_page(fitz.Rect(x, y, x + r.width, y + r.height), src[p], 0)
    page.insert_text((x, y - 0.04 * PT), p, fontname="arialb", fontsize=8)


x_b = W / 2 + 0.1 * PT
put("a", 0.15 * PT, LAB); put("b", x_b, LAB)
y = LAB + h1 + GAP + LAB; put("c", (W - rect["c"].width) / 2, y)
y += rect["c"].height + GAP + LAB; put("d", (W - rect["d"].width) / 2, y)
doc.save(OUT); print(OUT, f"{W / PT:.2f} x {H / PT:.2f} in")
doc[0].get_pixmap(dpi=200).save(str(OUT).replace(".pdf", "_preview.png"))
