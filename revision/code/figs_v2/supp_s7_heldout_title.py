"""T18 (14 Dec): Supplementary Fig. S7 with the panel-b title changed from "... for Unmeasured Proteins" to "... for Held-out Proteins"
(R2 C4: the letter states that the panel titles of S7 were changed). Graphics of S7_ab_v3_sctseeds/S7.pdf unchanged; only that text span is
removed (text-only redaction) and re-set in Liberation Sans (Arial metric clone) at the same size, colour, baseline and centre. The legend text
below the panels is the published caption and is not changed here (the manuscript legend is edited separately).
Usage: supp_s7_heldout_title.py IN_PDF OUT_DIR"""
import sys
from pathlib import Path
import fitz

IN, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=False)
FONT = "/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts/LiberationSans-Regular.ttf"
OLD, NEW = "Predicted Protein Abundance for Unmeasured Proteins", "Predicted Protein Abundance for Held-out Proteins"
doc = fitz.open(IN); page = doc[0]
spans = [s for b in page.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"] if s["text"].strip() == OLD]
assert len(spans) == 1, len(spans)
s = spans[0]; r = fitz.Rect(s["bbox"]); size = s["size"]; c = s["color"]; rgb = ((c >> 16) & 255, (c >> 8) & 255, c & 255)
page.add_redact_annot(r)
page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE, text=fitz.PDF_REDACT_TEXT_REMOVE)
page.insert_font(fontname="libsans", fontfile=FONT)
w = fitz.Font(fontfile=FONT).text_length(NEW, fontsize=size)
page.insert_text(((r.x0 + r.x1) / 2 - w / 2, s["origin"][1]), NEW, fontname="libsans", fontsize=size, color=tuple(v / 255 for v in rgb))
doc.save(OUT / "S7.pdf"); doc[0].get_pixmap(dpi=200).save(str(OUT / "S7.png"))
left = [t for t in page.get_text().splitlines() if "Unmeasured Proteins" in t]; assert not left, left
print("->", OUT / "S7.pdf")
