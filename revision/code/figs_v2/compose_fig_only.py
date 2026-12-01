# T18 copy (29 Nov): one figure page (argv[3], default 6) from panel folder RF = argv[1] (contains Fig<n>/), output argv[2]/Fig<n>.pdf. Otherwise identical to compose_main_figures_oldppi_orig3.py.
# T18 copy (9 Nov, user): mouse Fig. 2 seed 15 (inputs *_oldppi_orig3; moduleA_fig3_orig2 unchanged). Otherwise identical to compose_main_figures_oldppi_orig2.py.
# T18 copy (9 Nov, user): Fig. 2 human 10 / mouse 10, Fig. 3 human 8 (published) / mouse 14; inputs *_oldppi_orig3. Otherwise identical to compose_main_figures_oldppi_orig.py.
# T18 copy (9 Nov, user): published pausing columns; Fig. 2 Module B and Fig. 3 Module A both human seed 12 / mouse seed 7 (inputs *_oldppi_orig3). Otherwise identical to compose_main_figures_oldppi_nckd.py.
# T18 copy (8 Nov, user): Fig. 2 = Module B human seed 2 (relabelled pausing) / mouse seed 0; Fig. 3 = Module A human 9 / mouse 13 (old PPI); inputs *_oldppi_nckd.
# T18 copy (8 Nov, user): Figure 2 model human seed 3, mouse seed 0 (inputs *_oldppi_nckd); otherwise identical to compose_main_figures_oldppi.py.
# T18 copy (7 Nov): Figures 2 and 5 from revised_figures_oldppi (old unknown PPI; Fig. 2 Module B seed 3; Fig. 5 Module C add, seed 3, panel d/i PENDING), Figures 3, 4, 6, 7 from revised_figures (unchanged).
"""[T17 copy of code/rebuttal/compose_main_figures.py: only the REV table changed (2 Nov)]
Assembled Figures 1-7 (31 Oct), one page each, laid out as in recipe_main.pdf: the published figure area of each page is the base; every
panel that has a revised PDF in deliverables_round2/revised_figures/Fig<n>/ replaces the published panel (the published content of that
region is redacted, the revised PDF is placed in it keeping its aspect ratio, and the panel letter is redrawn); panels without a revised
version stay as published. The panel regions are derived from the bold panel letters of the page: from the letter to the next letter on the
same row (or the right margin) and to the next letter below that overlaps it (or the caption).
Outputs (OUT_DIR): Fig<n>.pdf (one page each), RECIPE_Figures_1-7.pdf (all), RECIPE_Figures_1-7_marked.pdf (panels still as published
outlined in orange, for checking), panels_status.csv.
Usage: compose_fig6_only.py RF OUT_DIR"""
import re, sys
from pathlib import Path
import fitz
import pandas as pd

ROOT = Path("/scratch/luyingsu/recipe"); RF = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
MAIN = fitz.open(ROOT / "recipe_main.pdf")
FIG = int(sys.argv[3]) if len(sys.argv) > 3 else 6; PAGES = {FIG: {1: 4, 2: 5, 3: 7, 4: 9, 5: 11, 6: 12, 7: 15}[FIG]}
# revised panels: letter -> list of PDFs and how to arrange them inside the region ("h" side by side, "v" stacked)
REV = {   # T17 (Nibi, 2 Nov): all revised panels of Figures 2-7; 4e (network drawn outside Python) and 7g/h (split mismatch) stay published
    2: {k: ("h", [f"Fig2/Fig2{k}.pdf"]) for k in "abcdefghij"},
    3: {k: ("h", [f"Fig3/Fig3{k}.pdf"]) for k in "abcdefghij"},
    4: {k: ("h", [f"Fig4/Fig4{k}.pdf"]) for k in "abcdf"},
    5: {k: ("h", [f"Fig5/Fig5{k}.pdf"]) for k in "abcdefghij"},
    6: {"a": ("v", ["Fig6/Fig6a_all.pdf", "Fig6/Fig6a_unmeasured.pdf"]),
        "b": ("h", ["Fig6/Fig6b_pred.pdf", "Fig6/Fig6b_bulk.pdf", "Fig6/Fig6b_ribo.pdf"]),
        "c": ("h", ["Fig6/Fig6c_pred.pdf", "Fig6/Fig6c_bulk.pdf", "Fig6/Fig6c_ribo.pdf"]),
        "d": ("h", ["Fig6/Fig6d_SVEC.pdf", "Fig6/Fig6d_C10.pdf"]),
        "e": ("h", ["Fig6/Fig6e_SVEC_to_C10_unseen.pdf", "Fig6/Fig6e_C10_to_SVEC_unseen.pdf"])},
    7: {k: ("h", [f"../revised_figures/Fig7/Fig7{k}.pdf"]) for k in "abcdef"},
}

_R = fitz.Rect
_FIG23 = {"a": _R(76, 92, 205, 218), "b": _R(205, 92, 376, 218), "c": _R(376, 92, 548, 218), "d": _R(76, 218, 376, 329),
          "e": _R(376, 218, 548, 329), "f": _R(76, 329, 205, 456), "g": _R(205, 329, 376, 456), "h": _R(376, 329, 548, 456),
          "i": _R(76, 456, 376, 582), "j": _R(376, 456, 548, 582)}
# panel regions (page coordinates of recipe_main.pdf), read from the page layout; used instead of the automatic ones
REGION = {2: _FIG23, 3: _FIG23,
          5: {"a": _R(72, 95, 229, 224), "c": _R(229, 95, 383, 224), "e": _R(383, 95, 548, 352), "b": _R(70, 224, 229, 352),
              "d": _R(229, 224, 383, 352), "f": _R(72, 352, 229, 479), "h": _R(229, 352, 384, 479), "j": _R(384, 352, 548, 628),
              "g": _R(70, 479, 230, 628), "i": _R(230, 479, 384, 628)},
          6: {"a": _R(72, 188, 190, 423), "b": _R(190, 188, 548, 305), "c": _R(190, 305, 548, 423), "d": _R(72, 423, 314, 546),
              "e": _R(314, 423, 548, 546)},
          7: {"a": _R(76, 68, 313, 182), "b": _R(313, 68, 548, 182), "c": _R(76, 196, 313, 313), "d": _R(313, 196, 548, 313),
              "e": _R(76, 313, 313, 429), "f": _R(313, 313, 548, 429), "g": _R(76, 429, 313, 562), "h": _R(313, 429, 548, 562)}}


def caption_y(page, n):
    for b in page.get_text("blocks"):
        if re.match(rf"Fig\.\s*{n}\b", b[4].strip()):
            return b[1]
    return page.rect.height - 60


def labels(page, ymax):
    out = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                t = s["text"].strip()
                if re.fullmatch(r"[a-l]", t) and ("Bold" in s["font"] or s["flags"] & 16) and s["size"] > 7.5 and s["bbox"][1] < ymax:
                    out.append((t, s["bbox"][0], s["bbox"][1], s["size"], s["origin"]))
    return out


def regions(labs, ymax, xmax=548):
    reg = {}
    for t, x, y, *_ in labs:
        right = [x2 for _, x2, y2, *_ in labs if abs(y2 - y) < 15 and x2 > x + 5]
        x1 = min(right) - 2 if right else xmax
        below = [y2 for _, x2, y2, *_ in labs if y2 > y + 15 and x2 < x1 - 5 and (x2 >= x - 5)]
        below += [y2 for _, x2, y2, *_ in labs if y2 > y + 15 and x2 < x - 5 and any(abs(y2 - y3) < 15 and x3 > x - 5 and x3 < x1 for _, x3, y3, *_ in labs)]
        y1 = min(below) - 3 if below else ymax - 4
        reg[t] = fitz.Rect(x - 1, y - 1, x1, y1)
    return reg


def place(page, rect, files, mode):
    docs = [fitz.open(f) for f in files]
    sizes = [d[0].rect for d in docs]
    inner = fitz.Rect(rect.x0 + 8, rect.y0 + 2, rect.x1 - 2, rect.y1 - 2)
    if mode == "h":
        tot = sum(s.width / s.height for s in sizes); h = min(inner.height, inner.width / tot); x = inner.x0 + (inner.width - h * tot) / 2
        for d, s in zip(docs, sizes):
            w = h * s.width / s.height; page.show_pdf_page(fitz.Rect(x, inner.y0, x + w, inner.y0 + h), d, 0); x += w
    else:
        tot = sum(s.height / s.width for s in sizes); w = min(inner.width, inner.height / tot); y = inner.y0; x = inner.x0 + (inner.width - w) / 2
        for d, s in zip(docs, sizes):
            h = w * s.height / s.width; page.show_pdf_page(fitz.Rect(x, y, x + w, y + h), d, 0); y += h


allpages, marked, status = fitz.open(), fitz.open(), []
for n, pg in PAGES.items():
    tmp = fitz.open(); tmp.insert_pdf(MAIN, from_page=pg - 1, to_page=pg - 1); page = tmp[0]
    cy = caption_y(page, n); labs = labels(page, cy); reg = regions(labs, cy); reg.update(REGION.get(n, {}))
    done = {}
    for t, (mode, rel) in REV.get(n, {}).items():
        files = [RF / f for f in rel]
        if t in reg and all(f.exists() for f in files):
            page.add_redact_annot(reg[t], fill=(1, 1, 1)); done[t] = files
    if done:
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED, text=fitz.PDF_REDACT_TEXT_REMOVE)
        for t, files in done.items():
            mode = REV[n][t][0]; place(page, reg[t], files, mode)
            lab = next(l for l in labs if l[0] == t); d0 = fitz.open(files[0])[0]
            own = any(w[4] == t and w[0] < 0.15 * d0.rect.width and w[1] < 0.15 * d0.rect.height for w in d0.get_text("words"))
            if not own:  # redraw the panel letter unless the revised PDF carries its own
                page.insert_text(lab[4], t, fontname="hebo", fontsize=lab[3])
    top = {6: 182}.get(n, min([l[2] for l in labs], default=60) - 30)  # Fig. 6: text of the page directly above the panels
    clip = fitz.Rect(40, max(30, top), 572, cy - 2)
    for t, _, _, *_ in labs:
        status.append({"figure": n, "panel": t, "status": "revised" if t in done else "as published"})
    out = fitz.open(); op = out.new_page(width=clip.width, height=clip.height); op.show_pdf_page(op.rect, tmp, 0, clip=clip)
    out.save(OUT / f"Fig{n}.pdf", garbage=4, deflate=True)
    allpages.insert_pdf(out)
    mk = fitz.open(); mk.insert_pdf(out); mp = mk[0]
    for t, r in reg.items():
        if t not in done:
            mp.draw_rect(fitz.Rect(r.x0 - clip.x0, r.y0 - clip.y0, r.x1 - clip.x0, r.y1 - clip.y0), color=(1, 0.5, 0), width=1.2, dashes="[3 2] 0")
    marked.insert_pdf(mk)
pass
pass
print(pd.DataFrame(status).to_string(index=False))
