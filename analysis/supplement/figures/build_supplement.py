"""Assemble and compile one PDF of the twelve figS<n> figures (title page, then one figure + caption per page):
<figures_dir>/supplementary_figures.pdf. The paper does not use this PDF; it places the same figure files as
Extended Data figures with captions in the manuscript.

For each N in 1..12: uses <figures_dir>/supp/figS<N>_*.pdf (written by the figS<N>_*.py scripts) and
captions/S<N>.tex. A missing caption file is created with a one-line placeholder caption; a figure without a PDF
gets a marked placeholder page (\\suppplaceholder) with its caption. Figure height on the page is the figure's own
height (<= 175 mm), so captions keep their size. After compiling, the text of each page is checked so that every
figure sits on its own page; the exit code is 1 if not.

Inputs not shipped with the repository: the LaTeX driver supplementary_figures.tex and captions/S<N>.tex, read from
<work_dir>/supplement/figures/ (the captions are part of the manuscript). External tools: latexmk with pdflatex,
and pdfinfo / pdftotext (poppler-utils).
Writes <work_dir>/supplement/figures/figure_list.tex, build/ (LaTeX output) and the PDF above.
Usage: nice python build_supplement.py
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

SUPP = P.out("supplement/figures")
FIG = P.FIGURES / "supp"
BUILD = SUPP / "build"
PKG = P.FIGURES / "supplementary_figures.pdf"
TEXT_HEIGHT_MM = 297 - 2 * 0.75 * 25.4   # A4 page height minus 0.75-inch top and bottom margins


def pdf_height_mm(pdf):
    """Page (height, width) of a one-page PDF in mm, read with pdfinfo."""
    out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
    w, h = map(float, re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", out).groups())
    return h * 25.4 / 72, w * 25.4 / 72


lines = []
status = {}
for n in range(1, 13):
    cap = SUPP / "captions" / f"S{n}.tex"
    if not cap.exists():
        cap.write_text(f"\\textbf{{Supplementary Fig.~S{n}.}} PLACEHOLDER: no caption was produced.\n")
    pdfs = sorted(FIG.glob(f"figS{n}_*.pdf"))
    if len(pdfs) > 1:
        sys.exit(f"more than one PDF for S{n}: {[p.name for p in pdfs]}")
    if pdfs:
        h, w = pdf_height_mm(pdfs[0])
        # figure height as a share of the text height at 179.5 mm width, capped so that the caption fits below
        frac = min(h * (179.5 / w) / TEXT_HEIGHT_MM, 0.66)
        lines.append(f"\\suppfig{{{n}}}{{{pdfs[0].name}}}{{{frac:.3f}}}")
        status[n] = pdfs[0].name
    else:
        lines.append(f"\\suppplaceholder{{{n}}}{{No figure could be built from stored results; see caption.}}")
        status[n] = "PLACEHOLDER"
(SUPP / "figure_list.tex").write_text("\n".join(lines) + "\n")

BUILD.mkdir(exist_ok=True)
r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", f"-outdir={BUILD}",
                    "supplementary_figures.tex"], cwd=SUPP, capture_output=True, text=True)
if r.returncode != 0:
    print(r.stdout[-3000:])
    sys.exit("latexmk failed")
PKG.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(BUILD / "supplementary_figures.pdf", PKG)

# one figure per page: page k+1 must carry the caption head of S<k>, and only that one
txt = subprocess.run(["pdftotext", str(PKG), "-"], capture_output=True, text=True).stdout
pages = txt.split("\f")
pages = [p for p in pages if p.strip()]
print(f"{PKG}: {len(pages)} pages")
ok = len(pages) == 13
for n in range(1, 13):
    heads = [i for i, p in enumerate(pages) if re.search(rf"Supplementary Fig\.\s*S{n}\.", p)]
    good = heads == [n]
    ok &= good
    print(f"  S{n:<2d} {status[n]:<45s} caption head on page(s) {[i + 1 for i in heads]} {'ok' if good else 'CHECK'}")
log = (BUILD / "supplementary_figures.log").read_text(errors="ignore")
for m in re.finditer(r"(Overfull \\vbox.*|LaTeX Warning:.*)", log):
    print("  ", m.group(0)[:160])
sys.exit(0 if ok else 1)
