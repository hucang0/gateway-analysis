"""Fig. 1 (a, b): the original hand-drawn artwork, with the label "EMT" corrected to "MET" (the "fix" of the file
name). Run before fig1_principle_workflow_v2.py, which embeds the result (run.py runs them in this order).

Input: <artwork_dir>/fig_principle.png (paths.yaml key artwork_dir; the painting is not part of the repository and is
identified by its SHA-256, asserted below).

Only the two occurrences of the word change: the subtitle "(e.g., EMT to iPSC)" and the basin label "EMT State".
"EMT" -> "MET" uses the same three letters, so the E and M glyph tiles are swapped inside each word (cut points in
the background gaps between letters), and the three seams of each word are cross-faded over a few pixels in both
directions. The T and every other pixel of the painting are untouched. Glyph column bounds were measured from the
image (dark-pixel column runs); they are asserted below so a different input fails loudly.
Output: <figures_dir>/fig1ab_principle_MET.png at the original resolution, plus before/after crops
(<work_dir>/figures/notes/).
Run: python analysis/figures/fig1ab_met_fix.py (or analysis/figures/run.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import hashlib

import numpy as np
from PIL import Image

import style as S

SRC = P.ARTWORK / "fig_principle.png"
SRC_SHA = "d34fb7ff7c32d157f7ba6662c62fcf8933047aa8d486ce25592bd18ac764fbdd"
OUT_PNG = S.OUT / "fig1ab_principle_MET.png"
CROPS = P.out("figures") / "notes"

# (name, rows y0..y1, cut points c0 < c1 < c2): segment [c0,c1) holds "E", [c1,c2) holds "M"; both cut in gaps.
WORDS = [
    ("subtitle", 112, 210, (564, 615, 679), {"E": (569, 609), "M": (620, 675), "T0": 682}),
    ("basin", 771, 841, (273, 322, 381), {"E": (278, 318), "M": (327, 377), "T0": 384}),
]
FEATHER = 3


def lum(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def check_bounds(a, y0, y1, cuts, thr):
    """Every dark column in the word band must fall strictly inside a segment, never on a cut point."""
    band = lum(a[y0:y1].astype(float)) < thr
    cols = np.where(band.sum(0) > 0)[0]
    c0, c1, c2 = cuts
    for c in (c0, c1, c2):
        near = cols[(cols >= c - 2) & (cols <= c + 2)]
        assert near.size == 0, (c, near)
    e = cols[(cols > c0) & (cols < c1)]
    m = cols[(cols > c1) & (cols < c2)]
    assert e.size > 25 and m.size > 35, (e.size, m.size)
    return (int(e.min()), int(e.max())), (int(m.min()), int(m.max()))


def swap(a, y0, y1, c0, c1, c2, f=FEATHER):
    """Return a copy of a with columns [c0,c2) in rows [y0,y1) rearranged as [c1,c2) + [c0,c1), seams feathered."""
    out = a.copy().astype(float)
    src = a.astype(float)
    wB = c2 - c1
    new = np.concatenate([src[y0:y1, c1:c2], src[y0:y1, c0:c1]], axis=1)
    out[y0:y1, c0:c2] = new
    # seam 1 (left context | B), seam 2 (B | A), seam 3 (A | right context): cross-fade 2f columns
    seams = [
        (c0, src[y0:y1, c0 - f:c0 + f], src[y0:y1, c1 - f:c1 + f]),           # left ctx -> start of B
        (c0 + wB, src[y0:y1, c2 - f:c2 + f], src[y0:y1, c0 - f:c0 + f]),      # end of B -> start of A
        (c2, src[y0:y1, c1 - f:c1 + f], src[y0:y1, c2 - f:c2 + f]),           # end of A -> right ctx
    ]
    ramp = np.linspace(0, 1, 2 * f)[None, :, None]
    for x, left, right in seams:
        out[y0:y1, x - f:x + f] = (1 - ramp) * left + ramp * right
    # vertical feather against the untouched rows above and below
    for k in range(f):
        w = (k + 1) / (f + 1)
        out[y0 + k, c0 - f:c2 + f] = w * out[y0 + k, c0 - f:c2 + f] + (1 - w) * src[y0 + k, c0 - f:c2 + f]
        out[y1 - 1 - k, c0 - f:c2 + f] = (w * out[y1 - 1 - k, c0 - f:c2 + f]
                                          + (1 - w) * src[y1 - 1 - k, c0 - f:c2 + f])
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def main():
    """Check the input painting, swap the E and M glyph tiles of both words, write the corrected painting and crops."""
    raw = SRC.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SRC_SHA, "fig_principle.png changed"
    im = Image.open(SRC)
    assert im.size == (2816, 1504) and im.mode == "RGBA"
    a = np.asarray(im).copy()
    before = a.copy()
    # dark-pixel luminance thresholds: 90 for the subtitle, 50 for the basin label
    print("subtitle glyphs E, M:", check_bounds(a, 110, 210, WORDS[0][3], 90))
    print("basin glyphs E, M:", check_bounds(a, 778, 834, WORDS[1][3], 50))
    for name, y0, y1, (c0, c1, c2), _ in WORDS:
        a = swap(a, y0, y1, c0, c1, c2)
    Image.fromarray(a, "RGBA").save(OUT_PNG, optimize=True)
    changed = np.argwhere(np.any(a != before, axis=2))
    print("changed pixels:", len(changed), "bbox y", changed[:, 0].min(), changed[:, 0].max(),
          "x", changed[:, 1].min(), changed[:, 1].max())
    # before/after crops (2x nearest-neighbour zoom of each label)
    CROPS.mkdir(parents=True, exist_ok=True)
    for name, box in (("subtitle", (330, 100, 1080, 220)), ("basin", (200, 740, 470, 870))):
        b0 = Image.fromarray(before, "RGBA").crop(box)
        b1 = Image.fromarray(a, "RGBA").crop(box)
        w, h = b0.size
        sheet = Image.new("RGBA", (w, 2 * h + 6), (255, 255, 255, 255))
        sheet.paste(b0, (0, 0))
        sheet.paste(b1, (0, h + 6))
        sheet = sheet.resize((w * 2, (2 * h + 6) * 2), Image.NEAREST)
        sheet.save(CROPS / f"fig1ab_met_{name}_before_after.png")
    print(OUT_PNG)


if __name__ == "__main__":
    main()
