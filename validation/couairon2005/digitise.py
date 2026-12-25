"""Digitise the curves of Couairon et al. 2005 from the bitmaps embedded in the PDF.

    pdfimages -png docs/articles/C05_Couairon2005_PRB71_125435.pdf <dir>/c
    python digitise.py <dir>            -> article_curves.npz

A panel is located by its frame (longest dark rows and columns); the curve is the
largest connected dark component inside it. Accuracy: about 1 pixel, i.e. 2-3 %
on the logarithmic axes of Figs. 8-9.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).parent


def frames(dark, min_width, min_height):
    """(x0, x1, y0, y1) of every axes box."""
    boxes = []
    rows = [y for y in range(dark.shape[0]) if longest_run(dark[y])[0] >= min_width]
    rows = merge(rows)
    for top, bottom in zip(rows, rows[1:]):
        if bottom - top < min_height:
            continue
        _, x0, x1 = longest_run(dark[top])
        boxes.append((x0, x1, top, bottom))
    return boxes


def longest_run(line):
    padded = np.concatenate([[0], line.astype(int), [0]])
    edges = np.flatnonzero(np.diff(padded))
    if not len(edges):
        return 0, 0, 0
    starts, ends = edges[::2], edges[1::2]
    k = np.argmax(ends - starts)
    return ends[k] - starts[k], starts[k], ends[k] - 1


def merge(rows, gap=6):
    out = []
    for y in rows:
        if not out or y - out[-1] > gap:
            out.append(y)
    return out


def curve(dark, box, margin=5, top=False):
    """Pixel curve (x, y) of the longest line; its upper edge if ``top``."""
    x0, x1, y0, y1 = box
    inside = dark[y0 + margin:y1 - margin, x0 + margin:x1 - margin]
    labels, n = ndimage.label(inside, structure=np.ones((3, 3)))
    widths = [np.ptp(np.nonzero(labels == i)[1]) for i in range(1, n + 1)]
    mask = labels == 1 + int(np.argmax(widths))
    xs = np.flatnonzero(mask.any(axis=0))
    pick = (lambda y: y.min() + 1) if top else np.mean
    ys = np.array([pick(np.nonzero(mask[:, x])[0]) for x in xs])
    return xs + x0 + margin, ys + y0 + margin


def to_axes(px, py, box, xlim, ylim, logy=True, logx=False):
    x0, x1, y0, y1 = box
    fx, fy = (px - x0) / (x1 - x0), (y1 - py) / (y1 - y0)
    scale = lambda f, lim, log: (lim[0] * (lim[1] / lim[0]) ** f if log
                                 else lim[0] + f * (lim[1] - lim[0]))
    return scale(fx, xlim, logx), scale(fy, ylim, logy)


def main(folder):
    folder = Path(folder)
    load = lambda i: np.array(Image.open(folder / f"c-{i:03d}.png").convert("L")) < 128
    out = {}
    energies = ["0.25", "0.45", "0.625", "0.85", "1.1", "1.25"]
    # y limits read from the decade ticks: 108.7 px per decade (Fig. 8), 99.5 (Fig. 9)
    for name, image, ylim in (("intensity", 7, (3.0e11, 1e14)),
                              ("density", 8, (9.1e17, 8.03e20))):
        dark = load(image)
        boxes = frames(dark, 300, 200)
        assert len(boxes) == 6
        for energy, box in zip(energies, boxes):
            x, y = to_axes(*curve(dark, box), box, (0, 150), ylim)
            out[f"{name}_{energy}_z"], out[f"{name}_{energy}"] = x, y

    # Fig. 10, electron density with avalanche (solid) at z = 57 um, 1 uJ
    dark, box = load(9), (95, 648, 19, 223)
    x, y = curve(dark, box, top=True)
    out["fig10_t"], out["fig10_density"] = to_axes(x, y, box, (-300, 300), (1e13, 1e21))
    # Fig. 12, total loss (solid) at 1.1 uJ: 0.1 at row 73.6, 42 px per decade
    dark, box = load(11), (85, 727, 19, 158)
    x, y = curve(dark, box, top=True)
    out["fig12_z"] = (x - 85) / (727 - 85) * 150
    out["fig12_loss"] = 10 ** (-1 - (y - 73.6) / 42.0)
    # Fig. 5 (transmission): solid line between its cross markers
    dark, box = load(4), (80, 729, 10, 368)
    x, y = curve(dark, box)
    out["fig5_energy"], out["fig5_transmission"] = to_axes(x, y, box, (1e-2, 1e2), (0.1, 1),
                                                           logx=True)
    np.savez(HERE / "article_curves.npz", **out)


if __name__ == "__main__":
    main(sys.argv[1])
