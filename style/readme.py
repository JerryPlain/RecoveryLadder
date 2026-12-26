"""README figure style: the project homepage's type, sized for GitHub's text column.

Text is Source Serif 4, vendored in ``style/fonts`` under the SIL Open Font License
(``style/fonts/OFL.txt``), so no font has to be installed. Figures are 8.4 in wide and saved
at 220 dpi, about 2.2x the ~830 px README column, as PNG (shown) and PDF.

    from style.readme import C, W, apply, save
    apply()
    fig, ax = plt.subplots(figsize=(W, 3.9))
    save(fig, "docs/assets/results")          # -> results.png + results.pdf

The diagram helpers (``canvas``, ``card``, ``picture``, ``arrow``) draw on a 100-wide canvas.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch

FONTS = Path(__file__).resolve().parent / "fonts"
W = 8.4
C = {
    "policy": "#d4566a",         # pi0.5 on its own
    "correct": "#dd9a14",        # with small corrections
    "ladder": "#2f6db0",         # ours: corrections that know when to stop, and whom to call then
    "ink": "#2a211a",
    "text": "#5a4e45",
    "muted": "#8a7d70",
    "rule": "#e6dfd8",
    "grid": "#f1ece6",
    "pale": "#ebe5de",           # what is not in focus
    "good": "#3d8b54",
}
CARD = {"policy": "#fbeef0", "correct": "#fdf4e1", "ladder": "#e9f1fa", "stop": "#f5f1ed"}          # the same hues, as backgrounds
ARROW = "#6f6a64"


def apply() -> None:
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    for f in sorted(FONTS.glob("*.ttf")):
        font_manager.fontManager.addfont(str(f))
    mpl.rcParams.update({
        "font.family": "Source Serif 4",
        "font.size": 10.5,
        "axes.labelsize": 10.5,
        "axes.labelcolor": C["text"],
        "axes.labelpad": 6,
        "axes.edgecolor": C["rule"],
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": C["grid"],
        "grid.linewidth": 0.9,
        "xtick.color": C["muted"],
        "ytick.color": C["muted"],
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "text.color": C["ink"],
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "lines.solid_capstyle": "round",
        "savefig.dpi": 220,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    })


def save(fig, out, pad: float = 0.18) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), bbox_inches="tight", pad_inches=pad)
    plt.close(fig)


def canvas(height: float):
    """A blank 100-wide drawing area, ``100 * height / W`` tall."""
    apply()
    fig, ax = plt.subplots(figsize=(W, height))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100 * height / W)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def card(ax, x, y, w, h, kind, radius=1.6) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", facecolor=CARD[kind], edgecolor="none"))


def picture(ax, image, x, y, w, h, radius=1.1) -> None:
    """An image with round corners, cut to the box's shape around its middle."""
    height, width = image.shape[:2]
    keep_w, keep_h = min(width, height * w / h), min(height, width * h / w)
    top, left = round((height - keep_h) / 2), round((width - keep_w) / 2)
    shown = ax.imshow(image[top:top + round(keep_h), left:left + round(keep_w)], extent=(x, x + w, y, y + h), zorder=2,
                      interpolation="lanczos", aspect="auto")
    edge = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", transform=ax.transData)
    shown.set_clip_path(PathPatch(edge.get_path(), transform=ax.transData))


def arrow(ax, p, q, conn="arc3,rad=0", colour=ARROW, ls="-", lw=1.4) -> None:
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=5,head_width=3", connectionstyle=conn, color=colour, lw=lw, ls=ls,
                                 shrinkA=1, shrinkB=1, mutation_scale=1, zorder=3))
