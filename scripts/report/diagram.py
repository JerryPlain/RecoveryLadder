"""What the two diagrams, pipeline.py and harness.py, are drawn with: panels, modules, arrows and small symbols on a canvas 100 wide."""
import sys

import matplotlib as mpl
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from recoveryladder.runs import REPO

sys.path.insert(0, str(REPO))
from style.readme import C, canvas, picture, save  # noqa: E402, F401

POLICY, VALUE, MODEL, PLAN, HAND = C["policy"], C["ladder"], "#23877c", "#c07f00", "#6c55a5"
PALE = {POLICY: "#fbe9ec", VALUE: "#e2edf9", MODEL: "#dcf0ed", PLAN: "#fdf0d2", HAND: "#ebe6f7"}
GREY, LINE = "#6b625a", "#8b8279"
PALE[GREY] = "#eeebe7"


def diagram(height):
    """An empty canvas, 100 wide and ``height`` tall, whose formulas are set in the text's typeface."""
    fig, ax = canvas(height * 0.084)
    mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Source Serif 4", "mathtext.it": "Source Serif 4:italic", "mathtext.bf": "Source Serif 4:bold"})
    return fig, ax


def panel(ax, x, y, w, h, letter, title, sub=""):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", facecolor="#fbf9f6", edgecolor="#e4ddd4", lw=0.9, zorder=0))
    if letter:
        ax.add_patch(Circle((x + 2.5, y + h - 2.4), 1.15, facecolor=C["ink"], edgecolor="none", zorder=5))
        ax.text(x + 2.5, y + h - 2.47, letter, color="white", fontsize=8.6, fontweight="bold", ha="center", va="center", zorder=6)
    name = ax.text(x + (4.5 if letter else 1.8), y + h - 2.4, title, fontsize=10.4, fontweight="bold", color=C["ink"], va="center")
    if sub:
        ax.annotate(sub, (1, 0), xycoords=name, xytext=(6, 0.6), textcoords="offset points", fontsize=8.6, color=GREY, va="bottom")


def block(ax, x, y, w, h, colour, title, sub="", size=9.6, shift=0.0, z=3):
    """A module: a white-edged box in its colour's pale shade."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", facecolor=PALE[colour], edgecolor=colour, lw=1.15, zorder=z))
    ax.text(x + w / 2 + shift, y + h / 2 + (1.05 if sub else 0), title, ha="center", va="center", fontsize=size, fontweight="bold", color=colour, zorder=z + 1)
    if sub:
        ax.text(x + w / 2 + shift, y + h / 2 - 1.3, sub, ha="center", va="center", fontsize=8.0, color=C["text"], zorder=z + 1)


def arrow(ax, *points, colour=LINE, lw=1.35, ls="-", z=4):
    """An arrow along straight pieces with round corners."""
    path, r = [points[0]], 1.0
    codes = [mpl.path.Path.MOVETO]
    for a, b, c in zip(points, points[1:], points[2:]):
        for near, far in ((b, a), (b, c)):
            d = np.subtract(far, near)
            path.append(tuple(np.add(near, d / np.linalg.norm(d) * min(r, np.linalg.norm(d) / 2))))
            codes.append(mpl.path.Path.LINETO if far is a else mpl.path.Path.CURVE3)
            if far is a:
                path.append(b)
                codes.append(mpl.path.Path.CURVE3)
    path.append(points[-1])
    codes.append(mpl.path.Path.LINETO)
    ax.add_patch(FancyArrowPatch(path=mpl.path.Path(path, codes), arrowstyle="-|>,head_length=4.6,head_width=2.5", mutation_scale=1, color=colour, lw=lw, ls=ls,
                                 zorder=z, joinstyle="round", capstyle="butt"))


def label(ax, x, y, text, colour=C["text"], size=8.3, **more):
    ax.text(x, y, text, **{"ha": "center", "va": "center", "fontsize": size, "color": colour, "linespacing": 1.35, "zorder": 6, **more})


def tag(ax, x, y, text, colour):
    """A label that sits on an arrow."""
    ax.text(x, y, text, ha="center", va="center", fontsize=8.6, fontweight="bold", color="white", zorder=8,
            bbox={"boxstyle": "round,pad=0.32,rounding_size=0.75", "facecolor": colour, "edgecolor": "white", "linewidth": 1.6})


def state(ax, x, y, h, seed, colour=None):
    """A state as a strip of numbers. In the world model's colour and dashed if it is only imagined."""
    values, cells, w = np.random.default_rng(seed).uniform(0.12, 0.85, 11), 11, 1.7
    base = np.array(mpl.colors.to_rgb(colour or "#59626e"))
    for k, v in enumerate(values):
        ax.add_patch(Rectangle((x, y + h - (k + 1) * h / cells), w, h / cells, facecolor=1 - v * (1 - base), edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=colour or "#59626e", lw=1.0, ls=(0, (2.2, 1.4)) if colour else "-", zorder=4))
    return x + w / 2


def frozen(ax, x, y, colour, r=0.95):
    """A snowflake: this network is never trained here."""
    for angle in np.radians([90, 30, -30]):
        d = np.array([np.cos(angle), np.sin(angle)])
        ax.plot(*np.transpose([(x, y) - r * d, (x, y) + r * d]), color=colour, lw=0.9, zorder=6, solid_capstyle="round")
        for side in (1, -1):
            tip = (x, y) + side * 0.62 * r * d
            for turn in (0.75, -0.75):
                e = side * np.array([np.cos(angle + turn), np.sin(angle + turn)])
                ax.plot(*np.transpose([tip, tip + 0.36 * r * e]), color=colour, lw=0.8, zorder=6, solid_capstyle="round")


def network(ax, x, y, colour, w=4.2, h=3.4):
    """A small multilayer perceptron."""
    layers = [[(x + i * w / 2, y + (j - (n - 1) / 2) * h / 3) for j in range(n)] for i, n in enumerate((3, 4, 1))]
    for a, b in zip(layers, layers[1:]):
        for p in a:
            for q in b:
                ax.plot(*zip(p, q), color=colour, lw=0.45, alpha=0.55, zorder=5)
    for p in sum(layers, []):
        ax.add_patch(Circle(p, 0.42, facecolor="white", edgecolor=colour, lw=0.9, zorder=6))
