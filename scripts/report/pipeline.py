"""The figure of the whole pipeline: what is computed at every step, how a correction is found, how it is judged, and who comes after.

    python scripts/report/pipeline.py --scenes <folder>          writes docs/assets/pipeline.png and .pdf

The scenes are drawn by render_moment.py and render_settings.py. The value curve, the alarm and the camera images are those of the video's episode;
the candidate paths and the numbers in the state strips are drawn for illustration. Runs with the models' Python.
"""
import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

import storyboard as story
from recoveryladder.correct.alarm import first_alarm, smoothed, threshold
from recoveryladder.runs import REPO

sys.path.insert(0, str(REPO))
from style.readme import C, canvas, picture, save  # noqa: E402

HEIGHT = 75.8                                                                     # of a canvas 100 wide
POLICY, VALUE, MODEL, PLAN, HAND = C["policy"], C["ladder"], "#23877c", "#c07f00", "#6c55a5"
PALE = {POLICY: "#fbe9ec", VALUE: "#e2edf9", MODEL: "#dcf0ed", PLAN: "#fdf0d2", HAND: "#ebe6f7"}
GREY, LINE = "#6b625a", "#8b8279"
PALE[GREY] = "#eeebe7"


def panel(ax, x, y, w, h, letter, title, sub=""):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", facecolor="#fbf9f6", edgecolor="#e4ddd4", lw=0.9, zorder=0))
    ax.add_patch(Circle((x + 2.5, y + h - 2.4), 1.15, facecolor=C["ink"], edgecolor="none", zorder=5))
    ax.text(x + 2.5, y + h - 2.47, letter, color="white", fontsize=8.6, fontweight="bold", ha="center", va="center", zorder=6)
    name = ax.text(x + 4.5, y + h - 2.4, title, fontsize=10.4, fontweight="bold", color=C["ink"], va="center")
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


def watch(ax, scenes, y):
    """a: the policy acts, and the value reads every state. Returns where the alarm is drawn."""
    panel(ax, 0.3, y, 99.4, 23.6, "a", "Watch", "at every step")
    frozen(ax, 23.0, y + 21.2, GREY, 0.8)
    label(ax, 24.4, y + 21.2, "frozen: never trained here", GREY, 8.2, ha="left")
    for name, x, low, size in (("agent", 2.0, 9.4, 9.4), ("wrist", 8.6, 4.2, 7.2)):
        ax.add_patch(FancyBboxPatch((x - 0.35, y + low - 0.35), size + 0.7, size + 0.7, boxstyle="round,pad=0,rounding_size=0.9", facecolor="white", edgecolor="#d9d1c7",
                                    lw=0.7, zorder=2 if name == "agent" else 3))
        picture(ax, plt.imread(scenes / f"view_{name}.png"), x, y + low, size, size, radius=0.7)
        ax.images[-1].set_zorder(2.5 if name == "agent" else 3.5)
    label(ax, 1.8, y + 7.5, "cameras", GREY, 8.2, ha="left")
    label(ax, 1.8, y + 1.9, "arm state", GREY, 8.2, ha="left")
    for k, v in enumerate(np.random.default_rng(5).uniform(0.15, 0.8, 8)):
        ax.add_patch(Rectangle((8.3 + 0.95 * k, y + 1.4), 0.95, 1.0, facecolor=1 - v * (1 - np.array(mpl.colors.to_rgb("#59626e"))), edgecolor="white", lw=0.5, zorder=3))
    top, low = y + 15.7, y + 6.9                                                 # the two lanes

    arrow(ax, (11.9, top), (20.4, top))
    block(ax, 20.6, top - 3.0, 13.4, 6.0, POLICY, "\u03c00.5", "the robot's policy")
    frozen(ax, 32.4, top + 1.5, POLICY, 0.8)
    arrow(ax, (34.2, top), (38.4, top))
    for k in range(10):
        ax.add_patch(FancyBboxPatch((38.8 + 1.6 * k, top - 0.75), 1.2, 1.5, boxstyle="round,pad=0,rounding_size=0.3", facecolor=POLICY if k < 5 else PALE[POLICY],
                                    edgecolor=POLICY, lw=0.8, zorder=3))
    label(ax, 38.7, top + 2.5, "ten actions  $a_t \\ldots a_{t+9}$", ha="left", size=8.6)
    label(ax, 38.7, top - 2.3, "the first five are executed", POLICY, 8.2, ha="left")
    arrow(ax, (54.8, top), (57.6, top), colour=POLICY)
    label(ax, 57.9, top, "robot", POLICY, 8.8, ha="left", fontweight="bold")

    arrow(ax, (16.3, low), (20.4, low))
    block(ax, 20.6, low - 3.0, 13.4, 6.0, GREY, "SigLIP 2", "image encoder")
    frozen(ax, 32.4, low + 1.5, GREY, 0.8)
    arrow(ax, (34.2, low), (38.4, low))
    arrow(ax, (16.2, y + 1.9), (36.2, y + 1.9), (36.2, low - 2.4), (38.4, low - 2.4), lw=1.1)
    state(ax, 38.7, low - 3.3, 6.6, 1)
    label(ax, 40.9, low + 2.5, "$s_t$", size=10.5, ha="left")
    label(ax, 38.7, low - 5.0, "state: 1,544 numbers", ha="left", size=8.2)
    arrow(ax, (40.7, low), (44.8, low))
    for k in (4, 3, 2, 1, 0):
        ax.add_patch(FancyBboxPatch((45.0 + 0.4 * k, low - 3.3 + 0.4 * k), 12.6, 6.2, boxstyle="round,pad=0,rounding_size=0.9", facecolor=PALE[VALUE], edgecolor=VALUE,
                                    lw=0.7 if k else 1.15, zorder=3 - 0.1 * k))
    network(ax, 45.9, low - 0.2, VALUE, w=3.7)
    label(ax, 54.1, low + 0.9, "Value $V$", VALUE, 9.6, fontweight="bold")
    label(ax, 54.1, low - 1.7, "mean of 5", C["text"], 7.6)
    arrow(ax, (59.5, low), (62.9, low), colour=VALUE)

    data, about = story.moment()
    values = smoothed(data["values"])
    alarm, x0, x1, y0, y1 = first_alarm(values), 64.4, 97.6, y + 3.0, y + 20.4
    n = 74                                                                       # steps shown: a little further than the alarm
    X, Y = (lambda t: x0 + (x1 - x0) * np.asarray(t) / n), (lambda v: y0 + (y1 - y0) * np.asarray(v) / 1.14)
    ax.add_patch(FancyBboxPatch((x0 - 1.2, y0 - 1.5), x1 - x0 + 2.4, y1 - y0 + 2.7, boxstyle="round,pad=0,rounding_size=0.9", facecolor="white", edgecolor="#e4ddd4", lw=0.8,
                                zorder=1))
    ts = np.arange(n + 1)
    ax.fill_between(X(ts), Y(threshold(ts)), y1 + 0.3, color=PALE[POLICY], alpha=0.6, lw=0, zorder=1.5)
    ax.plot(X(ts), Y(threshold(ts)), color=POLICY, lw=1.2, ls=(0, (3, 2)), zorder=3)
    ax.plot(X(ts[:alarm + 1]), Y(values[:alarm + 1]), color=VALUE, lw=1.9, zorder=4, solid_capstyle="round")
    ax.plot(X(alarm), Y(values[alarm]), "o", ms=7.5, color=POLICY, mec="white", mew=1.4, zorder=6)
    label(ax, x0, y0 + 0.4, "$V(s_t)$: how far from success", VALUE, 8.8, ha="left", fontweight="semibold")
    label(ax, X(n) - 0.4, y1 - 1.4, "too far for\nthis moment", POLICY, 8.2, ha="right")
    label(ax, X(alarm) + 1.0, Y(values[alarm]) + 1.2, "alarm", POLICY, 8.8, ha="left", fontweight="bold")
    return float(X(alarm)), float(Y(values[alarm]))


def correct(ax, y):
    """b: the planner searches for a correction in the world model."""
    panel(ax, 0.3, y, 63.2, 27.0, "b", "Correct", "search for a small change of the actions that brings $V$ down")
    rng = np.random.default_rng(7)
    ax.add_patch(FancyBboxPatch((1.9, y + 8.2), 13.6, 12.0, boxstyle="round,pad=0,rounding_size=0.9", facecolor=PALE[PLAN], edgecolor=PLAN, lw=1.15, zorder=2))
    ts = np.linspace(0, 1, 40)
    chunk = np.array([3.0 + 11.2 * ts, y + 11.0 + 5.2 * ts ** 1.4])
    bend = np.array([ts ** 1.5, np.sin(ts * 2.2)])
    for k in range(17):
        a, b = np.clip(rng.normal(0, 2.0), -4.4, 1.8), rng.normal(0, 0.8)
        ax.plot(chunk[0], chunk[1] + a * bend[0] + b * bend[1], color=PLAN, lw=0.8, alpha=0.42, zorder=3)
    ax.plot(*chunk, color=POLICY, lw=2.0, zorder=4, solid_capstyle="round")
    ax.plot(chunk[0], chunk[1] - 2.9 * bend[0] + 0.5 * bend[1], color=PLAN, lw=2.2, zorder=5, solid_capstyle="round")
    ax.plot(*chunk[:, 0], "o", ms=5, color=C["ink"], zorder=6)
    label(ax, 2.7, y + 18.7, "\u03c00.5's actions", POLICY, 8.4, ha="left", fontweight="semibold")
    label(ax, 14.7, y + 9.3, "corrected", PLAN, 8.4, ha="right", fontweight="semibold")
    label(ax, 1.9, y + 5.0, "256 candidates, moved\nthe way \u03c00.5's actions\nusually vary", size=8.2, ha="left")

    mid = y + 14.9                                                               # the lane of the imagined states
    arrow(ax, (15.7, mid), (18.9, mid), colour=PLAN)
    label(ax, 35.3, y + 21.2, "World model $\\varphi$ imagines ten steps ahead", MODEL, 9.0, fontweight="bold")
    xs, names = (19.2, 27.4, 39.4, 48.6), ("$s_t$", "$\\hat{s}_{t+1}$", "$\\hat{s}_{t+5}$", "$\\hat{s}_{t+10}$")
    for k, (x, name) in enumerate(zip(xs, names)):
        centre = state(ax, x, mid - 3.0, 6.0, 1 + k, MODEL if k else None)
        label(ax, centre, mid + 4.0, name, C["ink"] if k == 0 else MODEL, 9.6)
        if k:
            block(ax, centre - 1.5, y + 6.9, 3.0, 2.6, VALUE, "$V$", size=9)
            arrow(ax, (centre, mid - 3.2), (centre, y + 9.6), colour=VALUE, lw=1.1)
    for k, x in enumerate((xs[0], xs[1])):
        ax.add_patch(FancyBboxPatch((x + 3.5, mid - 1.45), 2.9, 2.9, boxstyle="round,pad=0,rounding_size=0.7", facecolor=MODEL, edgecolor="none", zorder=4))
        label(ax, x + 4.95, mid + 0.05, "$\\varphi$", "white", 11.5)
        arrow(ax, (x + 1.9, mid), (x + 3.4, mid), colour=MODEL, lw=1.1)
        arrow(ax, (x + 6.5, mid), (x + 8.0, mid), colour=MODEL, lw=1.1)
        arrow(ax, (x + 4.95, mid - 4.0), (x + 4.95, mid - 1.6), colour=PLAN, lw=1.1)
        label(ax, x + 4.95, mid - 4.9, ("$a_t$", "$a_{t+1}$")[k], PLAN, 9.0)
    for x, end in ((36.7, xs[2]), (44.4, xs[3])):
        for k in (-1, 0, 1):
            ax.add_patch(Circle((x + 0.7 * k, mid), 0.2, facecolor=MODEL, edgecolor="none", zorder=4))
        arrow(ax, (x + 1.05, mid), (end - 0.2, mid), colour=MODEL, lw=1.1)
    arrow(ax, (41.3, mid), (43.2, mid), colour=MODEL, lw=1.1)
    for x in (34.2, 44.8):
        label(ax, x, y + 8.2, "+ \u2026 +", VALUE, 9)
    label(ax, (xs[2] + 0.85), y + 5.1, "$V(\\hat{s}_{t+5})$ is what it promises", MODEL, 8.4, fontweight="semibold")
    arrow(ax, (51.2, y + 8.2), (53.9, y + 8.2), colour=VALUE)
    block(ax, 54.1, y + 5.7, 7.8, 5.0, PLAN, "best 26", "of 256", size=9.0)
    arrow(ax, (58.0, y + 5.5), (58.0, y + 2.1), (17.2, y + 2.1), (17.2, y + 11.2), (15.7, y + 11.2), colour=PLAN)
    label(ax, 37.6, y + 2.1, "draw the next 256 around them: five rounds", PLAN, 8.4, bbox={"facecolor": "#fbf9f6", "edgecolor": "none", "pad": 1.8})
    arrow(ax, (58.0, y + 10.9), (58.0, mid), (66.3, mid), colour=PLAN, lw=1.7)
    label(ax, 58.2, mid + 2.6, "the best one,\nfive steps of it", PLAN, 8.4, fontweight="semibold")


def judge(ax, y):
    """c: the value that was promised against the value that came."""
    x = 66.5
    panel(ax, x, y, 33.2, 27.0, "c", "Judge", "five steps later")
    left, right, high, real, imagined = x + 4.0, x + 13.2, y + 18.6, y + 16.4, y + 11.0
    far = (x + 22.0, x + 29.0)                                                   # where the two drops are drawn
    ax.plot([x + 2, x + 31.2], [y + 9.0] * 2, color="#cfc6bb", lw=0.9, zorder=2)
    for t, name in ((left, "$t$"), (right, "$t+5$")):
        ax.plot([t, t], [y + 9.0, y + 8.6], color="#cfc6bb", lw=0.9, zorder=2)
        label(ax, t, y + 7.7, name, GREY, 8.8)
    ax.plot([left, far[1] + 1.2], [high, high], color="#cfc6bb", lw=0.8, ls=(0, (1.5, 2)), zorder=2)
    ax.plot([left, right], [high, imagined], color=MODEL, lw=1.6, ls=(0, (3, 2)), zorder=3)
    ax.plot([left, right], [high, real], color=VALUE, lw=1.9, zorder=3)
    ax.plot(left, high, "o", ms=6.5, color=VALUE, mec="white", mew=1.2, zorder=5)
    label(ax, left, high + 1.7, "$V(s_t)$", VALUE, 9.4)
    drops = ((far[0], real, VALUE, VALUE, "delivered", "$V(s_{t+5})$"), (far[1], imagined, "white", MODEL, "promised", "$V(\\hat{s}_{t+5})$"))
    for at, to, fill, colour, word, name in drops:
        ax.plot(right, to, "o", ms=6.5, color=fill, mec="white" if fill == VALUE else MODEL, mew=1.2 if fill == VALUE else 1.5, zorder=5)
        label(ax, right + 0.9, to - 0.1, name, colour, 9.4, ha="left")
        ax.plot([right + 6.5, at + 1.2], [to, to], color="#cfc6bb", lw=0.8, ls=(0, (1.5, 2)), zorder=2)
        ax.add_patch(FancyArrowPatch((at, high + 0.1), (at, to - 0.1), arrowstyle="-|>,head_length=3.4,head_width=2", mutation_scale=1, color=colour, lw=1.6, zorder=4, shrinkA=0,
                                     shrinkB=0))
        label(ax, at, high + 1.5, word, colour, 8.8, fontweight="bold")
    label(ax, x + 1.7, y + 3.6, "$\\rho\\;=$", C["ink"], 12, ha="left")
    label(ax, x + 8.9, y + 4.85, "delivered", VALUE, 8.8, fontweight="bold")
    label(ax, x + 8.9, y + 2.3, "promised", MODEL, 8.8, fontweight="bold")
    ax.plot([x + 5.5, x + 12.3], [y + 3.55] * 2, color=C["ink"], lw=0.9, zorder=4)
    for row, sign, rest, colour in ((4.85, "\\geq", "go on watching", C["good"]), (2.3, "<", "twice in a row: stop", POLICY)):
        label(ax, x + 14.0, y + row, f"$\\rho {sign} 1/4$", colour, 9.0, ha="left")
        label(ax, x + 19.6, y + row, rest, colour, 8.6, ha="left", fontweight="semibold")


def learn(ax, y):
    """The two networks, and what each is learned from."""
    panel(ax, 0.3, y, 32.2, 17.8, "", "Learned once per task")
    ax.patches[-1].set_visible(False)
    ax.texts[-1].set_x(2.0)
    rng = np.random.default_rng(3)
    for k in range(6):
        low, n = y + 11.6 - 1.55 * k, 5 + int(rng.integers(0, 3))
        for j in range(n):
            ax.add_patch(Rectangle((2.0 + 1.12 * j, low), 1.0, 1.05, facecolor="#ddd5cb", edgecolor="none", zorder=2))
        ax.add_patch(Circle((2.0 + 1.12 * n + 0.75, low + 0.52), 0.52, facecolor=C["good"] if k in (0, 2, 3) else POLICY, edgecolor="none", zorder=3))
    label(ax, 2.0, y + 1.9, "200 episodes of \u03c00.5", ha="left", size=8.2)
    for middle, colour, name, called, source in ((10.4, VALUE, "$V$", "Value", "from success\nor failure"),
                                                 (4.2, MODEL, "$\\varphi$", "World model", "from every\n$s_t, a_t \\to s_{t+1}$")):
        block(ax, 15.2, y + middle - 2.2, 5.0, 4.4, colour, name, size=13)
        label(ax, 21.1, y + middle + 1.95, called, colour, 8.8, ha="left", fontweight="bold")
        label(ax, 21.1, y + middle - 0.95, source, ha="left", size=8.4)
        arrow(ax, (11.4, y + 7.3), (13.2, y + 7.3), (13.2, y + middle), (15.0, y + middle))


def hand_over(ax, scenes, y):
    """d: whoever comes after the stop."""
    x = 34.5
    panel(ax, x, y, 65.2, 17.8, "d", "Hand over", "from the very step of the stop")
    last = max(int(p.stem.split("_")[1]) for p in scenes.glob("agent_*.jpg"))
    cards = (("\u03c00.5 goes on", "same policy,\nleft alone", POLICY, "policy_0100", 18.6), ("Fresh start", "lets go, goes\nhome, then\n\u03c00.5 again", PLAN, "restart_0030", 18.6),
             ("Agent", "looks, measures,\nwrites code", HAND, f"agent_{last:04d}", 23.6))
    left = x + 1.5
    for title, text, colour, name, w in cards:
        ax.add_patch(FancyBboxPatch((left, y + 1.5), w, 11.6, boxstyle="round,pad=0,rounding_size=0.9", facecolor="white", edgecolor=colour, lw=1.15, zorder=2))
        picture(ax, plt.imread(scenes / f"{name}.jpg"), left + 0.7, y + 2.2, 7.4, 10.2, radius=0.6)
        ax.images[-1].set_zorder(3)
        label(ax, left + 8.9, y + 11.2, title, colour, 9.6, ha="left", fontweight="bold")
        label(ax, left + 8.9, y + 9.7, text, ha="left", va="top", size=8.2)
        left += w + 0.7
    code = left - 0.7 - 23.6 + 8.9
    for i, line in enumerate(("measure('rack')", "goto(\u2026)", "gripper('open')")):
        ax.text(code, y + 5.6 - 1.4 * i, line, fontsize=6.6, family="DejaVu Sans Mono", color=HAND, va="center", zorder=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenes", type=Path, required=True)
    args = parser.parse_args()
    fig, ax = canvas(HEIGHT * 0.084)
    mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Source Serif 4", "mathtext.it": "Source Serif 4:italic", "mathtext.bf": "Source Serif 4:bold"})
    d, b, a = 0.3, 21.5, 51.9                                                    # where the three rows begin; 3.4 between them
    alarm = watch(ax, args.scenes, a)
    correct(ax, b)
    judge(ax, b)
    learn(ax, d)
    hand_over(ax, args.scenes, d)
    gutter = a - 1.55
    arrow(ax, alarm, (alarm[0], gutter), (8.7, gutter), (8.7, b + 27.1), colour=POLICY, lw=1.7)
    tag(ax, 36, gutter, "alarm", POLICY)
    arrow(ax, (97.0, b + 27.0), (97.0, a - 0.1), colour=C["good"], lw=1.7)
    arrow(ax, (90, b), (90, d + 17.9), colour=POLICY, lw=1.7)
    label(ax, 91.2, b - 1.6, "stop", POLICY, 9.0, ha="left", fontweight="bold")
    label(ax, 95.9, gutter, "go on", C["good"], 9.0, ha="right", fontweight="bold")
    save(fig, REPO / "docs" / "assets" / "pipeline", pad=0.03)


if __name__ == "__main__":
    main()
