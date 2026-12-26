"""The README's figures, from the ledgers in results/, one recorded episode, and scenes drawn by render_stills.py.

    python scripts/report/figures.py                      the figures that need numbers only
    python scripts/report/figures.py --scenes <folder>    all of them

They go to docs/assets, as PNG and PDF. Runs with the models' Python.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import storyboard as story
from recoveryladder.correct.alarm import smoothed, threshold
from recoveryladder.runs import REPO
from tables import column, ledger

sys.path.insert(0, str(REPO))
from style.readme import C, W, apply, arrow, canvas, card, picture, save  # noqa: E402

OUT = REPO / "docs" / "assets"
SHORT = {0: "open the\ndrawer", 3: "bowl into\nthe drawer", 5: "push\nthe plate", 9: "bottle on\nthe rack"}


def takeaway(scenes):
    """When small corrections can be enough, and when it takes an agent: one row for each way to fail."""
    fig, ax = canvas(3.62)
    failed = {s: [r for r in ledger(name) if not int(r["policy"])] for s, name in (("askew", "askew_val"), ("swapped", "swapped_dev"))}
    after = [r for r in ledger("after_the_stop") if r["to"] == "agent"]
    left, w, h, gap = (39.6, 70.6), 29.4, 15.8, 1.4

    ax.text(0.4, 40.6, "Why \u03c00.5 fails", fontsize=11.6, fontweight="bold", color=C["ink"], va="center")
    for x, title, text in zip(left, ("Small corrections", "An agent"), ("five steps are changed, then \u03c00.5 goes on", "has the arm to the end: looks, writes code")):
        ax.text(x + 1.4, 40.6, title, fontsize=11.6, fontweight="bold", color=C["ink"], va="center")
        ax.text(x + 1.4, 37.9, text, fontsize=8.5, color=C["text"], va="center")
    arrow(ax, (57.8, 40.6), (70.6, 40.6), colour=C["policy"], lw=1.5)
    ax.text(63.9, 41.6, "two broken promises", fontsize=7.6, color=C["policy"], ha="center", va="bottom")

    rows = (("askew", "The arm is a little off", "It starts twisted. \u03c00.5\nknows the task, but misses\nby a few centimetres."),
            ("swapped", "Things have moved", "Rack and cabinet have traded\nplaces. What \u03c00.5 learned\nto do no longer fits."))
    for k, (setting, title, text) in enumerate(rows):
        y = 17.4 - k * (h + gap)
        picture(ax, plt.imread(scenes / f"fails_{setting}.png"), 0.4, y, h, h)
        ax.text(17.8, y + h - 2.0, title, fontsize=11.6, fontweight="bold", color=C["ink"], va="center")
        ax.text(17.8, y + h - 4.3, text, fontsize=8.6, color=C["text"], va="top", linespacing=1.45)
        cells = (([int(r["ladder"]) for r in failed[setting]], "correct", "failures rescued"),
                 ([int(r["success"]) for r in after if r["setting"] == setting], "ladder", "rescued after the stop"))
        for x, (rescues, kind, of) in zip(left, cells):
            does = any(rescues)
            card(ax, x, y, w, h, kind if does else "stop")
            if not rescues:
                ax.text(x + 1.4, y + h / 2, "not run yet", fontsize=10, style="italic", color=C["muted"], va="center")
                continue
            share, colour = np.mean(rescues), C[kind] if does else C["muted"]
            ax.text(x + 1.4, y + 10.9, f"{100 * share:.0f} %", fontsize=23, fontweight="bold", color=colour, va="center")
            ax.text(x + 1.4, y + 6.4, f"{sum(rescues)} of {len(rescues)} {of}", fontsize=9.4, color=C["ink"], va="center")
            ax.add_patch(plt.Rectangle((x + 1.4, y + 2.4), w - 2.8, 1.1, facecolor="white", lw=0))
            ax.add_patch(plt.Rectangle((x + 1.4, y + 2.4), (w - 2.8) * share, 1.1, facecolor=colour, lw=0))
    save(fig, OUT / "takeaway", pad=0.04)


def settings(scenes):
    """How the same task begins, three ways."""
    fig, ax = canvas(3.32)
    w = 31.6
    for k, (name, title, text) in enumerate((("usual", "As the policy learned it", "LIBERO-Goal"),
                                             ("askew", "Askew", "the arm starts twisted, objects slightly off"),
                                             ("swapped", "Swapped", "the rack and the cabinet have traded places"))):
        x = k * (w + 2.6)
        picture(ax, plt.imread(scenes / f"start_{name}.png"), x, 7.2, w, 31.6)
        ax.text(x + 0.3, 5.0, title, fontsize=11.6, fontweight="bold", color=C["ink"], va="center")
        ax.text(x + 0.3, 1.6, text, fontsize=9.2, color=C["text"], va="center")
    save(fig, OUT / "settings", pad=0.04)


def stop_rule():
    """The value over one episode, with every correction's promise beside what came of it."""
    apply()
    data, about = story.moment()
    values, stop = smoothed(data["values"]), about["stop"]
    fig, ax = plt.subplots(figsize=(W, 2.9))
    ax.grid(False)
    ts = np.linspace(0, stop, 200)
    ax.plot(ts, [threshold(t) for t in ts], color=C["muted"], lw=1.2, ls=(0, (3, 3)))
    ax.plot(values, color=C["ladder"], lw=2.2)
    ax.plot(stop, values[stop], "o", color=C["ladder"], ms=7, mec="white", mew=1.5)
    for at, *_ in data["corrections"]:
        ax.axvspan(at, at + 5, color=C["correct"], alpha=0.16, lw=0)
    for (at, promised, found, share, _), x, side in zip(data["corrections"], (2.5, 4.6, 0.4), ("center", "right", "left")):
        now = data["values"][int(at)]
        good = share >= 0.25
        ax.annotate(f"promised {now - promised:.2f}\ndelivered {now - found:.2f}".replace("-", "\u2212"), (at + x, 1.19), ha=side, va="bottom",
                    fontsize=8.4, color=C["good"] if good else C["policy"], annotation_clip=False, linespacing=1.3)
    ax.axvline(stop, color=C["policy"], lw=1.4)
    ax.annotate("stop", (stop, 0.04), xytext=(5, 0), textcoords="offset points", color=C["policy"], fontweight="semibold", va="center", annotation_clip=False)
    ax.annotate("value: how far from success", (3, values[3]), xytext=(0, -22), textcoords="offset points", color=C["ladder"], fontweight="semibold")
    ax.annotate("alarm threshold", (14, threshold(14)), xytext=(0, 5), textcoords="offset points", color=C["muted"], fontsize=9.5)
    ax.set(xlim=(0, stop + 0.4), ylim=(-0.12, 1.15), xlabel="step of the episode")
    ax.set_yticks([0, 0.5, 1])
    save(fig, OUT / "stop_rule")


def results():
    """Success per task and correction count, askew validation."""
    apply()
    rows = ledger("askew_val")
    tasks = (0, 3, 5, 9)
    methods = (("policy", "policy", "\u03c00.5 alone"), ("correct", "correct", "+ corrections"), ("ladder", "ladder", "+ corrections that stop"))
    rate = {m: [100 * column([r for r in rows if int(r["task_id"]) == t], m).mean() for t in tasks] for m, *_ in methods}
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.35), width_ratios=(3.1, 1), gridspec_kw={"wspace": 0.2})
    where, wide = np.array([0, 1, 2, 3, 4.5]), np.array([1, 1, 1, 1, 1.45])
    for k, (m, colour, label) in enumerate(methods):
        heights = [*rate[m], np.mean(rate[m])]
        bars = a.bar(where + (k - 1) * 0.27 * wide, heights, 0.245 * wide, color=C[colour], label=label, zorder=3)
        for bar, v in zip(bars, heights):
            a.annotate(f"{v + 1e-9:.0f}" if bar is not bars[-1] else f"{v + 1e-9:.1f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 2.5), textcoords="offset points",
                       ha="center", fontsize=8.6 if bar is not bars[-1] else 9.2, color=C["text"] if bar is not bars[-1] else C["ink"],
                       fontweight="normal" if bar is not bars[-1] else "bold")
    a.axvline(3.68, color=C["rule"], lw=1)
    a.set_xticks(where, [*(SHORT[t] for t in tasks), "mean"])
    a.get_xticklabels()[-1].set(color=C["ink"], fontweight="bold")
    a.set(ylim=(0, 108), yticks=(0, 25, 50, 75, 100), ylabel="success (%)")
    a.grid(axis="x", visible=False)
    a.legend(loc="lower left", bbox_to_anchor=(-0.015, 1.0), ncols=3, handlelength=0.9, handleheight=0.9, columnspacing=1.6, handletextpad=0.5, borderaxespad=0)
    counts = [column(rows, f"{m}_corrections").sum() for m in ("correct", "ladder")]
    b.bar([0, 1], counts, 0.52, color=[C["correct"], C["ladder"]], zorder=3)
    for x, v in enumerate(counts):
        b.annotate(f"{v:,}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9.2, fontweight="bold", color=C["ink"])
    b.set_xticks([0, 1], ["never\nstopping", "stopping"])
    b.set(ylim=(0, 24000), yticks=(0, 10000, 20000), xlim=(-0.55, 1.55))
    b.set_yticks([0, 10000, 20000], ["0", "10k", "20k"])
    b.set_title("corrections made", fontsize=10, color=C["text"], pad=9, loc="left")
    b.grid(axis="x", visible=False)
    save(fig, OUT / "results")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenes", type=Path)
    args = parser.parse_args()
    for figure in (stop_rule, results):
        figure()
    if args.scenes:
        takeaway(args.scenes)
        settings(args.scenes)


if __name__ == "__main__":
    main()
