"""The README's figures, from the ledgers in results/, one recorded episode, and scenes drawn by render_moment.py and render_settings.py.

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


def overview(scenes):
    """The four rungs, each a card a little higher than the one before."""
    data, about = story.moment()
    steps = story.first_part(data, about)
    fig, ax = canvas(3.72)
    w, h, gap, rise = 22.3, 33.2, 3.4, 3.5

    def scene(name, i):
        return plt.imread(scenes / f"{name}_{i:04d}.jpg")

    last = max(int(p.stem.split("_")[1]) for p in scenes.glob("agent_*.jpg"))
    cards = [("policy", "1", "The policy acts", "\u03c00.5, frozen. It never saw rack\nand cabinet trade places.",
              scene("first", int(np.argmin(np.abs(steps - 24))))),
             ("correct", "2", "Small corrections", "An alarm rings; a planner in a\nworld model nudges the hand.",
              scene("first", int(np.argmin(np.abs(steps - 74))))),
             ("stop", "3", "Stop", "Two in a row delivered less\nthan a quarter of the promise.", None),
             ("ladder", "4", "Hand over", "To a fresh start, or to an agent\nthat looks and writes code.", scene("agent", last))]
    for k, (kind, number, title, text, image) in enumerate(cards):
        x, y = 0.4 + k * (w + gap), 0.4 + k * rise
        card(ax, x, y, w, h, kind)
        colour = C[kind] if kind in C else C["policy"]
        if image is not None:
            picture(ax, image, x + 1, y + h - 1 - 20, w - 2, 20)
        else:
            promises(ax, x + 1.6, y + h - 19.6, w - 3.2, 17.2, data)
        ax.text(x + 1.4, y + 9.4, number, fontsize=13.5, fontweight="bold", color=colour, va="center")
        ax.text(x + 4.1, y + 9.4, title, fontsize=11.6, fontweight="bold", color=C["ink"], va="center")
        ax.text(x + 1.4, y + 6.9, text, fontsize=8.5, color=C["text"], va="top", linespacing=1.45)
        if k < 3:
            arrow(ax, (x + w + 0.2, y + h / 2 + 4), (x + w + gap - 0.1, y + h / 2 + 4 + 1.2), lw=1.6)
    save(fig, OUT / "overview", pad=0.04)


def promises(ax, x, y, w, h, data):
    """Bars of what each correction of the episode promised and delivered."""
    now = np.array([data["values"][int(c[0])] for c in data["corrections"]])
    promised, found = now - data["corrections"][:, 1], now - data["corrections"][:, 2]
    zero, unit, bar = y + h * 0.42, h * 0.5, w / 9.5
    ax.plot([x, x + w], [zero, zero], color=C["muted"], lw=0.8, zorder=2)
    for k, (p, f) in enumerate(zip(promised, found)):
        left = x + w * (0.06 + 0.32 * k)
        good = f >= 0.25 * p
        ax.add_patch(plt.Rectangle((left, zero), bar, p * unit, facecolor="white", edgecolor=C["muted"], lw=0.9, ls=(0, (2.5, 1.8)), zorder=3))
        ax.add_patch(plt.Rectangle((left + bar + 0.4, zero), bar, f * unit, facecolor=C["good"] if good else C["policy"], lw=0, zorder=3))
        if abs(f) < 0.02:
            ax.plot([left + bar + 0.4, left + 2 * bar + 0.4], [zero, zero], color=C["policy"], lw=2.4, zorder=4)
        ax.text(left + bar + 0.2, y - 0.1, f"step {int(data['corrections'][k][0])}", ha="center", va="bottom", fontsize=7.4, color=C["muted"])
    ax.text(x, y + h + 0.4, "promised", fontsize=7.9, color=C["muted"], va="top")
    ax.text(x + 8.2, y + h + 0.4, "and delivered", fontsize=7.9, color=C["ink"], fontweight="semibold", va="top")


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


def helpers():
    """Who still rescues a stopped failure, by the way it failed."""
    apply()
    rows = ledger("after_the_stop")
    who = (("policy", "\u03c00.5 goes on"), ("restart", "back to the start,\n\u03c00.5 again"), ("agent", "agent"))
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.95), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, setting, title, least in ((axes[0], "askew", "Askew", "restart"), (axes[1], "swapped", "Swapped", "agent")):
        for k, (to, _) in enumerate(who):
            mine = column([r for r in rows if r["setting"] == setting and r["to"] == to], "success") if any(
                r["setting"] == setting and r["to"] == to for r in rows) else None
            ax.barh(k, 100, 0.42, color=C["grid"], zorder=2)
            if mine is None:
                ax.text(2, k, "not run", va="center", fontsize=9, color=C["muted"], style="italic", zorder=4)
                continue
            ax.barh(k, 100 * mine.mean(), 0.42, color=C["ladder"] if to == least else C["muted"], zorder=3)
            ax.text(103, k, f"{mine.sum()} of {len(mine)}", va="center", fontsize=10, color=C["ink"] if to == least else C["text"],
                    fontweight="bold" if to == least else "normal")
        ax.set_title(title, loc="left", fontsize=11.6, fontweight="bold", color=C["ink"], pad=5)
        ax.set(xlim=(0, 122), ylim=(2.5, -0.5), yticks=range(3), xticks=())
        ax.set_yticklabels([label for _, label in who], color=C["text"], fontsize=9.8)
        ax.grid(False)
        ax.spines[["left", "bottom"]].set_visible(False)
    save(fig, OUT / "helpers")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenes", type=Path)
    args = parser.parse_args()
    for figure in (stop_rule, results, helpers):
        figure()
    if args.scenes:
        overview(args.scenes)
        settings(args.scenes)


if __name__ == "__main__":
    main()
