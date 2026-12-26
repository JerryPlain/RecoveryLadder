"""The figure of the agent at work, round by round: its observation, its reasoning, and its action, a piece of code that calls the robot's tools.

    python scripts/report/harness.py          writes docs/assets/harness.png and .pdf

Pictures, code and answers are those of the video's episode, the twelfth of the agent's sixteen replies. Runs with the models' Python.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import storyboard as story
from diagram import C, GREY, HAND, PALE, REPO, VALUE, arrow, block, diagram, frozen, label, panel, picture, save

HEIGHT, REPLY = 65.0, 11
PICTURES = REPO / "results" / "moments" / "t9_s18_pictures"
MONO = {"family": "DejaVu Sans Mono", "ha": "left"}


def frame(ax, x, y, w, h, colour="#d9d1c7", face="white", lw=0.9, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", facecolor=face, edgecolor=colour, lw=lw, zorder=z))


def shot(ax, name, x, y, w, h, z=3, part=None):
    """One of the pictures that the agent saw; ``part`` is (left, right) of a double one."""
    image = plt.imread(PICTURES / f"{name}.jpg")
    if part:
        image = image[:, round(part[0] * image.shape[1]):round(part[1] * image.shape[1])]
    picture(ax, image, x, y, w, h, radius=0.6)
    ax.images[-1].set_zorder(z)


def observation(ax, x, y, w, h):
    """Everything that the language model is sent with every request."""
    panel(ax, x, y, w, h, "1", "Observation")
    left, top = x + 1.9, y + h
    label(ax, left, top - 6.4, "The rules", C["ink"], 8.8, ha="left", fontweight="bold")
    label(ax, left, top - 8.6, "how the arm moves, what the robot's\nfunctions do, when it is over", ha="left", va="top", size=8.0)
    label(ax, left, top - 14.4, "The task", C["ink"], 8.8, ha="left", fontweight="bold")
    label(ax, left, top - 16.5, "\u201cput the wine bottle on the rack\u201d", ha="left", size=8.2, style="italic")
    size = (w - 4.6) / 2
    shot(ax, "001_start_agentview", left, top - 18.5 - size, size, size)
    shot(ax, "002_start_wrist", left + size + 0.8, top - 18.5 - size, size, size)
    low = top - 18.5 - size - 3.0
    label(ax, left, low, "What its last action brought back", C["ink"], 8.8, ha="left", fontweight="bold")
    for k, line in enumerate(("Move: at (0.583, -0.019, 0.022)", "  \u00b13 mm 1\u00b0  27 steps", "Grip: closed on something", "  ~3.8 cm wide (holding)")):
        ax.text(left, low - 2.4 - 1.65 * k, line, fontsize=6.6, color=C["text"], va="center", zorder=5, **MONO)
    shot(ax, "015_look", left, low - 9.3 - size, size, size, part=(0, 512 / 1030))
    shot(ax, "015_look", left + size + 0.8, low - 9.3 - size, size, size, part=(518 / 1030, 1))
    label(ax, left, low - 9.3 - size - 2.2, "and all that was said before", ha="left", size=8.2)
    about = story.moment()[1]
    label(ax, left, y + 2.0, f"Here: {len(about['turns'])} replies, {about['endings']['agent']['steps']} steps, 2 minutes", HAND, 8.2, ha="left", fontweight="semibold")


def reasoning(ax, x, y, w, h):
    """The model, and the two sets of weights that were compared in it."""
    panel(ax, x, y, w, h, "2", "Reasoning")
    x, w = x + 1.0, w - 2.0
    block(ax, x, y + h - 10.7, w, 6.0, HAND, "Language model", "27 billion parameters")
    frozen(ax, x + w - 1.4, y + h - 6.2, HAND, 0.75)
    label(ax, x + 0.2, y + h - 12.2, "only the weights differ", GREY, 7.8, ha="left")
    label(ax, x + w - 0.3, y + h - 12.2, "rescues", GREY, 7.8, ha="right")
    for k, (name, what, score, strong) in enumerate((("Fast-RUA", "trained as a robot agent", "40", True), ("Qwen3.8", "before that training", "1", False))):
        low = y + h - 18.4 - 5.5 * k
        frame(ax, x, low, w, 5.0, HAND, PALE[HAND] if strong else "white", 1.0)
        label(ax, x + 1.0, low + 3.4, name, HAND, 8.8, ha="left", fontweight="bold")
        label(ax, x + 1.0, low + 1.45, what, ha="left", size=7.7)
        label(ax, x + w - 0.9, low + 3.4, f"{score} / 60", C["good"] if strong else C["policy"], 9.0, ha="right", fontweight="bold")


def action(ax, x, y, w, h):
    """The reply: a piece of code, and the session that runs it."""
    panel(ax, x, y, w, h, "3", "Action", "a piece of Python that uses several tools")
    turns = story.moment()[1]["turns"]
    lines = turns[REPLY]["code"].replace(",pitch", ", pitch").replace(",yaw", ", yaw").replace(",grip", ",\n               grip").replace(",tile", ", tile").split("\n")
    assert lines[0].startswith("m=robot.goto")
    frame(ax, x + 1.6, y + 6.2, w - 3.2, h - 11.2, "#e4ddd4")
    for k, line in enumerate(lines):
        ax.text(x + 2.8, y + h - 6.9 - 1.85 * k, line.replace("m=", "m = ").replace(" g=", " g = ").replace(" if", "    if").replace(" g ", "    g ", 1), fontsize=6.9, color=C["ink"], va="center", zorder=5, **MONO)
    label(ax, x + 1.9, y + 3.4, "It runs in a closed Python session: variables stay from reply to\nreply; files and the network are out of reach.", ha="left", size=8.2)


def tools(ax, x, y, w, h):
    """What the robot's functions do when the code calls them."""
    panel(ax, x, y, w, h, "", "The tools", "that the code can call")
    label(ax, x + w - 1.8, y + h - 2.4, "all of it Fast-RUA's, unchanged", HAND, 8.4, ha="right", fontweight="semibold")
    cards = (("Look", "look()", "013_look", None, "both cameras, enlarged or\nwith a grid to read pixels", "free"),
             ("Measure", "find()  measure()  to_world()", "004_look", (0, 0.72), "SAM 3 outlines the object,\ndepth gives place and size", "free"),
             ("Move", "goto()  gripper()  home()", "015_look", (0, 512 / 1030), "a straight line, step by step;\nit stops if something blocks", "costs steps"))
    gap, wide = 1.1, (w - 3.2 - 2.2) / 3
    for k, (title, calls, name, part, text, cost) in enumerate(cards):
        left, low, high = x + 1.6 + k * (wide + gap), y + 1.5, h - 6.4
        frame(ax, left, low, wide, high, HAND, lw=1.0)
        shot(ax, name, left + 0.8, low + 6.1, 9.6, high - 6.9, part=part)
        label(ax, left + 11.3, low + high - 1.9, title, HAND, 9.8, ha="left", fontweight="bold")
        for j, call in enumerate(calls.split("  ")):
            ax.text(left + 11.3, low + high - 4.2 - 1.6 * j, call, fontsize=6.5, color=C["text"], va="center", zorder=5, **MONO)
        label(ax, left + 11.3, low + 7.0, cost, C["policy"] if cost != "free" else C["good"], 8.2, ha="left", fontweight="semibold")
        label(ax, left + 0.9, low + 3.0, text, ha="left", size=8.0)
    return [x + 1.6 + k * (wide + gap) + wide / 2 for k in range(3)]


def main():
    fig, ax = diagram(HEIGHT)
    left, wide, x = 0.3, 27.2, 31.0
    observation(ax, left, 0.3, wide, HEIGHT - 0.6)
    reasoning(ax, x, HEIGHT - 24.7, 20.2, 24.4)
    action(ax, 54.6, HEIGHT - 24.7, 45.1, 24.4)
    middles = tools(ax, x, 11.2, 68.7, 25.6)
    frame(ax, x, 0.3, 68.7, 7.4, VALUE, PALE[VALUE], 1.15)
    label(ax, x + 1.6, 5.4, "The episode, from the very step of the stop", VALUE, 9.8, ha="left", fontweight="bold")
    label(ax, x + 1.6, 2.5, "It stands in for Fast-RUA's own simulator and records every step. Done, or out of steps: it is over.", ha="left", size=8.0)
    label(ax, 98.4, 5.4, "ours", VALUE, 9.0, ha="right", fontweight="bold")

    high = HEIGHT - 4.7
    arrow(ax, (left + wide + 0.2, high), (x - 0.2, high), colour=HAND, lw=1.7)
    arrow(ax, (x + 20.4, high), (54.4, high), colour=HAND, lw=1.7)
    arrow(ax, (76.3, HEIGHT - 24.8), (76.3, 36.9), colour=HAND, lw=1.7)
    arrow(ax, (x - 0.1, 20.0), (left + wide + 0.2, 20.0), colour=HAND, lw=1.7)
    for k, middle in enumerate(middles):
        ends = ((middle, 7.8), (middle, 11.1)) if k < 2 else ((middle, 11.1), (middle, 7.8))
        arrow(ax, *ends, colour=VALUE, lw=1.5)
        label(ax, middle + 1.0, 9.45, ("pictures", "depth", "actions")[k], VALUE, 8.2, ha="left")
    save(fig, REPO / "docs" / "assets" / "harness", pad=0.03)


if __name__ == "__main__":
    main()
