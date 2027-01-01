"""The README's picture of the three settings, from scenes drawn by render_stills.py.

    python scripts/report/figures.py --scenes <folder>

It goes to docs/assets, as PNG and PDF. Runs with the models' Python. The two large figures come from scripts/paper_figures.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from recoveryladder.runs import REPO

sys.path.insert(0, str(REPO))
from style.readme import C, canvas, picture, save  # noqa: E402

OUT = REPO / "docs" / "assets"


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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenes", type=Path, required=True)
    settings(parser.parse_args().scenes)


if __name__ == "__main__":
    main()
