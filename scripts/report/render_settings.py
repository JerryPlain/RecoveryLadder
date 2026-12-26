"""Draw how the same task begins as the policy learned it, askew, and swapped, for the figure of the settings; and what the robot's two
cameras see when the first alarm rings, for the figure of the pipeline.

    python scripts/report/render_settings.py t9_val012 t9_s18 --out <folder>

Runs with LIBERO's Python, like render_moment.py.
"""
import argparse
from pathlib import Path

import imageio
import numpy as np

import storyboard
from render_moment import SMALL, Scene


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("askew", help="an episode of the askew setting")
    parser.add_argument("swapped", help="an episode of the swapped setting")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, scene in (("usual", Scene(args.askew, perturbed=False)), ("askew", Scene(args.askew)), ("swapped", Scene(args.swapped))):
        imageio.imwrite(args.out / f"start_{name}.png", np.asarray(scene.picture(SMALL, 196)))
    data, _ = storyboard.moment(args.swapped)
    scene.put(data["first"], data["corrections"][0, 0])
    for view, camera in (("agent", "agentview"), ("wrist", "robot0_eye_in_hand")):
        imageio.imwrite(args.out / f"view_{view}.png", np.asarray(scene.picture((512, 512), camera)))


if __name__ == "__main__":
    main()
