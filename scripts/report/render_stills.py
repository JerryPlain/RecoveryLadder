"""Draw the single scenes of the README's figures: how a task begins as the policy learned it, askew, and swapped; how the two episodes of the
video fail; who takes over after the stop; and what the robot's two cameras see when the first alarm rings.

    python scripts/report/render_stills.py t5_val277 --out <folder>

Runs with LIBERO's Python, like render_moment.py.
"""
import argparse
from pathlib import Path

import imageio
import numpy as np

import storyboard
from render_moment import Scene

SIZE = (816, 816)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("askew", help="the episode that shows how the askew setting begins")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def draw(name, scene, size=SIZE, **camera):
        imageio.imwrite(args.out / f"{name}.png", np.asarray(scene.picture(size, **camera)))

    askew, swapped = (act["episode"] for act in storyboard.ACTS)
    draw("start_usual", Scene(args.askew, perturbed=False))
    draw("start_askew", Scene(args.askew))
    scene, (data, about) = Scene(swapped), storyboard.moment(swapped)
    draw("start_swapped", scene)
    scene.put(data["first"], data["corrections"][0, 0])
    draw("view_agent", scene, (512, 512), camera="agentview")
    draw("view_wrist", scene, (512, 512), camera="robot0_eye_in_hand")
    for name, ending, after in (("goes_on", "policy", 100), ("fresh_start", "restart", 54), ("agent", "agent", 10**6), ("fails_swapped", "correct", 10**6)):
        scene.put(storyboard.states(data, ending), about["stop"] + after)
        draw(name, scene)
    scene, (data, about) = Scene(askew), storyboard.moment(askew)
    scene.put(storyboard.states(data, "policy"), 10**6)
    draw("fails_askew", scene)


if __name__ == "__main__":
    main()
