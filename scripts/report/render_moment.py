"""Draw the scenes of the video (storyboard.py) from the recorded states, larger than the policy ever saw them.

    for k in $(seq 0 11); do python scripts/report/render_moment.py --out <folder> --part $k 12 & done

Runs with LIBERO's Python; on a machine without a GPU, MUJOCO_GL=osmesa draws in software, about a second a picture.
"""
import argparse
from pathlib import Path

import imageio
import mujoco
import numpy as np

import storyboard
from recoveryladder import episodes, loop

BIG, SMALL = (1290, 1080), (816, 816)                          # width and height drawn; hero.py shows them at 1 / 1.5 and 1 / 2
VIEWS = {BIG: ((-0.07, -0.03, 1.05), 1.12, -23), SMALL: ((-0.07, -0.03, 1.10), 1.22, -20)}       # looked at, distance, elevation


class Scene:
    """The episode's simulator, shown in any recorded state, between two steps as well."""

    def __init__(self, name, perturbed=True):
        self.name = name
        task, split = int(name[1]), "dev" if name[3] == "s" else name[3:-3]                         # t9_s18, or t9_val012
        episode = next(e for e in (episodes.swapped if split == "dev" else episodes.askew)(task, split) if e["name"] == name)
        start = episodes.begin(episode)
        if not perturbed:
            start.pop("perturbation", None)
        self.env = loop.make_env(episode["scene"])
        begun = loop.run_episode(self.env, policy=None, prompt=None, max_steps=0, **start)          # where the fixtures stand is not in the states
        assert not begun.error, begun.error
        self.sim = self.env.env.sim
        self.model, self.data = self.sim.model._model, self.sim.data._data
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = 1600, 1200
        self.model.vis.quality.shadowsize = 4096
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 0
        self.option.geomgroup[1] = 1                           # robosuite's visual geometry, without the collision shapes
        self.option.sitegroup[:] = 0
        self.renderers = {}

    def put(self, states, step):
        i = min(int(step), len(states) - 1)
        j = min(i + 1, len(states) - 1)
        self.sim.set_state_from_flattened(states[i] + (step - i) * (states[j] - states[i]))
        mujoco.mj_normalizeQuat(self.model, self.data.qpos)
        self.sim.forward()

    def picture(self, size, camera):
        """``camera`` is the azimuth of ours, or the name of one of the robot's."""
        if size not in self.renderers:
            self.renderers[size] = mujoco.Renderer(self.model, size[1], size[0])
        if not isinstance(camera, str):
            ours = mujoco.MjvCamera()
            ours.lookat[:], ours.distance, ours.elevation = VIEWS[size]
            ours.azimuth, camera = camera, ours
        self.renderers[size].update_scene(self.data, camera, self.option)
        return self.renderers[size].render()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("K", "N"), help="only every N-th picture, from the K-th")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data, about = storyboard.moment()
    first, second = storyboard.first_part(data, about), storyboard.second_part(about)
    jobs = [("first", i, step, BIG, 208 - 12 * i / len(first)) for i, step in enumerate(first)]
    for ending, steps in second.items():
        jobs += [(ending, i, step, SMALL, 196) for i, step in enumerate(steps) if i == 0 or step != steps[i - 1]]
    scene = Scene(about["episode"])
    for name, i, step, size, azimuth in jobs[args.part[0]::args.part[1]]:
        scene.put(data[name], step)
        imageio.imwrite(args.out / f"{name}_{i:04d}.jpg", np.asarray(scene.picture(size, azimuth)), quality=95)


if __name__ == "__main__":
    main()
