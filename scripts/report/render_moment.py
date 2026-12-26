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

SIZE = (936, 714)                                                                # drawn at 1.5 times what hero.py shows
TABLE = ((-0.07, -0.03, 1.10), 1.22, 196, -20)                                   # looked at, distance, azimuth, elevation
CLOSE = (0.42, 0.58)                                                             # distance of the close view in each act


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

    def hand(self, states, steps):
        """Where the point between the fingers is at these steps."""
        path = []
        for step in steps:
            self.put(states, step)
            path.append(np.array(self.sim.data.get_site_xpos("gripper0_grip_site")))
        return np.array(path)

    def picture(self, size, camera=TABLE):
        """``camera`` is (looked at, distance, azimuth, elevation), or the name of one of the robot's."""
        if size not in self.renderers:
            self.renderers[size] = mujoco.Renderer(self.model, size[1], size[0])
        if not isinstance(camera, str):
            ours = mujoco.MjvCamera()
            ours.lookat[:], ours.distance, ours.azimuth, ours.elevation = camera
            camera = ours
        self.renderers[size].update_scene(self.data, camera, self.option)
        return self.renderers[size].render()


def between(near, share):
    """The camera on its way from the whole table to ``near``."""
    return tuple(np.array(a, float) + share * (np.array(b, float) - np.array(a, float)) for a, b in zip(TABLE, near))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("K", "N"), help="only every N-th picture, from the K-th")
    parser.add_argument("--act", type=int, choices=(1, 2), help="only this act")
    parser.add_argument("--only", type=int, nargs="*", help="only these frames of each act")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for number, act in enumerate(storyboard.ACTS):
        if args.act not in (None, number + 1):
            continue
        frames = storyboard.timeline(act)
        for side, column in (("left", 0), ("right", 1)):
            shown = frames[:, [column, 2]]
            jobs += [(number, side, i, *shown[i]) for i in range(len(shown))                          # a picture that stands still is drawn once
                     if (i in args.only if args.only else i == 0 or not np.allclose(shown[i], shown[i - 1]))]
    scenes = {}
    for number, side, i, step, close in jobs[args.part[0]::args.part[1]]:
        act = storyboard.ACTS[number]
        if number not in scenes:
            data, about = storyboard.moment(act["episode"])
            scene, whole = Scene(act["episode"]), {s: storyboard.states(data, act[s]) for s in ("left", "right")}
            ahead = {s: scene.hand(whole[s], about["stop"] + np.arange(storyboard.STEPS_AHEAD + 1)) for s in whole}
            near = (ahead["left"][0], CLOSE[number], 215, -14)
            scenes[number] = scene, whole, near
            if args.part[0] == 0:                              # for hero.py, which draws the hand's two paths over the picture
                np.savez(args.out / f"act{number + 1}.npz", fovy=scene.model.vis.global_.fovy, camera=np.hstack(near), **ahead)
        scene, whole, near = scenes[number]
        scene.put(whole[side], step)
        imageio.imwrite(args.out / f"act{number + 1}_{side}_{i:04d}.jpg", np.asarray(scene.picture(SIZE, between(near, close))), quality=95)


if __name__ == "__main__":
    main()
