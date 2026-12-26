"""Where the world model saw the hand go in each correction, to be put next to where it went (docs/index.html).

    python scripts/report/imagine.py t0_s17 t9_s18 t5_s18 --draw <folder>       LIBERO's Python: what the robot saw where a correction began
    python scripts/report/imagine.py t0_s17 t9_s18 t5_s18 --from <folder>       the models' Python: the world model, asked once more

Writes results/moments/<episode>_imagined.npz: ``step`` (corrections), and ``hand`` (corrections, 5, 8), the policy's state as imagined after each of
the five executed steps: the point between the fingers, its axis-angle, the two fingers. The world model predicts no pictures, only their
embeddings, so the hand is all of it that can be drawn. The run kept the value of what was imagined, not the state, so this is worked out again
with the same weights, the same start and the same actions. The pictures are drawn without a GPU here, which moves the imagined hand by 3 mm in
the median and 5 mm at most (14 steps of t0_val241, against the embeddings of the run).
"""
import argparse
from pathlib import Path

import numpy as np

import storyboard
from recoveryladder.loop import CHUNK

OUT = storyboard.REPO / "results" / "moments"


def draw(episode, folder):
    from recoveryladder import loop
    from render_moment import Scene
    data, _ = storyboard.moment(episode)
    scene, seen = Scene(episode), []
    for step in data["corrections"][:, 0]:
        scene.put(data["first"], step)
        seen.append(loop.preprocess(scene.env.env._get_observations(force_update=True)))
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{episode}.npz", **{k: np.array(v) for k, v in zip(("agent", "wrist", "state"), zip(*seen))})


def imagine(episode, folder, checkpoints, encoder):
    import torch
    from recoveryladder.correct import checkpoint
    from recoveryladder.correct.features import CAMERA
    data, _ = storyboard.moment(episode)
    seen, steps = np.load(folder / f"{episode}.npz"), data["corrections"][:, 0].astype(int)
    _, world_model, _ = checkpoint.load(checkpoints / episode.split("_")[0], "cpu")
    start = torch.as_tensor(encoder.states(seen["agent"], seen["wrist"], seen["state"].astype(np.float32)))
    actions = torch.as_tensor(np.stack([data["first_actions"][s:s + CHUNK] for s in steps]), dtype=torch.float32)
    with torch.no_grad():
        hand = world_model.rollout(start, actions)[..., 2 * CAMERA:].numpy()
    np.savez_compressed(OUT / f"{episode}_imagined.npz", step=steps, hand=hand)
    print(episode, "steps", steps.tolist(), "imagined hand after five", hand[:, -1, :3].astype(float).round(3).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("episodes", nargs="+")
    way = parser.add_mutually_exclusive_group(required=True)
    way.add_argument("--draw", type=Path)
    way.add_argument("--from", type=Path, dest="seen")
    parser.add_argument("--checkpoints", type=Path, default=storyboard.REPO / "checkpoints")
    args = parser.parse_args()
    if args.seen:
        from recoveryladder.correct.features import Encoder
        encoder = Encoder("cpu")
    for episode in args.episodes:
        draw(episode, args.draw) if args.draw else imagine(episode, args.seen, args.checkpoints, encoder)


if __name__ == "__main__":
    main()
