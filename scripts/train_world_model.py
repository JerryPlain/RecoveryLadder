"""Train the world model (correct/world_model.py) and fit the directions of a correction (correct/planner.py) on the same episodes.

    python scripts/train_world_model.py --features runs/askew/inputs/<run> --out checkpoints/t0

Runs with the models' Python, about 3.2 hours on an A40.
"""
import argparse

import numpy as np
import torch

from recoveryladder.correct import checkpoint, world_model
from recoveryladder.correct.features import episodes_in
from recoveryladder.correct.planner import ActionBasis


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--features", required=True, help="a run of replay.py and encode.py")
    parser.add_argument("--out", required=True, help="the task's checkpoint folder")
    parser.add_argument("--updates-per-stage", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    episodes = [(states, actions) for states, actions, _ in episodes_in(args.features)]
    torch.manual_seed(args.seed)
    model = world_model.WorldModel()
    model.fit_normalization(np.concatenate([s for s, _ in episodes]), np.concatenate([a for _, a in episodes]))
    model.to(device)
    losses = world_model.train(model, world_model.Windows(episodes, model, device), updates_per_stage=args.updates_per_stage,
                               seed=args.seed)
    checkpoint.save(args.out, "world_model", model, {**vars(args), "episodes": len(episodes), "losses": losses})
    basis = ActionBasis.fit([a for _, a in episodes])
    np.savez(f"{args.out}/action_basis.npz", directions=basis.directions, deviations=basis.deviations)
    print(losses[-1], flush=True)


if __name__ == "__main__":
    main()
