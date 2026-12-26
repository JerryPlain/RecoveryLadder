"""Train one member of the value ensemble (correct/value.py). Both stages start from the same weights, drawn from the member's seed.

    for m in 0 1 2 3 4; do python scripts/train_value.py --features runs/askew/inputs/<run> --out checkpoints/t0 --member $m & done

Runs with the models' Python; the five share one GPU (24 GB are plenty) and take about 4.5 hours on an A40.
"""
import argparse

import numpy as np
import torch

from recoveryladder.correct import checkpoint, value
from recoveryladder.correct.features import episodes_in


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--features", required=True, help="a run of replay.py and encode.py")
    parser.add_argument("--out", required=True, help="the task's checkpoint folder")
    parser.add_argument("--member", type=int, choices=range(value.MEMBERS), required=True)
    parser.add_argument("--epochs", type=int, default=5000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    episodes = [(states, success) for states, _, success in episodes_in(args.features)]
    labels, losses = [value.outcome_labels(len(states), success) for states, success in episodes], {}
    for stage in (1, 2):
        data = value.Transitions(episodes, labels, device)
        torch.manual_seed(args.member)
        model = value.ValueMLP().to(device)
        losses[f"stage {stage}"] = value.train_stage(model, data, args.epochs, seed=args.member)
        print(f"stage {stage}:", losses[f"stage {stage}"][-1], flush=True)
        if stage == 1:                                                                     # the second stage's labels come from the first
            predicted = np.split(value.predict(model, data.x), np.cumsum([len(states) for states, _ in episodes])[:-1])
            labels = [value.bootstrapped_labels(p, success) for p, (_, success) in zip(predicted, episodes)]
    checkpoint.save(args.out, f"value_{args.member}", model, {**vars(args), "episodes": len(episodes), "losses": losses})


if __name__ == "__main__":
    main()
