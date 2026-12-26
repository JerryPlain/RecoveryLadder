"""Are a task's value and world model good enough to correct with? Checked on episodes they were not trained on, before any correction is tried.

    the value          rings in at least 80 % of the episodes that failed and in at most 30 % of those that succeeded
    the world model    1, 5, 10 and 16 steps ahead it beats "nothing changes"; with the actions of other moments it is at least 20 %
                       worse, so it listens to them; what the value says of the tenth imagined state goes with what it says of the real
                       one (correlation at least 0.8)

    python scripts/check_models.py --checkpoint checkpoints/t0 --features runs/askew/inputs/<validation run> --tag t0

Runs with the models' Python; a CPU is enough.
"""
import argparse

import numpy as np
import torch

from recoveryladder.correct import checkpoint, value, world_model
from recoveryladder.correct.alarm import first_alarm
from recoveryladder.correct.features import episodes_in
from recoveryladder.runs import Run
from recoveryladder.stats import wilson

AHEAD, WINDOWS, BATCH = (1, 5, 10, 16), 4096, 512


def check_value(net, episodes):
    """In how many failures and successes the alarm would ring, and when; nothing is corrected."""
    rang = {True: [], False: []}
    for states, _, success in episodes:
        rang[success].append(first_alarm(value.predict(net, torch.as_tensor(states[:-1], device=next(net.parameters()).device))))
    share = {name: {"share": np.mean([a is not None for a in rang[s]]), "of": len(rang[s]),
                    "interval": wilson(sum(a is not None for a in rang[s]), len(rang[s]))}
             for name, s in (("failures_alarmed", False), ("successes_alarmed", True))}
    steps = [a for a in rang[False] if a is not None]
    return {**share, "failures_alarmed_at_step": np.percentile(steps, [25, 50, 75]).tolist() if steps else None,
            "passes": bool(share["failures_alarmed"]["share"] >= 0.8 and share["successes_alarmed"]["share"] <= 0.3)}


def check_world_model(model, net, episodes, device):
    """Imagined against real, from ``WINDOWS`` random moments."""
    data = world_model.Windows([(s, a) for s, a, _ in episodes], model, device)
    z, u = data.sample(WINDOWS, max(AHEAD), torch.Generator(device=device).manual_seed(0))
    others = u[torch.randperm(len(u), device=device, generator=torch.Generator(device=device).manual_seed(1))]
    batches = range(0, len(z), BATCH)
    errors = torch.cat([world_model.rollout_errors(model, z[i:i + BATCH], u[i:i + BATCH]) for i in batches])
    deaf = torch.cat([world_model.rollout_errors(model, z[i:i + BATCH, :11], others[i:i + BATCH, :10])[:, -1] for i in batches])
    still = ((z[:, 1:] - z[:, :1]) ** 2).mean(-1)
    raw = z * model.s_std + model.s_mean
    imagined = torch.cat([model.rollout(raw[i:i + BATCH, 0], u[i:i + BATCH, :10] * model.a_std + model.a_mean)[:, -1] for i in batches])
    correlation = np.corrcoef(value.predict(net, imagined), value.predict(net, raw[:, 10]))[0, 1]
    ahead = {k: {"error": errors[:, k - 1].mean().item(), "nothing_changes": still[:, k - 1].mean().item()} for k in AHEAD}
    ratio = (deaf.mean() / errors[:, 9].mean()).item()
    return {"steps_ahead": ahead, "error_with_other_actions": ratio, "value_correlation": correlation,
            "passes": bool(all(a["error"] < a["nothing_changes"] for a in ahead.values()) and ratio >= 1.2 and correlation >= 0.8)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--features", required=True, help="a run of replay.py and encode.py, not the one trained on")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, model, _ = checkpoint.load(args.checkpoint, device)
    episodes = list(episodes_in(args.features))
    Run("askew", "check_models", args.tag, vars(args), debug=args.debug).save_metrics(
        {"value": check_value(net, episodes), "world_model": check_world_model(model, net, episodes, device)})


if __name__ == "__main__":
    main()
