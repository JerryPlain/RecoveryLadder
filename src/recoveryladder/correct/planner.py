"""Small corrections of the policy's actions, found by searching in the world model (Back on Track, Sec. IV-B.3).

The policy is asked once for a chunk of actions. Candidates are that chunk plus a correction, drawn along the 13 directions in which
recorded chunks vary most, so that a correction moves the way the policy moves; the gripper is left alone. The world model imagines
every candidate for ten steps, the value scores what it imagined, and the cross-entropy method refits the draws to the best ones a few
times. The first five steps of the best candidate are executed.

From the paper: the basis (13 directions of ten-step chunks), the scale 0.6 and the summed value as the score. Ours: 256 candidates,
26 elites, 5 rounds; the refit is a mean and a deviation per direction; the best candidate of all rounds is taken; arm actions are clipped
to [-1, 1], as the controller does.
"""
import numpy as np
import torch

HORIZON, ARM, DIRECTIONS, SCALE = 10, 6, 13, 0.6
CANDIDATES, ELITES, ROUNDS = 256, 26, 5


class ActionBasis:
    """The directions in which ten-step chunks of arm actions vary most, and how much (standard deviations)."""

    def __init__(self, directions, deviations):
        self.directions, self.deviations = directions, deviations          # (HORIZON * ARM, k) and (k,)

    @classmethod
    def fit(cls, episodes, k=DIRECTIONS):
        """From the recorded actions of many episodes, arrays (T, 7): all windows of ten consecutive ones."""
        chunks = np.concatenate([np.stack([a[i:i + HORIZON, :ARM].reshape(-1) for i in range(len(a) - HORIZON + 1)])
                                 for a in episodes if len(a) >= HORIZON])
        variances, directions = np.linalg.eigh(np.cov(chunks, rowvar=False))
        order = np.argsort(variances)[::-1][:k]
        return cls(directions[:, order], np.sqrt(np.clip(variances[order], 0, None)))


def generator_for(episode_seed, step, device):
    """The planner's random numbers at one step, from (episode seed, step) alone, so that an episode repeats on its own."""
    generator = torch.Generator(device=device)
    generator.manual_seed(int(np.random.SeedSequence([episode_seed, step]).generate_state(1)[0]))
    return generator


def corrected(chunk, coefficients, basis):
    """The policy's ``chunk`` (H, 7) moved by n corrections given as ``coefficients`` (n, k) of the basis: (n, H, 7)."""
    directions = torch.as_tensor(basis.directions, dtype=torch.float32, device=chunk.device)
    arm = (chunk[:, :ARM].reshape(-1) + coefficients @ directions.T).clamp(-1, 1).reshape(len(coefficients), HORIZON, ARM)
    return torch.cat([arm, chunk[:, ARM:].expand(len(coefficients), -1, -1)], -1)


def score(actions, state, world_model, value):
    """The value summed over the ten imagined states, for each of n action sequences; lower is better."""
    return value(world_model.rollout(state.expand(len(actions), -1), actions)).sum(1)


def search(chunk, state, world_model, value, basis, generator, candidates=CANDIDATES, elites=ELITES, rounds=ROUNDS, scale=SCALE):
    """The best sequence (H, 7) around the policy's ``chunk`` from ``state``. ``value`` maps states to numbers."""
    device, k = state.device, len(basis.deviations)
    mean, deviation = torch.zeros(k, device=device), scale * torch.as_tensor(basis.deviations, dtype=torch.float32, device=device)
    best, lowest = None, float("inf")
    for _ in range(rounds):
        coefficients = mean + deviation * torch.randn(candidates, k, device=device, generator=generator)
        actions = corrected(chunk, coefficients, basis)
        scores = score(actions, state, world_model, value)
        order = scores.argsort()
        if scores[order[0]] < lowest:
            best, lowest = actions[order[0]], scores[order[0]].item()
        mean, deviation = coefficients[order[:elites]].mean(0), coefficients[order[:elites]].std(0)
    return best
