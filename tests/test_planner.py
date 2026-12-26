"""The alarm on a value that goes wrong at a known step, the basis on chunks of known structure, and the search in a toy world whose
best correction is known."""
import numpy as np
import torch

from recoveryladder.correct import planner
from recoveryladder.correct.alarm import Alarm, first_alarm, smoothed, threshold


def test_the_alarm():
    assert threshold(60) == 0.5 and threshold(0) > 0.997 and threshold(120) < 0.01
    assert np.allclose(smoothed([1, 2, 3, 4]), [1, 1.5, 2, 3])
    values, alarm = [0.0] * 100 + [0.9] * 5, Alarm()
    assert first_alarm(values) == 100 == [alarm.hear(v) for v in values].index(True)
    assert first_alarm([0.9] * 30) is None                                 # early on, 0.9 is still allowed


def test_the_basis_finds_the_dominant_motion():
    rng, episodes = np.random.default_rng(0), []
    for _ in range(30):                                                    # every episode moves steadily along z, with a little noise
        arm = rng.normal(0, 1) * np.array([0, 0, 1, 0, 0, 0]) + rng.normal(0, 0.05, (60, 6))
        episodes.append(np.concatenate([arm, np.ones((60, 1))], 1))
    basis = planner.ActionBasis.fit(episodes, k=3)
    first = np.abs(basis.directions[:, 0].reshape(planner.HORIZON, planner.ARM))
    assert np.allclose(first[:, 2], 1 / np.sqrt(10), atol=0.02) and first[:, [0, 1, 3, 4, 5]].max() < 0.05
    assert basis.deviations[0] > 5 * basis.deviations[1]


class World:
    """The state moves by a tenth of the first three arm commands."""

    def rollout(self, state, actions):
        return state[:, None] + torch.cumsum(actions[..., :3], 1) * 0.1


def test_the_search_heads_for_the_goal_and_leaves_the_gripper_alone():
    rng, goal = np.random.default_rng(1), torch.tensor([0.5, -0.3, 0.2])
    basis = planner.ActionBasis.fit([np.concatenate([rng.uniform(-1, 1, (40, 6)), np.ones((40, 1))], 1) for _ in range(20)])
    chunk, state = torch.tensor([[0.0] * 6 + [-1.0]] * planner.HORIZON), torch.zeros(3)

    def distance(states):
        return ((states - goal) ** 2).sum(-1)

    def search():
        return planner.search(chunk, state, World(), distance, basis, planner.generator_for(0, 0, "cpu"))

    best = search()
    before, after = (planner.score(a[None], state, World(), distance).item() for a in (chunk, best))
    assert after < 0.5 * before and torch.equal(best[:, 6], chunk[:, 6]) and best[:, :6].abs().max() <= 1
    assert torch.equal(best, search())                                     # the same episode and step, the same correction
