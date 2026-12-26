"""The world model: its size, its units, windows that stay within an episode, and that the curriculum learns a small world."""
import numpy as np
import torch

from recoveryladder.correct import world_model as W

SMALL = dict(camera=16, proprio=2, action=2, layers=1, heads=2, mlp=32)


def test_the_network_has_the_papers_size():
    assert sum(p.numel() for p in W.WorldModel().parameters()) == 29_553_416


def test_raw_and_standardized_steps_agree():
    torch.manual_seed(0)
    rng, model = np.random.default_rng(0), W.WorldModel(**SMALL).eval()
    states, actions = rng.normal(3, 2, (50, 34)), rng.normal(0, 5, (50, 2))
    model.fit_normalization(states, actions)
    s, a = torch.tensor(states[:4], dtype=torch.float32), torch.tensor(actions[:4], dtype=torch.float32)
    assert torch.allclose(model.step(s, a), model.step_normalized(*model.normalize(s, a)) * model.s_std + model.s_mean)
    assert torch.allclose(model.rollout(s, a[:, None])[:, 0], model.step(s, a))


def test_windows_stay_within_their_episode():
    model = W.WorldModel(camera=2, proprio=1, action=1, layers=1, heads=1, mlp=4)
    data = W.Windows([(np.arange(i, i + 20.0).reshape(4, 5), np.zeros((3, 1))) for i in (0, 100)], model, "cpu")
    assert data.starts(1).tolist() == [0, 1, 2, 4, 5, 6] and data.starts(3).tolist() == [0, 4] and not len(data.starts(4))
    z, u = data.sample(8, 3, torch.Generator().manual_seed(0))
    assert z.shape == (8, 4, 5) and u.shape == (8, 3, 1) and set(z[:, 0, 0].tolist()) <= {0.0, 100.0}


def test_the_curriculum_learns_what_actions_do():
    rng, episodes = np.random.default_rng(0), []
    effect = rng.normal(0, 0.3, (2, 18))
    for _ in range(20):
        actions = rng.uniform(-1, 1, (30, 2))
        episodes.append((np.cumsum(np.concatenate([rng.normal(0, 1, (1, 18)), actions @ effect]), 0), actions))
    torch.manual_seed(0)
    model = W.WorldModel(camera=8, proprio=2, action=2, layers=2, heads=2, mlp=32, dropout=0.0)
    model.fit_normalization(*(np.concatenate(x) for x in zip(*episodes)))
    data = W.Windows(episodes, model, "cpu")
    W.train(model, data, updates_per_stage=150, batch=64, lr=3e-3, curriculum=(1, 2, 4, 8), log_every=150)
    z, u = data.sample(256, 8, torch.Generator().manual_seed(1))
    with torch.no_grad():
        error = W.rollout_errors(model, z, u)[:, -1].mean()
        with_others = W.rollout_errors(model, z, u[torch.randperm(len(u))])[:, -1].mean()
    assert error < 0.3 * ((z[:, 0] - z[:, -1]) ** 2).mean() and with_others > 2 * error
