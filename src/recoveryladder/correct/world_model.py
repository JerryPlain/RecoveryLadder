"""The world model: from a state and an action, the next state, in the 1544 numbers of features.py.

From the paper (Sec. IV-B.1): one step at a time, s_{t+1} = phi(s_t, a_t); a four-layer ViT with sinusoidal positions and 29.6 M
parameters, after DINO-WM (arXiv 2411.04983); trained on its own predictions, the squared errors of kappa steps summed, kappa growing
from 1 to 16. Ours, where the paper is silent: four tokens per step (the two camera embeddings as they are; the policy's state and the
action each mapped to the width), width 768 with ViT-Base's 12 heads and 3072-wide MLP, which gives 29,553,416 parameters; the next state
predicted as a change; states and actions standardized; kappa = 1, 2, 4, 8, 16.
"""
import math

import numpy as np
import torch
from torch import nn

from recoveryladder.correct.features import ACTION, CAMERA, PROPRIO

CURRICULUM = (1, 2, 4, 8, 16)


def sinusoidal(positions, width):
    """The fixed sinusoidal encoding of each position (Vaswani et al.), (positions, width)."""
    pos = torch.arange(positions, dtype=torch.float32)[:, None]
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, width, 2, dtype=torch.float32) / width)
    table = torch.zeros(positions, width)
    table[:, 0::2], table[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return table


class WorldModel(nn.Module):
    """phi(s, a) -> s'. Inside it works on standardized states z and actions u; ``step`` and ``rollout`` take and return raw
    states. The camera embeddings are tokens as they are, so ``camera`` is also the width."""

    def __init__(self, camera=CAMERA, proprio=PROPRIO, action=ACTION, layers=4, heads=12, mlp=3072, dropout=0.1):
        super().__init__()
        self.camera, self.proprio = camera, proprio
        state = 2 * camera + proprio
        for name, size in (("s_mean", state), ("s_std", state), ("a_mean", action), ("a_std", action)):
            self.register_buffer(name, torch.zeros(size) if "mean" in name else torch.ones(size))
        self.register_buffer("positions", sinusoidal(4, camera))
        self.proprio_in, self.action_in = nn.Linear(proprio, camera), nn.Linear(action, camera)
        block = nn.TransformerEncoderLayer(camera, heads, mlp, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, norm=nn.LayerNorm(camera), enable_nested_tensor=False)
        self.agent_out, self.wrist_out = nn.Linear(camera, camera), nn.Linear(camera, camera)
        self.proprio_out = nn.Linear(camera, proprio)

    def fit_normalization(self, states, actions):
        """Mean and deviation of every state and action dimension, from training data (arrays)."""
        for name, x in (("s", states), ("a", actions)):
            x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
            getattr(self, f"{name}_mean").copy_(x.mean(0))
            getattr(self, f"{name}_std").copy_(x.std(0).clamp(min=1e-6))

    def step_normalized(self, z, u):
        """The next standardized state from standardized z (B, 1544) and u (B, 7)."""
        c = self.camera
        tokens = torch.stack([z[:, :c], z[:, c:2 * c], self.proprio_in(z[:, 2 * c:]), self.action_in(u)], 1)
        h = self.encoder(tokens + self.positions)
        change = torch.cat([self.agent_out(h[:, 0]), self.wrist_out(h[:, 1]), self.proprio_out(h[:, 2])], -1)
        return z + change

    def normalize(self, s=None, a=None):
        return ((s - self.s_mean) / self.s_std if s is not None else None,
                (a - self.a_mean) / self.a_std if a is not None else None)

    def step(self, s, a):
        z, u = self.normalize(s, a)
        return self.step_normalized(z, u) * self.s_std + self.s_mean

    def rollout(self, s0, actions):
        """Imagined states after each of the actions (B, H, 7) from s0 (B, 1544): (B, H, 1544)."""
        z, u = self.normalize(s0, actions)
        out = []
        for i in range(actions.shape[1]):
            z = self.step_normalized(z, u[:, i])
            out.append(z)
        return torch.stack(out, 1) * self.s_std + self.s_mean


class Windows:
    """The training data as windows of kappa + 1 consecutive states and their kappa actions, never across episodes.
    Standardized with the model's statistics and kept on one device."""

    def __init__(self, episodes, model, device):
        """``episodes``: list of (states (T + 1, 1544), actions (T, 7)) arrays."""
        states = np.concatenate([s for s, _ in episodes])
        actions = np.concatenate([np.concatenate([a, np.zeros((1, a.shape[1]))]) for _, a in episodes])  # row-aligned
        self.z, self.u = model.normalize(torch.as_tensor(states, dtype=torch.float32, device=device),
                                         torch.as_tensor(actions, dtype=torch.float32, device=device))
        ends = np.cumsum([len(s) for s, _ in episodes]) - 1                     # each episode's last row
        self.last = torch.as_tensor(np.repeat(ends, [len(s) for s, _ in episodes]), device=device)
        self.device = device

    def starts(self, kappa):
        """Rows from which kappa more states follow within the same episode."""
        rows = torch.arange(len(self.z), device=self.device)
        return rows[rows + kappa <= self.last]

    def sample(self, n, kappa, generator=None, starts=None):
        starts = self.starts(kappa) if starts is None else starts
        pick = starts[torch.randint(len(starts), (n,), device=self.device, generator=generator)]
        offsets = torch.arange(kappa + 1, device=self.device)
        return self.z[pick[:, None] + offsets], self.u[pick[:, None] + offsets[:-1]]


def rollout_errors(model, z, u):
    """Mean squared error per imagined step (standardized), (B, kappa), rolling out from the true z[:, 0]."""
    pred, errors = z[:, 0], []
    for j in range(u.shape[1]):
        pred = model.step_normalized(pred, u[:, j])
        errors.append(((pred - z[:, j + 1]) ** 2).mean(-1))
    return torch.stack(errors, 1)


def train(model, data, *, updates_per_stage, batch=256, lr=3e-4, weight_decay=1e-4, curriculum=CURRICULUM, seed=0,
          log_every=500):
    """The rollout-length curriculum: for each kappa in turn, ``updates_per_stage`` AdamW updates on the summed
    errors of kappa-step rollouts from true states, the learning rate annealed by a cosine to a tenth within each
    stage. Returns the losses every ``log_every`` updates."""
    generator = torch.Generator(device=data.device)
    generator.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    log = []
    model.train()
    for kappa in curriculum:
        starts, total, count = data.starts(kappa), torch.zeros((), device=data.device), 0
        for i in range(updates_per_stage):
            for group in optimizer.param_groups:
                group["lr"] = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * i / updates_per_stage)))
            z, u = data.sample(batch, kappa, generator, starts)
            loss = rollout_errors(model, z, u).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, count = total + loss.detach(), count + 1
            if (i + 1) % log_every == 0 or i + 1 == updates_per_stage:
                log.append({"kappa": kappa, "update": i + 1, "loss": (total / count).item(),
                            "lr": optimizer.param_groups[0]["lr"]})
                total, count = torch.zeros((), device=data.device), 0
    model.eval()
    return log
