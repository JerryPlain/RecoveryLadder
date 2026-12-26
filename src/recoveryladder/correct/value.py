"""The value: how far the policy, left alone, still is from success (the liveness value of arXiv 2605.11479, as Back on Track uses it).

V = 1 - 2 gamma^k when k steps are left: -1 is success, +1 never. It is learned from the policy's own episodes, labelled only by whether
they succeeded, in two stages:

    stage 1   the final state of a success is a goal, label -1; every other state +1
    stage 2   labels from the stage-1 network, clamped by what happened: a success is never rated closer than it was, a failure never
              closer than the steps it had left

Both stages regress on the Bellman target (1 - gamma) + gamma min{label, V(next)} (Back on Track, Eq. 1), tie the last row of every episode to
its label, use no target network, and sample from a small prioritized replay buffer fed one shuffled batch at a time.
"""
import math

import numpy as np
import torch
from torch import nn

from recoveryladder.correct.features import STATE

GAMMA = 0.993
MEMBERS = 5                    # networks in the ensemble, each with its own seed; the value is their mean


class ValueMLP(nn.Module):
    """Linear(input, 512) and GELU, then four times Linear(512, 512), LayerNorm and GELU, then Linear(512, 1):
    1,846,273 parameters for 1544 inputs, Back on Track's "1.85M-parameter" value network."""

    def __init__(self, input_dim=STATE, width=512, layers=5):
        super().__init__()
        blocks = [nn.Linear(input_dim, width), nn.GELU()]
        for _ in range(layers - 1):
            blocks += [nn.Linear(width, width), nn.LayerNorm(width), nn.GELU()]
        self.net = nn.Sequential(*blocks, nn.Linear(width, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def value_of_steps(k, gamma=GAMMA):
    """The value of a state k steps before success."""
    return 1.0 - 2.0 * np.power(gamma, k)


def steps_of_value(v, gamma=GAMMA):
    """The steps to success a value stands for (infinite for +1)."""
    v = np.minimum(np.asarray(v, dtype=float), 1.0)
    with np.errstate(divide="ignore"):
        return np.log((1.0 - v) / 2.0) / math.log(gamma)


def outcome_labels(length, success):
    """Stage 1's labels of one episode."""
    labels = np.ones(length, dtype=np.float32)
    labels[-1] = -1.0 if success else 1.0
    return labels


def bootstrapped_labels(predicted, success, gamma=GAMMA):
    """Stage 2's labels of one episode from the stage-1 network's values. A success reached the goal k steps after a row, so the row is
    worth at most k steps; a failure did not reach it in the k steps it had left, so it is worth at least k + 1."""
    left = np.arange(len(predicted) - 1, -1, -1)              # steps from each row to the last
    if success:
        labels = np.clip(predicted, -1.0, value_of_steps(left, gamma))
    else:
        labels = np.clip(predicted, value_of_steps(left + 1, gamma), 1.0)
    labels[-1] = -1.0 if success else 1.0
    return labels.astype(np.float32)


def targets(v_next, labels, gamma=GAMMA):
    return (1 - gamma) + gamma * torch.minimum(labels, v_next)


class Transitions:
    """All rows of a set of episodes on one device: inputs, labels, the row that follows, and which rows are an episode's last (nothing
    follows, so no Bellman loss, and tied to its label)."""

    def __init__(self, episodes, labels, device):
        """``episodes``: list of (x: (L, D) array, success); ``labels``: list of (L,) arrays."""
        self.x = torch.as_tensor(np.concatenate([x for x, _ in episodes]), dtype=torch.float32, device=device)
        self.labels = torch.as_tensor(np.concatenate(labels), dtype=torch.float32, device=device)
        self.last = torch.zeros(len(self.x), dtype=torch.bool, device=device)
        self.last[torch.as_tensor(np.cumsum([len(x) for x, _ in episodes]) - 1, device=device)] = True
        rows = torch.arange(len(self.x), device=device)
        self.next = torch.where(self.last, rows, rows + 1)

    def __len__(self):
        return len(self.x)


def losses(model, data, rows, gamma=GAMMA):
    """The Bellman error of each of the given rows, and the batch's loss at the episodes' ends."""
    v, v_next = model(data.x[rows]), model(data.x[data.next[rows]])
    target = torch.where(data.last[rows], v, targets(v_next, data.labels[rows], gamma))
    bellman = (v - target) ** 2
    boundary = (((v - data.labels[rows]) * data.last[rows].float()) ** 2).mean()
    return bellman, boundary


class PrioritizedBuffer:
    """A first-in-first-out buffer of row indices, sampled with probability proportional to priority ** alpha. New
    rows get priority 1, the largest a priority can be (priorities are squared Bellman errors clipped at 1)."""

    def __init__(self, capacity, alpha, device):
        self.rows = torch.zeros(capacity, dtype=torch.long, device=device)
        self.priority = torch.zeros(capacity, device=device)
        self.capacity, self.alpha, self.size, self.head = capacity, alpha, 0, 0

    def __len__(self):
        return self.size

    def extend(self, rows):
        slots = (self.head + torch.arange(len(rows), device=rows.device)) % self.capacity
        self.rows[slots], self.priority[slots] = rows, 1.0
        self.head = (self.head + len(rows)) % self.capacity
        self.size = min(self.size + len(rows), self.capacity)

    def sample(self, n, generator=None):
        """Buffer slots and the rows they hold."""
        weights = self.priority[:self.size] ** self.alpha
        slots = torch.multinomial(weights, n, replacement=True, generator=generator)
        return slots, self.rows[slots]

    def update(self, slots, errors, eps=1e-6):
        self.priority[slots] = torch.clamp(errors + eps, max=1.0)


def train_stage(model, data, epochs, seed, *, lr=1e-5, weight_decay=1e-4, batch=512, capacity=10_000,
                alpha=0.6, grad_steps=2, warmup=1_000, gamma=GAMMA, log_every=10):
    """One stage, with the liveness-value paper's settings as defaults. Every epoch the rows are shuffled and fed one batch at a time into the
    replay buffer; once it holds ``warmup`` rows, every batch fed is followed by ``grad_steps`` updates. The learning rate falls by
    a cosine to half its value. Returns the mean losses every ``log_every`` epochs."""
    device = data.x.device
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=math.ceil(len(data) / batch) * epochs,
                                                          eta_min=0.5 * lr)
    buffer = PrioritizedBuffer(capacity, alpha, device)
    log, sums, updates = [], torch.zeros(2, device=device), 0
    for epoch in range(epochs):
        order = torch.randperm(len(data), device=device, generator=generator)
        for start in range(0, len(data), batch):
            buffer.extend(order[start:start + batch])
            if len(buffer) < warmup:
                continue
            for _ in range(grad_steps):
                slots, rows = buffer.sample(batch, generator)
                bellman, boundary = losses(model, data, rows, gamma)
                loss = bellman.mean() + boundary
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                buffer.update(slots, bellman.detach())
                sums += torch.stack([bellman.mean(), boundary]).detach()
                updates += 1
            schedule.step()
        if (epoch + 1) % log_every == 0 or epoch + 1 == epochs:
            bellman_mean, boundary_mean = (sums / max(updates, 1)).tolist()
            log.append({"epoch": epoch + 1, "bellman": bellman_mean, "boundary": boundary_mean,
                        "lr": schedule.get_last_lr()[0]})
            sums, updates = torch.zeros(2, device=device), 0
    return log


@torch.no_grad()
def predict(model, x, batch=8192):
    """The model's values of rows x (a tensor), as a numpy array."""
    return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)]).cpu().numpy()
