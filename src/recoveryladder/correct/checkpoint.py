"""Everything the first rung needs for one task, in one folder:

    value_0.pt ... value_4.pt    the value networks                        (scripts/train_value.py)
    world_model.pt               the world model, with its standardization (scripts/train_world_model.py)
    action_basis.npz             the directions and sizes of a correction  (scripts/train_world_model.py)

Next to each of them, a .json says how it was made.
"""
import json
from pathlib import Path

import numpy as np
import torch

from recoveryladder.correct.planner import ActionBasis
from recoveryladder.correct.value import MEMBERS, ValueMLP
from recoveryladder.correct.world_model import WorldModel
from recoveryladder.runs import manifest


class Ensemble(torch.nn.Module):
    """The value: the mean of its members."""

    def __init__(self, members):
        super().__init__()
        self.members = torch.nn.ModuleList(members)

    def forward(self, states):
        return torch.stack([net(states) for net in self.members]).mean(0)


def save(folder, name, model, about):
    """A trained network as <name>.pt, and what it was made from as <name>.json."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, folder / f"{name}.pt")
    (folder / f"{name}.json").write_text(json.dumps({**about, "made_by": manifest()}, indent=2, default=str))


def restore(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def load(folder, device="cpu"):
    """(value, world model, action basis), ready to use."""
    folder = Path(folder)
    value = Ensemble([restore(ValueMLP(), folder / f"value_{m}.pt") for m in range(MEMBERS)])
    basis = np.load(folder / "action_basis.npz")
    return (value.to(device).eval(), restore(WorldModel(), folder / "world_model.pt").to(device).eval(),
            ActionBasis(basis["directions"], basis["deviations"]))
