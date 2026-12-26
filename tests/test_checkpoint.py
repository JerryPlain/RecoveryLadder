"""What is saved is what is loaded, and the correction server answers with it."""
import numpy as np
import pytest
import torch

from recoveryladder.correct import checkpoint, value, world_model
from recoveryladder.correct.features import STATE


@pytest.fixture
def folder(tmp_path):
    rng = np.random.default_rng(0)
    members = [value.ValueMLP() for _ in range(value.MEMBERS)]
    for m, net in enumerate(members):
        checkpoint.save(tmp_path, f"value_{m}", net, {"member": m})
    model = world_model.WorldModel()
    checkpoint.save(tmp_path, "world_model", model, {})
    np.savez(tmp_path / "action_basis.npz", directions=np.linalg.qr(rng.normal(size=(60, 13)))[0], deviations=np.ones(13) * 0.1)
    return tmp_path, members, model


def test_saved_and_loaded(folder):
    path, members, model = folder
    ensemble, loaded, basis = checkpoint.load(path)
    x = torch.randn(3, STATE)
    with torch.no_grad():
        assert torch.allclose(ensemble(x), sum(net(x) for net in members) / 5, atol=1e-6)
        assert torch.allclose(loaded.step(x, torch.zeros(3, 7)), model.eval().step(x, torch.zeros(3, 7)))
    assert basis.directions.shape == (60, 13) and (path / "value_0.json").is_file()
