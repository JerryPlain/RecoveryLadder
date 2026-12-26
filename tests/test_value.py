"""The value: what it encodes, the labels and targets of both stages, and that training on a short chain learns it."""
import numpy as np
import pytest
import torch

from recoveryladder.correct import value as V


def test_a_value_stands_for_steps():
    steps = np.array([1, 10, 99, 300])
    assert V.value_of_steps(0) == -1 and np.allclose(V.steps_of_value(V.value_of_steps(steps)), steps)
    assert np.isinf(V.steps_of_value(1.0)) and abs(V.value_of_steps(99)) < 0.01


def test_the_network_has_the_papers_size():
    assert sum(p.numel() for p in V.ValueMLP().parameters()) == 1_846_273


def test_steps_to_success_solve_the_first_stages_equation():
    labels = torch.tensor(V.outcome_labels(12, True))
    assert labels.tolist() == [1] * 11 + [-1] and V.outcome_labels(6, False).tolist() == [1] * 6
    v = torch.tensor(V.value_of_steps(np.arange(11, -1, -1)), dtype=torch.float32)
    assert torch.allclose(V.targets(v[1:], labels[:-1]), v[:-1], atol=1e-6)


def test_the_second_stages_labels_respect_what_happened():
    left = np.arange(7, -1, -1)
    success = V.bootstrapped_labels(np.ones(8), True)                       # too pessimistic: at most the steps it took
    failure = V.bootstrapped_labels(-np.ones(8), False)                     # too optimistic: at least the steps it had left
    assert np.allclose(success, V.value_of_steps(left)) and success[-1] == -1
    assert np.allclose(failure[:-1], V.value_of_steps(left + 1)[:-1]) and failure[-1] == 1
    assert np.allclose(V.bootstrapped_labels(np.full(8, 0.95), False)[:2], 0.95)


def test_rows_stay_within_their_episode():
    data = V.Transitions([(np.zeros((4, 3)), True), (np.ones((5, 3)), False)], [V.outcome_labels(4, True), V.outcome_labels(5, False)], "cpu")
    assert torch.nonzero(data.last)[:, 0].tolist() == [3, 8] and data.next.tolist() == [1, 2, 3, 3, 5, 6, 7, 8, 8]


def test_the_buffer_forgets_the_oldest_and_prefers_the_worst():
    buffer = V.PrioritizedBuffer(capacity=4, alpha=0.6, device="cpu")
    buffer.extend(torch.arange(3))
    buffer.extend(torch.arange(10, 13))
    assert sorted(buffer.rows.tolist()) == [2, 10, 11, 12]
    buffer.update(torch.arange(4), torch.tensor([1.0, 0.0, 0.0, 0.0]))
    _, rows = buffer.sample(1000, torch.Generator().manual_seed(0))
    assert (rows == buffer.rows[0]).float().mean() > 0.9


def test_training_learns_the_steps_of_a_chain():
    x = np.eye(30, dtype=np.float32)
    data = V.Transitions([(x, True)] * 2, [V.outcome_labels(30, True)] * 2, "cpu")
    torch.manual_seed(0)
    net = V.ValueMLP(input_dim=30, width=64, layers=2)
    V.train_stage(net, data, epochs=150, seed=0, lr=3e-3, batch=16, warmup=16, capacity=64, log_every=50)
    v = V.predict(net, torch.as_tensor(x))
    assert v[-1] < -0.9 and v[0] > v[15] > v[-2] and v[0] == pytest.approx(V.value_of_steps(29), abs=0.1)
