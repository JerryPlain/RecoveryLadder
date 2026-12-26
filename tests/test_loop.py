"""The episode loop with corrections: without an alarm it is the official client's; an alarm drops the rest of the policy's chunk, asks the
policy once, and gives five steps to the corrected chunk; two undelivered corrections in a row end the corrections."""
import numpy as np
import pytest

from recoveryladder import loop
from recoveryladder.stop import StopRule, delivered


class Env:
    """The state counts the steps."""

    def seed(self, s):
        pass

    def reset(self):
        self.t = 0

    def set_init_state(self, state):
        return {}

    def step(self, action):
        self.t += 1
        return {}, 0.0, False, {}

    def get_sim_state(self):
        return np.array([self.t], dtype=float)


class Policy:
    """Its k-th chunk is ten actions whose numbers are all k."""

    def __init__(self):
        self.asked = []

    def infer(self, query):
        self.asked.append(query["noise_seed"][1])
        return {"actions": np.full((10, 7), float(len(self.asked)))}


class Alarms:
    """Rings at given steps; its k-th corrected chunk is ten actions of 100 + k."""

    def __init__(self, *steps):
        self.steps, self.watched, self.corrected = steps, [], []

    def watch(self, image, wrist, state, step):
        self.watched.append(step)
        return step in self.steps

    def correct(self, chunk, step):
        self.corrected.append(step)
        return np.full((10, 7), 100.0 + len(self.corrected))


class Server:
    """Rings at every step from 3 on, and promises that every correction lowers the value by 0.2. It does so only at the steps ``when``."""

    def __init__(self, when=()):
        self.when, self.value = when, 0.9

    def infer(self, request):
        kind = request["request"]
        if kind == "watch":
            self.value -= 0.2 * (request["step"] in self.when)
            return {"alarm": request["step"] >= 3, "value": self.value}
        return {"actions": np.full((10, 7), 100.0), "imagined": self.value - 0.2, "size": 0.1} if kind == "correct" else {}


@pytest.fixture(autouse=True)
def blind(monkeypatch):
    monkeypatch.setattr(loop, "preprocess", lambda obs: (np.zeros((2, 2, 3)), np.zeros((2, 2, 3)), np.zeros(8)))


def play(help=None, steps=30):
    policy = Policy()
    return loop.run_episode(Env(), None, policy, "task", steps, noise_seed=7, help=help), policy.asked


def test_without_an_alarm_nothing_changes():
    (plain, asked), (watched, asked_too) = play(), play(Alarms())
    assert np.array_equal(plain.actions, watched.actions) and asked == asked_too == list(range(0, 30, 5))
    assert not watched.corrected.any()


def test_an_alarm_gives_five_steps_to_the_correction():
    help = Alarms(7, 9)                                                 # 9 falls into the correction and is ignored
    episode, asked = play(help)
    assert help.watched == list(range(30)) and help.corrected == [7]
    assert episode.actions[:13, 0].tolist() == [1] * 5 + [2] * 2 + [101] * 5 + [4]
    assert np.nonzero(episode.corrected)[0].tolist() == [7, 8, 9, 10, 11]
    assert asked == [0, 5, 7, 12, 17, 22, 27]                           # once for the correction, and anew after it


def test_an_alarm_after_a_correction_brings_the_next():
    help = Alarms(7, 12)
    episode, _ = play(help)
    assert help.corrected == [7, 12] and episode.actions[12:18, 0].tolist() == [102] * 5 + [5]


def test_what_a_correction_delivered():
    assert delivered(0.5, 0.1, 0.1) == 1.0 and delivered(0.5, 0.1, 0.7) < 0 and np.isnan(delivered(0.5, 0.5, 0.0))


def test_the_rule_needs_two_failures_in_a_row():
    good, bad, unclear = (0.5, 0.3, 0.3), (0.5, 0.3, 0.5), (0.5, 0.495, 0.6)            # the value now, promised, and found
    for corrections, stops in (([bad], False), ([bad, good, bad], False), ([bad, unclear, bad], False),
                               ([good, bad, bad], True), ([bad, bad, good], True)):
        rule = StopRule()
        for correction in corrections:
            rule.judge(*correction)
        assert rule.stopped is stops, corrections


def corrections(when=(), stop=True):
    help = loop.Correction(Server(when), stop)
    help.reset({"noise_seed": 0, "task_id": 0})
    return help


def test_corrections_that_deliver_nothing_end():
    help = corrections()
    episode, asked = play(help)
    assert [p["step"] for p in help.plans] == [3, 8] and help.stopped == 13
    assert np.nonzero(episode.corrected)[0].tolist() == list(range(3, 13))              # from 13 on the policy alone, whatever rings
    assert asked == [0, 3, 8, 13, 18, 23, 28] and len(help.values) == 30
    help.reset({"noise_seed": 1, "task_id": 0})
    assert help.stopped is None and not help.plans


def test_one_that_delivers_starts_the_count_again():
    help = corrections(when=[13])
    play(help)
    assert [p["step"] for p in help.plans] == [3, 8, 13, 18] and help.stopped == 23
    assert np.allclose([p["delivered"] for p in help.plans], [0, 1, 0, 0])


def test_without_the_rule_they_go_on():
    ruled, _ = play(corrections())
    endless = corrections(stop=False)
    episode, _ = play(endless)
    assert endless.stopped is None and episode.corrected[3:].all() and np.array_equal(episode.actions[:13], ruled.actions[:13])
