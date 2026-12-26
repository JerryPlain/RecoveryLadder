"""An episode taken over at one of its steps, on a simulator whose state is the sum of all actions: it is the recorded one to the bit, one
that differs is refused, the budget and the success end it, the policy goes on as if never interrupted, and the hand finds its way home."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from recoveryladder import loop
from recoveryladder.handover import takeover as tk


class Env:
    """The state is the sum of all actions; the task is done once its first number reaches ``goal``."""

    def __init__(self, goal=np.inf, drift=0.0):
        self.goal, self.drift, self.state = goal, drift, np.zeros(7)

    def seed(self, s):
        pass

    def reset(self):
        self.state = np.zeros(7)

    def observation(self):
        return {"x": self.state.copy()}

    def set_init_state(self, state):
        self.state = np.array(state, dtype=float)
        return self.observation()

    def step(self, action):
        if np.any(action[:6]):                                              # the settling steps change nothing
            self.state = self.state + np.asarray(action) + self.drift
        return self.observation(), 0.0, bool(self.state[0] >= self.goal), {}

    def get_sim_state(self):
        return self.state.copy()


class Servo:
    """In place of JointServo, which needs the simulator."""

    def __init__(self, robot, goal):
        self.goal = goal


class Controller:
    resets = 0

    def update(self, force):
        assert force

    def reset_goal(self):
        self.resets += 1


class HandEnv(Env):
    """A hand that covers 40 % of what an action asks for; the state is its position, its rotation vector and the gripper's
    command. Its joints are its pose, for simplicity."""

    def __init__(self):
        super().__init__()
        self.env, self.robots, self.controller = self, [self], Controller()

    _joint_positions = property(lambda self: self.state[:6])

    def observation(self):
        return {"x": self.state.copy(), "robot0_eef_pos": self.state[:3].copy(),
                "robot0_eef_quat": Rotation.from_rotvec(self.state[3:6]).as_quat()}

    def step(self, action):
        if isinstance(self.controller, Servo):
            pose = self.state[:6] + 0.4 * (self.controller.goal - self.state[:6])
        else:
            shift, turn = np.split(0.4 * tk.REACH * np.clip(action[:6], -1, 1), 2)
            turned = Rotation.from_rotvec(turn) * Rotation.from_rotvec(self.state[3:6])
            pose = np.concatenate([self.state[:3] + shift, turned.as_rotvec()])
        self.state = np.concatenate([pose, action[6:]])
        return self.observation(), 0.0, False, {}


class Policy:
    """Random chunks that depend on the query alone, as the seeded server's do."""

    def __init__(self):
        self.asked = []

    def infer(self, query):
        self.asked.append(query["noise_seed"])
        rng = np.random.default_rng([*query["noise_seed"], int(1e6 * abs(query["observation/state"]).sum())])
        return {"actions": rng.uniform(0.1, 0.5, (10, 7))}


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch):
    monkeypatch.setattr(loop, "preprocess", lambda obs: (np.zeros((2, 2, 3)), np.zeros((2, 2, 3)), obs["x"]))
    monkeypatch.setattr(tk, "JointServo", Servo)


ACTIONS = np.random.default_rng(0).uniform(0.1, 0.5, (30, 7))
RECORD = {"actions": ACTIONS, "states": np.concatenate([np.zeros((1, 7)), np.cumsum(ACTIONS, 0)])[:30]}
START = {"init_state": np.zeros(7)}


def take_over(stop=13, budget=6, **env):
    return tk.Takeover(Env(**env), RECORD, stop, "task", budget, START)


@pytest.mark.parametrize("stop", [5, 13, 29])                               # on and off the edge of a chunk
def test_it_begins_exactly_at_the_stop(stop):
    t = take_over(stop)
    assert np.array_equal(t.env.get_sim_state(), RECORD["states"][stop]) and t.now == stop and len(t.frames) == stop + 1


def test_a_playback_that_differs_is_refused():
    with pytest.raises(RuntimeError, match="not the recorded episode"):
        take_over(drift=1e-9)


def test_the_budget_ends_it():
    t = take_over(budget=3)
    for who in ("agent", "policy", "agent"):
        t.step([0.1] * 7, who)
    assert t.over and not t.success and t.recording()["who"].tolist() == ["agent", "policy", "agent"]
    with pytest.raises(AssertionError, match="over"):
        t.step([0.1] * 7, "agent")


def test_the_success_ends_it():
    t = take_over(goal=RECORD["states"][13][0] + 0.5)
    t.step([0.6] * 7, "agent")
    assert t.success and t.over


def test_the_policy_goes_on_as_if_never_interrupted():
    whole = loop.run_episode(Env(), np.zeros(7), Policy(), "task", max_steps=30, noise_seed=4)
    policy = Policy()
    t = tk.Takeover(Env(), {"actions": whole.actions, "states": whole.states}, 15, "task", 20, START)
    tk.go_on(t, policy, noise_seed=4)
    after = t.recording()
    assert np.array_equal(after["states"][:15], whole.states[15:]) and np.array_equal(after["actions"][:15], whole.actions[15:])
    assert policy.asked == [[4, 15], [4, 20], [4, 25], [4, 30]] and len(after["actions"]) == 20


def low_hand(budget=300):
    """A closed hand low over the table, 30 cm and about 50 degrees from home."""
    env, low, home = HandEnv(), np.array([0.2, 0.2, 0.9, 0.5, -0.7, 0.3, 1.0]), np.array([-0.1, 0.0, 1.2, 0.0, 0.0, 0.0, -1.0])
    goal = tk.home_of(env, home)
    played = loop.run_episode(env, low, tk.Playback(np.array([loop.HOLD] * 10)), "task", max_steps=10)
    return tk.Takeover(env, {"actions": played.actions, "states": played.states}, 5, "task", budget, {"init_state": low}), goal


def test_the_hand_lets_go_lifts_and_returns_home():
    t, goal = low_hand()
    shift, turn = tk.go_home(t, *goal)
    after, controller = t.recording(), t.env.robots[0].controller
    assert isinstance(controller, Controller) and controller.resets == 1    # the arm's own controller is back
    assert shift < tk.NEAR[0] and turn < tk.NEAR[1] and not t.over and np.all(after["actions"][:, 6] == -1)
    path = np.concatenate([after["states"], after["last_state"][None]])
    lifted = np.argmax(path[:, 2] > goal[0][2] - 0.02)
    assert np.allclose(path[:lifted, :2], path[0, :2]) and path[:, 2].min() >= path[0, 2] - 1e-9    # straight up, never down


def test_going_home_costs_steps():
    t, goal = low_hand(budget=12)
    assert tk.go_home(t, *goal)[0] > tk.NEAR[0] and t.over and len(t.actions) == 12
