"""An episode taken over at one of its steps.

The recorded episode is played back from its start to that step and must match its record bit for bit; from there whoever takes over
steps the same simulator, within a budget of steps. Playing back, rather than setting the recorded state, is what makes it the true moment:
the controller's goal and the gripper's command are not part of the simulator's state. So any number of helpers can be compared from
the same moment. Runs in openpi's LIBERO environment (Python 3.8).
"""
import collections

import numpy as np
from scipy.spatial.transform import Rotation

from recoveryladder import loop

REACH = np.array([0.05] * 3 + [0.5] * 3)    # metres and radians that an arm action of 1 asks for (robosuite's osc_pose.json)
OPEN_STEPS, MOVE_STEPS = 10, 80             # to let go, and at most for each of the two moves home
NEAR = 0.01, 0.05                           # metres and radians at which a move has arrived


class Playback:
    """An episode's recorded actions in place of the policy."""

    def __init__(self, actions):
        self.actions, self.t = actions, 0

    def infer(self, query):
        chunk = self.actions[self.t:self.t + loop.CHUNK]
        assert len(chunk), "the playback went past the recorded actions"
        self.t += loop.CHUNK
        return {"actions": np.concatenate([chunk, np.repeat(chunk[-1:], loop.CHUNK - len(chunk), axis=0)])}


class Watched:
    """The environment, keeping its newest observation and whether the task is done."""

    def __init__(self, env):
        self._env, self.obs, self.done = env, None, False

    def __getattr__(self, name):
        return getattr(self._env, name)

    def set_init_state(self, state):
        self.obs, self.done = self._env.set_init_state(state), False
        return self.obs

    def step(self, action):
        self.obs, reward, self.done, info = self._env.step(action)
        return self.obs, reward, self.done, info


class Takeover:
    """The episode of ``record`` (a data/episodes file) from step ``stop`` on, for at most ``budget`` more steps. ``start`` is
    episodes.begin(...) of that episode."""

    def __init__(self, env, record, stop, prompt, budget, start):
        self.env, self.prompt, self.budget, self.stop = Watched(env), prompt, int(budget), int(stop)
        played = loop.run_episode(self.env, policy=Playback(record["actions"][:stop]), prompt=prompt, max_steps=self.stop, **start)
        assert not played.error, played.error
        now = self.env.get_sim_state()
        if not (np.array_equal(played.states.reshape(-1, len(now)), record["states"][:stop])
                and np.array_equal(now, record["states"][stop])):
            raise RuntimeError("the playback is not the recorded episode")
        self.frames, self.states, self.actions, self.who = played.frames + [self._view()], [], [], []
        self.success = False

    @property
    def over(self):
        return self.success or len(self.actions) >= self.budget

    @property
    def now(self):
        """The episode's step that comes next."""
        return self.stop + len(self.actions)

    def _view(self):
        return loop.preprocess(self.env.obs)[0]

    def step(self, action, who):
        """One step, and who took it."""
        assert not self.over, "the episode is over"
        action = np.asarray(action, dtype=np.float64)
        assert action.shape == (7,) and np.isfinite(action).all(), "an action is 7 finite numbers"
        self.states.append(self.env.get_sim_state())
        self.actions.append(action)
        self.who.append(str(who))
        self.env.step(action.tolist())
        self.success = bool(self.env.done)
        self.frames.append(self._view())

    def recording(self):
        """Everything after the stop, as arrays."""
        return {"states": np.array(self.states), "actions": np.array(self.actions).reshape(-1, 7), "who": np.array(self.who),
                "stop": np.array(self.stop), "last_state": self.env.get_sim_state()}


def go_on(takeover, policy, noise_seed):
    """The policy acts until the episode is over, exactly as run_episode would have let it."""
    plan = collections.deque()
    while not takeover.over:
        if not plan:
            inputs = loop.preprocess(takeover.env.obs)
            plan.extend(loop.ask(policy, inputs, takeover.prompt, noise_seed, takeover.now)[:loop.CHUNK])
        takeover.step(plan.popleft(), "policy")


def hand(obs):
    """The hand's position and orientation."""
    return np.array(obs["robot0_eef_pos"]), Rotation.from_quat(obs["robot0_eef_quat"])


def home_of(env, init_state):
    """The pose in which the policy's training demonstrations began: hand position, orientation and joint angles."""
    env.reset()
    return (*hand(env.set_init_state(init_state)), np.array(env.env.robots[0]._joint_positions))


def way_left(takeover, position, rotation):
    at, turned = hand(takeover.env.obs)
    return position - at, (rotation * turned.inv()).as_rotvec()


def arrived(takeover, position, rotation):
    shift, turn = way_left(takeover, position, rotation)
    return takeover.over or (np.linalg.norm(shift) < NEAR[0] and np.linalg.norm(turn) < NEAR[1])


def move(takeover, position, rotation):
    """Steer the open hand to a pose with the arm's own controller, which reads an action as a step from where the hand is."""
    for _ in range(MOVE_STEPS):
        if arrived(takeover, position, rotation):
            return
        way = np.concatenate(way_left(takeover, position, rotation))
        takeover.step([*np.clip(way / REACH, -1, 1), -1.0], "home")


class JointServo:
    """In place of the arm's controller while the arm turns back to given joint angles. The arm's own controller steers the hand,
    and cannot pull it back once the arm is stretched out straight with its fourth joint at the limit."""

    AHEAD = 0.4                             # radians the goal is ahead of each joint: about 1.4 rad/s

    def __init__(self, robot, goal):
        from robosuite.controllers import controller_factory, load_controller_config
        config = {**robot.controller_config, **load_controller_config(default_controller="JOINT_POSITION")}
        self._joints, self._goal = controller_factory("JOINT_POSITION", config), goal
        self.control_dim, self.control_limits = robot.controller.control_dim, robot.controller.control_limits

    def __getattr__(self, name):
        return getattr(self._joints, name)

    def set_goal(self, action):
        self._joints.update()
        now = self._joints.joint_pos
        self._joints.set_goal(np.zeros(len(now)), set_qpos=now + np.clip(self._goal - now, -self.AHEAD, self.AHEAD))


def turn_back(takeover, position, rotation, joints):
    """Turn the arm's joints to the home pose, the hand open; the arm's own controller then goes on from where the hand is."""
    robot = takeover.env.env.robots[0]
    own, robot.controller = robot.controller, JointServo(robot, joints)
    try:
        for _ in range(MOVE_STEPS):
            if arrived(takeover, position, rotation):
                return
            takeover.step(loop.HOLD, "home")
    finally:
        robot.controller = own
        own.update(force=True)
        own.reset_goal()


def go_home(takeover, position, rotation, joints):
    """Let go, lift the hand straight up, and turn the arm back to the home pose. Every step counts. Returns how far off the hand
    ended, in metres and radians."""
    for _ in range(OPEN_STEPS):
        if not takeover.over:
            takeover.step(loop.HOLD, "home")
    at, turned = hand(takeover.env.obs)
    move(takeover, np.array([at[0], at[1], max(at[2], position[2])]), turned)
    turn_back(takeover, position, rotation, joints)
    shift, turn = way_left(takeover, position, rotation)
    return float(np.linalg.norm(shift)), float(np.linalg.norm(turn))
