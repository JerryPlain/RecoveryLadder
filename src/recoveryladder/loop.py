"""One episode of a frozen policy on LIBERO, with or without help.

``run_episode`` is openpi's official client (examples/libero/main.py, Apache License 2.0, commit 215abfb; see
THIRD_PARTY_NOTICES.md) step for step: the same environment at 256 x 256, ten settling steps with a still arm, both images turned
by 180 degrees and resized with padding to 224, an 8-number state (hand position, axis-angle, gripper), a new chunk of actions
every five steps, at most 300 steps, success when the environment reports it. Without the additions it behaves like that client
bit for bit. The additions, each only if asked for:

  * seeds for the policy's noise and the fixtures' placement, so that an episode does not depend on those before it;
  * a perturbation between two rounds of settling steps (perturb.py);
  * ``help``: at every step it sees what the policy sees; when it rings, the policy's remaining actions are dropped, the policy is
    asked once for its chunk, and five steps of the corrected chunk are executed (Correction).

Runs in openpi's LIBERO environment (Python 3.8).
"""
import collections
import dataclasses
import math

import numpy as np

from recoveryladder.stop import StopRule

RESOLUTION, IMAGE_SIZE = 256, 224                  # rendered at, and given to the policy at
HOLD = [0.0] * 6 + [-1.0]                          # a still arm with an open gripper
SETTLE_STEPS = 10                                  # objects fall into place before the policy acts
CHUNK = 5                                          # actions executed of every chunk, the policy's or a corrected one
MAX_STEPS = 300                                    # LIBERO-Goal's limit in openpi's client
ENV_SEED = 7                                       # the client's default


@dataclasses.dataclass
class Episode:
    success: bool
    steps: int                                     # settling steps not counted
    frames: list                                   # what the policy saw before every step: the agent view,
    wrist: list                                    # the wrist view
    proprio: list                                  # and its 8-number state
    last: tuple                                    # the same three after the last action; None if it never acted
    states: np.ndarray                             # the simulator's state before every action
    actions: np.ndarray
    corrected: np.ndarray                          # True where a correction chose the action
    error: str = ""                                # an exception that ended the episode


def make_env(scene, seed=ENV_SEED):
    from libero.libero.envs import OffScreenRenderEnv
    env = OffScreenRenderEnv(bddl_file_name=scene, camera_heights=RESOLUTION, camera_widths=RESOLUTION)
    env.seed(seed)
    return env


def axis_angle(quat):
    """A quaternion (x, y, z, w) as an axis-angle vector, as the official client computes it."""
    w = min(1.0, max(-1.0, quat[3]))
    sine = np.sqrt(1.0 - w * w)
    return np.zeros(3) if math.isclose(sine, 0.0) else (quat[:3] * 2.0 * math.acos(w)) / sine


def preprocess(obs):
    """The policy's inputs from an observation: agent view, wrist view and the 8-number state."""
    from openpi_client import image_tools

    def image(name):
        turned = np.ascontiguousarray(obs[name][::-1, ::-1])
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(turned, IMAGE_SIZE, IMAGE_SIZE))

    state = np.concatenate((obs["robot0_eef_pos"], axis_angle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
    return image("agentview_image"), image("robot0_eye_in_hand_image"), state


def ask(policy, inputs, prompt, noise_seed, step):
    """The policy's next chunk. With ``noise_seed`` the seeded server (scripts/policy_server.py) draws its noise from (seed, step)."""
    image, wrist, state = inputs
    query = {"observation/image": image, "observation/wrist_image": wrist, "observation/state": state, "prompt": str(prompt)}
    if noise_seed is not None:
        query["noise_seed"] = [int(noise_seed), int(step)]
    return policy.infer(query)["actions"]


def run_episode(env, init_state, policy, prompt, max_steps=MAX_STEPS, noise_seed=None, fixture_seed=None, perturbation=None, help=None):
    """One episode from ``init_state``. ``perturbation`` is a function of the environment; with it, every settling step holds
    the arm where it is, as robosuite 1.5 does for a zero command, where 1.4.1 (pinned by openpi) would turn the hand back and undo
    most of the perturbation. With ``max_steps`` 0 only the settling runs, which needs no policy and no rendering."""
    if fixture_seed is not None:
        env.seed(fixture_seed)
    env.reset()
    obs = env.set_init_state(init_state)
    seen, states, actions, corrected = [], [], [], []
    plan, correction, done, error = collections.deque(), collections.deque(), False, ""
    try:
        for t in range(SETTLE_STEPS if perturbation is None else 2 * SETTLE_STEPS):
            if t == SETTLE_STEPS:
                perturbation(env)
            if perturbation is not None:
                hold_pose(env)
            obs, _, done, _ = env.step(HOLD)
        while len(actions) < max_steps:
            step, inputs = len(actions), preprocess(obs)
            seen.append(inputs)
            if help is not None and help.watch(*inputs, step) and not correction:        # it watches during corrections too
                plan.clear()
                correction.extend(help.correct(ask(policy, inputs, prompt, noise_seed, step), step)[:CHUNK])
            elif not plan and not correction:
                plan.extend(ask(policy, inputs, prompt, noise_seed, step)[:CHUNK])
            corrected.append(bool(correction))
            action = (correction or plan).popleft()
            states.append(env.get_sim_state())
            actions.append(np.asarray(action))
            obs, _, done, _ = env.step(action.tolist())
            if done:
                break
    except Exception as e:                         # as the official client: the episode ends, the run goes on
        error = repr(e)
    frames, wrist, proprio = map(list, zip(*seen)) if seen else ([], [], [])
    return Episode(success=bool(done), steps=len(actions), frames=frames, wrist=wrist, proprio=proprio,
                   last=preprocess(obs) if seen and not error else None, states=np.array(states), actions=np.array(actions),
                   corrected=np.array(corrected, dtype=bool), error=error)


def hold_pose(env):
    """Make the arm controller's goal its current pose."""
    controller = env.env.robots[0].controller
    controller.update(force=True)                  # its cached pose may be older than the last change of state
    controller.reset_goal()


class Correction:
    """The first rung, served by scripts/correction_server.py, and the rule that ends it. Keeps what was reported in this episode; once
    the rule has stopped it, at step ``stopped``, it no longer rings, but the values are still recorded."""

    def __init__(self, server, stop=True):
        self._server, self._stop = server, stop
        self._forget()

    def _forget(self):
        self.values, self.plans, self.rule, self.stopped = [], [], StopRule(), None

    def reset(self, episode):
        """A new episode; the planner's random numbers come from its seed."""
        self._server.infer({"request": "reset", "seed": int(episode["noise_seed"]), "task": int(episode["task_id"])})
        self._forget()

    def watch(self, image, wrist, state, step):
        """Whether to correct now."""
        reply = self._server.infer({"request": "watch", "image": image, "wrist": wrist, "state": state, "step": int(step)})
        self.values.append(float(reply["value"]))
        if self.plans and step == self.plans[-1]["step"] + CHUNK:                        # the last correction has just been executed
            last = self.plans[-1]
            last["real"] = self.values[-1]
            last["delivered"] = self.rule.judge(self.values[last["step"]], last["imagined"], last["real"])
            if self._stop and self.rule.stopped and self.stopped is None:
                self.stopped = int(step)
        return bool(reply["alarm"]) and self.stopped is None

    def correct(self, chunk, step):
        """The policy's chunk, corrected."""
        reply = self._server.infer({"request": "correct", "chunk": np.asarray(chunk, dtype=np.float32), "step": int(step)})
        self.plans.append({"step": int(step), "imagined": float(reply["imagined"]), "real": float("nan"), "delivered": float("nan"),
                           "size": float(reply["size"]), "chunk": np.array(chunk[:CHUNK], dtype=np.float64)})
        return np.asarray(reply["actions"])
