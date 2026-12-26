"""An episode as a simulator that Fast-RUA's agent can control.

Fast-RUA (arXiv 2612.06021, Apache License 2.0, setup/install.sh) is two programs that talk over a socket: the agent's side asks the
language model for code, runs it and measures objects in the pictures; the simulator's side moves the arm and renders. The agent's side
can be pointed at a simulator that is already running. Here that is an episode of ours (takeover.py), taken over at any of its
steps, so that the agent starts from the true moment and every step it takes is recorded. Its motion code drives our arm unchanged.
Adapted is only what differs between robosuite 1.5, for which it is written, and 1.4.1, which openpi pins: the names of the gripper's
parts, the gripper's speed (0.25 per step here, 0.2 there), and three spellings that Python 3.8 does not have.

Runs in openpi's LIBERO environment with Fast-RUA's harness/src on the path.
"""
import json
import socket
import struct

import numpy as np
from rua_harness.benches import arm, daemon, wire
from rua_harness.benches.libero import server as fast_rua_server
from rua_harness.benches.libero import sim as fast_rua_sim

MODULE = fast_rua_server.__name__           # what the agent's side asks for when it connects
PADS, HAND = ("gripper0_finger1_pad_collision", "gripper0_finger2_pad_collision"), "gripper0_right_gripper"
GRIP_STEP = 0.25                            # 25 simulation steps of 0.01 in a control step (robosuite 1.4.1, PandaGripper)
fast_rua_sim.GRIP_SITE = "gripper0_grip_site"
fast_rua_sim.FINGER_JOINTS = ("gripper0_finger_joint1", "gripper0_finger_joint2")


def encode(payload):
    """``wire.encode`` without the union of dictionaries that Python 3.8 lacks; the same message, byte for byte."""
    blobs = []

    def plain(value):
        if isinstance(value, np.ndarray):
            if value.dtype.name not in wire.DTYPES:
                raise wire.WireError(f"arrays of {value.dtype} cannot be sent")
            blobs.append(({"dtype": value.dtype.name, "shape": list(value.shape)}, np.ascontiguousarray(value).tobytes()))
            return {"__blob__": len(blobs) - 1}
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        if isinstance(value, np.generic):
            return value.item()
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        raise wire.WireError(f"{type(value).__name__} cannot be sent")

    body = plain(payload)
    header = json.dumps({"body": body, "blobs": [{**meta, "nbytes": len(data)} for meta, data in blobs]},
                        separators=(",", ":")).encode("utf-8")
    return b"".join([struct.pack(">Q", len(header)), header] + [data for _, data in blobs])


wire.encode = encode


class Text(str):
    """A string with Python 3.9's ``removesuffix``, which the motion code applies to its own explanations."""

    def removesuffix(self, suffix):
        return self[:-len(suffix)] if suffix and self.endswith(suffix) else str(self)


class Controller:
    """robosuite 1.4.1's arm controller as Fast-RUA reads 1.5's: it takes displacements, along the world's axes."""

    input_type, origin_ori = "delta", np.eye(3)

    def __init__(self, controller):
        self._controller = controller

    def __getattr__(self, name):
        return getattr(self._controller, name)


class Robot(arm.Arm):
    """The arm and the gripper, moved by Fast-RUA's code."""

    def __init__(self, sim):
        robot = sim.rs.robots[0]
        super().__init__(sim, Controller(robot.controller), robot.gripper)

    def action(self, arm6, grip, **extra):
        return np.concatenate([arm6, [grip]])

    def _grip_sign(self):
        """Still at the level nearest to the goal: between two levels the gripper would swing for ever."""
        return 0.0 if abs(self.grip_goal - self.level()) < GRIP_STEP / 2 else super()._grip_sign()


class Sim(fast_rua_sim.LiberoSim):
    """What Fast-RUA asks of a simulator, answered from a taken-over episode. Only its own steps count."""

    def __init__(self, takeover, task, seed, size):
        self.takeover, self.env, self.task, self.size = takeover, takeover.env, task, int(size)
        self.suite, self.index = fast_rua_sim.P.parse_task(task)
        self.embodiment, self.calibrated_cameras, self.drawn = "panda", None, False
        self.timings = {"physics_s": 0.0, "observation_s": 0.0}
        self.model, self.data = self.rs.sim.model._model, self.rs.sim.data._data
        self.to_start = np.linalg.inv(self.body_world(fast_rua_sim.BASE_BODY))
        self._ids()
        arm.check_tool_axes(self.model, self.data, self.site_id, fast_rua_sim.SITE_TO_TOOL, pads=PADS, hand=HAND)
        from rua_harness.benches.libero.cameras import CV_TO_GL
        from rua_harness.benches.pose import shown_angles
        self.facts = {
            "task": task, "suite": self.suite, "task_index": self.index, "seed": int(seed), "instruction": takeover.prompt,
            "embodiment": self.embodiment, "environment": "libero", "robot": type(self.rs.robots[0].robot_model).__name__,
            "horizon": self.horizon, "step_s": fast_rua_sim.P.STEP_S, "camera_calibration": None, "eef": self.eef_info(),
            "initial_tool_angles": list(shown_angles(self.tcp()[:3, :3])),
            "initial_camera_poses_cv": {c: (self.camera(c)["pose"] @ CV_TO_GL).tolist() for c in fast_rua_sim.P.CAMERAS}}

    steps = property(lambda self: len(self.takeover.actions))
    success = property(lambda self: self.takeover.success)
    horizon = property(lambda self: self.takeover.budget)

    def step(self, action):
        if not self.over:
            self.takeover.step(action, "agent")
        return not self.over


class Server(fast_rua_server.Server):
    """Answers the agent's side for the episodes that ``begin(task, seed)`` takes over. ``home`` returns the hand to where
    the agent found it, as Fast-RUA's own does."""

    def __init__(self, begin):
        super().__init__()
        self.begin, self.warm = begin, True                # the environment outlives the episode

    def open(self, task, seed, size=512, **options):
        self.sim = Sim(self.begin(task, int(seed)), task, seed, size)
        self.robot = Robot(self.sim)
        self.start_tcp, self.home_joints = self.sim.tcp(), self.sim.arm_joints()
        return {"facts": self.sim.facts, "start": self.sim.proprio(), "level": self.robot.level()}

    def _check(self, tool_pose):
        verdict = super()._check(tool_pose)
        return {**verdict, "why": Text(verdict["why"])} if "why" in verdict else verdict


def serve_one(listener, server, agent, number=1):
    """Answer one episode of the agent's side, the process ``agent``, on ``listener`` (a socket with a timeout, from
    rua_harness.benches.daemon.listen). Returns how it ended."""
    while True:
        try:
            connection, _ = listener.accept()
            break
        except socket.timeout:
            if agent.poll() is not None:
                raise RuntimeError(f"the agent's side ended with code {agent.returncode} before it opened the episode")
    with connection:
        return daemon.episode(connection, server, MODULE, number)
