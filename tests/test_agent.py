"""Our simulator as Fast-RUA's agent meets it: the messages are byte for byte its own, and the gripper comes to rest. Needs Fast-RUA
(setup/install.sh agent); without it these tests skip themselves."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HARNESS = Path(os.environ.get("FAST_RUA_DIR", "none")) / "harness" / "src"
if not HARNESS.is_dir() or sys.version_info < (3, 9):
    pytest.skip("needs Fast-RUA, and a Python that its own side runs in", allow_module_level=True)
sys.path.insert(0, str(HARNESS))
from rua_harness.benches import wire

THEIRS = wire.encode
from recoveryladder.handover import agent


def test_the_messages_are_theirs():
    for payload in ({"ok": True, "facts": {"a": [1, 2.5, None, "ü"], 3: (4, False)}, "why": agent.Text("no")},
                    {"rgb": np.arange(24, dtype=np.uint8).reshape(2, 4, 3), "d": np.ones((2, 2), np.float32)[:, ::-1]},
                    {"n": np.float64(1.5), "i": np.int64(7), "b": np.bool_(True), "empty": np.zeros((0, 8), np.float32)}):
        assert agent.encode(payload) == THEIRS(payload)
    with pytest.raises(wire.WireError, match="cannot be sent"):
        agent.encode({"x": object()})


def test_python_39s_removesuffix():
    text = agent.Text("10 cm of it here")
    assert text.removesuffix("here") == "10 cm of it " and text.removesuffix("there") == text.removesuffix("") == text


@pytest.mark.parametrize("goal", [-1.0, -0.6, 0.0, 0.3, 1.0])
def test_the_gripper_comes_to_rest(goal):
    robot = agent.Robot.__new__(agent.Robot)
    robot.gripper_model = type("Gripper", (), {"current_action": np.array([1.0, -1.0])})()
    robot.grip_goal, signs = goal, []
    for _ in range(20):
        signs.append(robot._grip_sign())
        moved = robot.gripper_model.current_action + signs[-1] * agent.GRIP_STEP * np.array([-1, 1])
        robot.gripper_model.current_action = np.clip(moved, -1, 1)
    assert signs[-1] == 0 and abs(robot.level() - goal) <= agent.GRIP_STEP / 2 and len({np.sign(s) for s in signs if s}) <= 1
