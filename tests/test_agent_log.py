"""The agent's log, read back as turns: every call with its own answer, and nothing left over."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "report"))
from agent_log import answered, turns                                       # noqa: E402

LOOK = "m = robot.measure('cup')\nprint(m)\nfor x in (10, 20):\n    print(robot.to_world('wrist', (x, 30)))\nrobot.look('wrist', grid=True)"
MOVE = "print(robot.goto((0.500, 0.100, 0.200), yaw=30))\nrobot.gripper('close')"


def call(name, args=""):
    return {"name": name, "args": args}


def picture(name):
    return {"type": "picture", "file": f"pictures/{name}"}


@pytest.fixture
def folder(tmp_path):
    saw = ("Thing#1 'cup'  center (0.500, 0.100, 0.050)  top 0.100  size 0.080×0.080×0.100  grip_yaw 30°  2 views (agentview, wrist)\n"
           "Spot (0.510, 0.100, 0.020) from wrist (10, 30)\nSpot (0.520, 0.100, 0.020) from wrist (20, 30)\n[picture attached: wrist (grid)]\n")
    moved = "Move: at (0.500, 0.100, 0.200) pitch 90 yaw 30 roll 0  ±2 mm 0°  12 steps  [88 steps left]\n"
    cells = [
        {"code": LOOK, "output": saw, "error": None, "step_after": 0, "t": 3.0, "calls": [
            call("measure", "'cup'"), call("to_world", "'wrist', (10, 30)"), call("to_world", "'wrist', (20, 30)"), call("look", "'wrist', grid=True")]},
        {"code": MOVE, "output": moved, "error": "SUCCESS", "step_after": 12, "t": 9.0, "calls": [
            call("goto", "(0.5, 0.1, 0.2), yaw=30"), call("gripper", "'close'")]}]
    events = [{"kind": "reply", "seconds": 2.0, "usage": {"prompt": 100, "completion": 10}},
              {"kind": "reply", "seconds": 1.0, "usage": {"prompt": 120, "completion": 20}},
              {"kind": "goto", "target": [0.5, 0.1, 0.2]}]
    talk = [{"role": "system", "content": ""},
            {"role": "user", "content": [{"type": "text", "text": "Lift the cup."}, picture("001.jpg")]},
            {"role": "assistant"}, {"role": "tool", "content": saw}, {"role": "user", "content": [picture("002.jpg")]},
            {"role": "assistant"}, {"role": "tool", "content": moved}]
    for name, rows in (("cells", cells), ("events", events)):
        (tmp_path / f"{name}.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    (tmp_path / "transcript.json").write_text(json.dumps(talk))
    return tmp_path


def test_every_call_gets_its_own_answer(folder):
    first, second = turns(folder, steps=17)
    assert first["read"] == {"text": "Lift the cup.", "pictures": ["001.jpg"]}
    measure, spots, look = first["calls"]
    assert measure["answer"][0] == "at 0.500, 0.100, 0.050" and measure["box"][-1] == 30.0
    assert spots["times"] == 2 and [p[0] for p in spots["points"]] == [0.51, 0.52]       # a loop is one row
    assert look["picture"] == "002.jpg" and look["line"] == 4
    assert second["read"]["pictures"] == ["002.jpg"]                                     # it reads what its last code brought back


def test_the_steps_add_up_and_the_last_call_ends_the_task(folder):
    first, second = turns(folder, steps=17)
    assert (first["from"], first["to"], second["from"], second["to"]) == (0, 0, 0, 17)
    goto, grip = second["calls"]
    assert goto["steps"] == 12 and goto["target"] == [0.5, 0.1, 0.2] and goto["answer"][0] == "arrived"
    assert grip["steps"] == 5 and grip["answer"][0] == "the task is done"


def test_an_answer_without_its_call_is_an_error(folder):
    rows = [json.loads(line) for line in (folder / "cells.jsonl").read_text().splitlines()]
    rows[0]["output"] += "Grip: open ~8.0 cm\n"
    (folder / "cells.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(AssertionError):
        turns(folder, steps=17)


def test_what_was_not_printed_is_said_to_be_so():
    assert answered(call("measure", "'cup'"), None)[1] == "not printed"
