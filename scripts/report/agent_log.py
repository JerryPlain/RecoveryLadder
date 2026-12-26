"""What passed between the agent and its environment in one episode, turn by turn, from the files that Fast-RUA writes.

A turn is one reply of the language model: what it was sent, the code it answered with, and every robot function that the code called, with
what that function gave back and the steps that the arm took. Nothing is told here that the files do not say.

    cells.jsonl         per reply: the code, what it printed, the calls it made
    events.jsonl        per move: the pose asked for
    transcript.json     the conversation, which names the pictures of each turn
"""
import json
import re

STEPS = re.compile(r"  (\d+) steps")
NUMBER = r"-?\d+\.\d+"
XYZ = rf"\(({NUMBER}), ({NUMBER}), ({NUMBER})\)"
KINDS = (("task", "Task:"), ("measure", "Thing"), ("find", r"Mask#|\[\] \(nothing"), ("to_world", r"\(\d+, \d+\) Spot|Spot"), ("state", r"step \d+ of"),
         ("goto", "Move"), ("gripper", "Grip"), ("home", "Home"))


def lines_of(path):
    return [json.loads(line) for line in open(path)]


def printed(output):
    """The printed text as (function whose answer it is, text), in order. Indented lines belong to the one before; so do an outline's fellows."""
    found = []
    for line in output.splitlines():
        kind = next((name for name, start in KINDS if re.match(start, line)), None)
        if line.startswith("[picture attached") or not line.strip():
            continue
        if kind is None or (kind == "find" and found and found[-1][0] == "find"):
            found[-1][1].append(line)
        else:
            found.append((kind, [line]))
    return [(kind, "\n".join(text)) for kind, text in found]


def asked(call, target=None):
    """What a call asks for, in a few words, and the smaller print."""
    name, args = call["name"], call["args"]
    camera = re.match(r"'(\w+)'", args)
    if name == "measure":
        thing = re.match(r"(Mask|Thing)#(\d+)(?: '([^']*)')?", args)
        if thing is None:
            return re.match(r"'([^']*)'", args).group(1), ""
        return (f"outline {thing.group(2)}", "") if thing.group(1) == "Mask" else (thing.group(3), "once more")
    if name in ("find", "to_world"):
        words, pixel = re.search(r", '([^']*)'", args), re.search(r"\((\d+), (\d+)\)", args)
        return words.group(1) if words else "pixel {}, {}".format(*pixel.groups()), camera.group(1)
    if name == "look":
        crop = re.search(r"zoom=(\d+)", args)
        extras = ["with a grid"] * ("grid=True" in args) + [f"enlarged {crop.group(1)} times" if crop else ""] * bool(crop)
        extras += ["outlines drawn in"] * ("masks=[Mask" in args) + ["marks drawn in"] * ("marks=" in args)
        return "both cameras" if camera.group(1) == "all" else camera.group(1), ", ".join(extras)
    if name == "gripper":
        return re.match(r"'(\w+)'", args).group(1), ""
    if name == "goto":
        by, angles = re.search(r"by=\(([^)]*)\)", args), re.findall(r"(pitch|yaw|roll)=(-?\d+)", args)
        small = [f"{a} {v}°" for a, v in angles] + ["hand open"] * ("grip='open'" in args) + ["dry run"] * ("dry_run=True" in args)
        if by:
            axis, by = next((a, float(v)) for a, v in zip("xyz", by.group(1).split(",")) if float(v))
            return f"by {axis} {by:+.3f}", ", ".join(small)
        return ", ".join(f"{v:.3f}" for v in target), ", ".join(small)
    return "", ""


def answered(call, text):
    """What a call gave back, in a few words; the smaller print; and whether that was good news (1), bad (-1) or neither (0)."""
    name = call["name"]
    if text is None:
        return "an answer kept in a variable", "not printed", 0
    first = text.split("\n")[0]
    off = re.search(r"±(\d+) mm", first) or re.search(r", (\d+) mm / ", first)
    if name == "task":
        return "the instruction", "the budget, the start pose", 0
    if name == "state":
        return "step {} of {}".format(*re.match(r"step (\d+) of (\d+)", first).groups()), "the arm's pose, the hand", 0
    if name == "measure":
        if "NOT FOUND" in first:
            return "not found", "", -1
        views, size = int(re.search(r"(\d) view", first).group(1)), re.search(r"size ([\d.×]+)", first).group(1)
        size = " × ".join(f"{100 * float(s):.1f}" for s in size.split("×"))
        return "at " + ", ".join(re.search(rf"center {XYZ}", first).groups()), f"{size} cm, {views} camera{'s' * (views > 1)}", 1
    if name == "find":
        scores = re.findall(r"score ([\d.]+)", text)
        return (f"{len(scores)} outline{'s' * (len(scores) != 1)}", "scores " + ", ".join(scores), 1) if scores else ("nothing found", "", -1)
    if name == "to_world":
        return "at " + ", ".join(re.search(XYZ, text).groups()), "", 1
    if name == "gripper":
        width = re.search(r"~([\d.]+) cm", first)
        if "holding" in first:
            return "holding something", f"{width.group(1)} cm wide", 1
        return ("closed on nothing", "", -1) if "empty" in first else ("open", f"{width.group(1)} cm", 0)
    if name == "home":
        return "back at its start pose", "", 1
    if "(dry run)" in first:
        return ("cannot be reached", "nothing moved", -1) if "NOT" in first else ("can be reached", "nothing moved", 0)
    if "BLOCKED" in first:
        return "blocked", "pressed on something, backed off", -1
    if "short of target" in first:
        return f"stopped {off.group(1)} mm short", "", -1
    if "slipped out" in text:
        return "arrived", "what it held slipped out", -1
    slid = re.search(r"changed from ([\d.]+) to ([\d.]+) cm", text)
    return "arrived", f"{off.group(1)} mm off" + (f"; the grip went from {slid.group(1)} to {slid.group(2)} cm" if slid else ""), 1


def places(name, text):
    """What an answer says about places, in metres from the arm's base: boxes (centre, size, turn in degrees) and points."""
    if name == "measure" and text and "NOT FOUND" not in text:
        centre, size = re.search(rf"center {XYZ}", text).groups(), re.search(r"size ([\d.×]+)", text).group(1).split("×")
        turn = re.search(r"grip_yaw (-?\d+)°", text)
        return {"box": [*map(float, centre), *map(float, size), float(turn.group(1)) if turn else 0.0]}
    if name == "to_world" and text:
        return {"points": [[float(v) for v in re.search(XYZ, text).groups()]]}
    return {}


def line_of(code, call, last):
    """Where in ``code`` this call stands: after the ``last`` one (its position and row), or, in a loop, at the same place again."""
    at, row = last
    if row and row["name"] == call["name"] and sort_of(row) == sort_of(call):
        line = code.count("\n", 0, at)
        if any(text.lstrip().startswith("for ") for text in code.split("\n")[max(0, line - 1):line + 1]):
            return at
    found = code.find("robot." + call["name"], at + 1)
    assert found >= 0, (code, call)
    return found


def sort_of(call):
    """What stays the same when a loop makes the same call again."""
    return "dry_run=True" in call["args"] if call["name"] == "goto" else call["args"].split(",")[0]


def turns(folder, steps):
    """The turns of the episode in ``folder`` (Fast-RUA's own, one per episode), in which the arm took ``steps`` steps."""
    cells, events = lines_of(folder / "cells.jsonl"), lines_of(folder / "events.jsonl")
    talk = json.loads((folder / "transcript.json").read_text())
    replies = [e for e in events if e["kind"] == "reply"]
    targets = iter([e["target"] for e in events if e["kind"] == "goto"])
    card = talk[1]["content"]
    said = [m["content"] for m in talk if m["role"] == "tool"]
    shown = {}                                                              # the pictures that each reply's code brought back
    for message in talk[2:]:
        if message["role"] == "assistant":
            shown[len(shown)] = []
        elif message["role"] == "user":
            shown[len(shown) - 1] += [part["file"].split("/")[-1] for part in message["content"] if part["type"] == "picture"]

    found, at = [], 0
    read = {"text": card[0]["text"].strip(), "pictures": [part["file"].split("/")[-1] for part in card if part["type"] == "picture"]}
    for i, (cell, reply) in enumerate(zip(cells, replies)):
        answers, pictures, at_call, calls = printed(cell["output"]), list(shown[i]), (-1, None), []
        end = steps if i == len(cells) - 1 else cell["step_after"]
        over, now = "SUCCESS" in (cell["error"] or ""), at
        for k, call in enumerate(cell["calls"]):
            name = call["name"]
            text = answers.pop(0)[1] if answers and answers[0][0] == name else None
            taken = STEPS.search(text or "")
            at_call = line_of(cell["code"], call, at_call), call
            row = {"name": name, "args": call["args"], "line": cell["code"].count("\n", 0, at_call[0]), "steps": int(taken.group(1)) if taken else 0,
                   **places(name, text)}
            if name == "goto":
                row["target"] = [round(v, 3) for v in next(targets)]
            row["asked"] = asked(call, row.get("target"))
            if over and k == len(cell["calls"]) - 1:                        # it was running when the task was done
                row["steps"], row["answer"] = end - now, ("the task is done", "the simulator reports success", 1)
            elif name == "look":
                row["picture"] = pictures.pop(0)
            else:
                row["answer"] = answered(call, text)
            now += row["steps"]
            last = calls[-1] if calls else None
            if last and (last["name"], last["line"], last["steps"], sort_of(last)) == (name, row["line"], 0, sort_of(row)):       # one row for a loop
                last["times"] = last.get("times", 1) + 1
                last["points"] = last.get("points", []) + row.get("points", [])
                assert last["answer"][2] == row["answer"][2]
            else:
                calls.append(row)
        assert not answers and not pictures and now == end, (i, answers, pictures, now, end)
        found.append({"code": cell["code"], "from": at, "to": end, "seconds": round(cell["t"], 1), "read": read,
                      "tokens": [reply["usage"]["prompt"], reply["usage"]["completion"]], "thought": round(reply["seconds"], 1), "calls": calls})
        read, at = {"text": said[i].strip(), "pictures": shown[i]}, end
    return found
