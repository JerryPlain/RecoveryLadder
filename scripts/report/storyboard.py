"""The video's plan: two acts, each with two pictures side by side that begin the same and part at one step. Shared by render_moment.py, which
draws the scenes in LIBERO's environment, and hero.py, which puts them together in another."""
import json

import numpy as np

from recoveryladder.runs import REPO

FPS = 25
# An act: the episode, what the left and the right picture show after the step where they part, and the stretches of the video. A stretch is
# (seconds, step at its end on the left, on the right, camera at its end: 0 is the whole table, 1 close to the hand). Steps count from the start.
ACTS = (
    {"episode": "t9_val260", "left": "policy", "right": "correct",               # the arm starts askew: one correction is enough
     "stretches": ((2.4, 50, 50, 0), (1.3, 64, 64, 1), (1.8, 64, 64, 1), (3.0, 95, 95, 1), (1.7, 127, 127, 0), (2.8, 299, 127, 0), (1.8, 299, 127, 0))},
    {"episode": "t9_s18", "left": "correct", "right": "agent",                   # rack and cabinet have traded places: it takes an agent
     "stretches": ((2.0, 46, 46, 0), (4.2, 82, 82, 1), (1.6, 82, 82, 1), (1.0, 100, 112, 0), (5.0, 299, 416, 0), (2.4, 299, 416, 0))})
STEPS_AHEAD = 24                                                                 # of the hand's path, drawn where the two part


def moment(episode="t9_s18"):
    """(arrays, facts) of a file written by moments.py."""
    folder = REPO / "results" / "moments"
    return dict(np.load(folder / f"{episode}.npz")), json.loads((folder / f"{episode}.json").read_text())


def states(data, ending):
    """The simulator's states of the whole episode with this ending."""
    return np.concatenate([data["first"][:-1], data[ending]])


def timeline(act):
    """Per frame: the step on the left, the step on the right, and how close the camera is."""
    left, right, close, frames = 0.0, 0.0, 0.0, []
    for seconds, to_left, to_right, to_close in act["stretches"]:
        share = np.arange(1, round(seconds * FPS) + 1) / round(seconds * FPS)
        ease = share * share * (3 - 2 * share)
        frames.append(np.c_[left + share * (to_left - left), right + share * (to_right - right), close + ease * (to_close - close)])
        left, right, close = to_left, to_right, to_close
    return np.concatenate(frames)
