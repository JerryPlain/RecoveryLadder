"""The video's plan: which moment of which recording is shown when. Shared by render_moment.py, which draws the scenes in LIBERO's
environment, and hero.py, which puts them together in another."""
import json

import numpy as np

from recoveryladder.runs import REPO

FPS = 25
EPISODE = "t9_s18"
CALM, SLOW, FAST, FASTER = 22, 7, 45, 125        # steps per second: before the first correction, during them, after the stop, and at the end
PAUSE, FADE, HOLD = 1.5, 0.4, 3.6                # seconds: at the stop, into the three endings, and on the last picture
ENDINGS = ("policy", "restart", "agent")


def moment(episode=EPISODE):
    """(arrays, facts) of a file written by moments.py."""
    folder = REPO / "results" / "moments"
    return dict(np.load(folder / f"{episode}.npz")), json.loads((folder / f"{episode}.json").read_text())


def first_part(data, about):
    """The step shown in every frame until the stop, and the pause on it."""
    stop, first = about["stop"], data["corrections"][0, 0] - 4
    steps = [*np.arange(0, first, CALM / FPS), *np.arange(first, stop, SLOW / FPS)]
    return np.array(steps + [stop] * round(PAUSE * FPS), dtype=float)


def second_part(about):
    """The steps since the stop shown in every frame; each ending stays on its last one."""
    lengths = {e: about["endings"][e]["steps"] for e in ENDINGS}
    done, longest = lengths["agent"], max(lengths.values())
    steps = np.array([*np.arange(0, done, FAST / FPS), *np.arange(done, longest, FASTER / FPS)] + [longest] * round(HOLD * FPS), dtype=float)
    return {e: np.minimum(steps, lengths[e]) for e in ENDINGS}
