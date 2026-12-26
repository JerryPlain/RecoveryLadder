"""When the value is too high (Back on Track, Sec. IV-A): the mean of the current and the two previous values against a threshold that
falls with time, 1 / (1 + exp((t - 60) / 10)), t counted from the policy's first action."""
import numpy as np

MIDDLE, WIDTH, WINDOW = 60, 10, 3


def threshold(t):
    return 1.0 / (1.0 + np.exp((np.asarray(t, dtype=float) - MIDDLE) / WIDTH))


def smoothed(values):
    """The signal at every step: the mean of the last WINDOW values, fewer at the start."""
    values = np.asarray(values, dtype=float)
    return np.array([values[max(0, t - WINDOW + 1):t + 1].mean() for t in range(len(values))])


def first_alarm(values):
    """The first step at which it rings, or None."""
    above = np.nonzero(smoothed(values) > threshold(np.arange(len(values))))[0]
    return int(above[0]) if len(above) else None


class Alarm:
    """The alarm during an episode: told one value per step, says whether it rings."""

    def __init__(self):
        self.values = []

    def hear(self, value):
        self.values.append(float(value))
        return bool(np.mean(self.values[-WINDOW:]) > threshold(len(self.values) - 1))
