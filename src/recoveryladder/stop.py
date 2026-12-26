"""When to climb: the rule that tells a correction that helps from one that does not.

Every correction comes with a promise, the drop of the value that the world model imagined. Five steps later the real drop is known. A
correction falls short if it delivered less than a quarter of what it promised; two in a row, and small corrections are over for this
episode. This is the ratio test of trust-region methods, asked not of a step size but of a kind of help.
"""
RATIO = 0.25                   # below this share of the promise, a correction has fallen short
IN_A_ROW = 2                   # one reading is noisy
MIN_PROMISE = 0.01             # a smaller promise cannot be judged, and ends the row


def delivered(value_before, value_imagined, value_after):
    """The share of the promised drop that came true: 1 as imagined, 0 nothing, negative worse than before; NaN if nothing
    was promised."""
    promise = value_before - value_imagined
    return (value_before - value_after) / promise if promise > MIN_PROMISE else float("nan")


class StopRule:
    def __init__(self, ratio=RATIO, in_a_row=IN_A_ROW):
        self.ratio, self.in_a_row, self.short, self.stopped = ratio, in_a_row, 0, False

    def judge(self, value_before, value_imagined, value_after):
        """Told after every correction; returns the share it delivered."""
        share = delivered(value_before, value_imagined, value_after)
        self.short = self.short + 1 if share < self.ratio else 0
        self.stopped = self.stopped or self.short >= self.in_a_row
        return share
