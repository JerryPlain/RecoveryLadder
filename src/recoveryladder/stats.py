"""Intervals for the results tables."""
import numpy as np


def wilson(k, n, z=1.96):
    """The 95 % Wilson interval of a success rate k / n: inside [0, 1], and fine for small n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, float(centre - half)), min(1.0, float(centre + half))


def paired_difference(ours, theirs, groups, draws=10_000, seed=0):
    """The mean difference between two methods on the same episodes, first within each group (task) and then over the
    groups, with a 95 % bootstrap interval: episodes resampled within their group."""
    ours, theirs, groups = np.asarray(ours, float), np.asarray(theirs, float), np.asarray(groups)
    parts = [(ours - theirs)[groups == g] for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    boot = np.mean([d[rng.integers(len(d), size=(draws, len(d)))].mean(1) for d in parts], axis=0)
    return float(np.mean([d.mean() for d in parts])), tuple(np.percentile(boot, [2.5, 97.5]).tolist())
