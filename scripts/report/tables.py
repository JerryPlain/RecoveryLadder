"""Every number the README reports, recomputed from the per-episode ledgers in results/.

    python scripts/report/tables.py            prints them and writes results/tables.md
"""
import csv
from pathlib import Path

import numpy as np

from recoveryladder.episodes import TASKS
from recoveryladder.stats import paired_difference, wilson

RESULTS = Path(__file__).resolve().parents[2] / "results"
METHODS = {"policy": "pi0.5 alone", "correct": "+ corrections", "ladder": "+ corrections, stop rule"}
HELPERS = {"policy": "pi0.5 goes on", "restart": "back home, pi0.5 again", "untrained agent": "agent, untrained model", "agent": "agent (Fast-RUA)"}


def ledger(name):
    with open(RESULTS / f"{name}.csv") as f:
        return list(csv.DictReader(f))


def column(rows, name):
    return np.array([int(r[name]) for r in rows])


def rate(k, n):
    low, high = wilson(k, n)
    return f"{100 * k / n:.1f} % ({100 * low:.0f} to {100 * high:.0f})"


def points(x):
    return f"{100 * x:+.1f}"


def success_table(rows, methods):
    """Successes per task and their mean over the tasks."""
    tasks = sorted({int(r["task_id"]) for r in rows})
    yield "| task | episodes | " + " | ".join(METHODS[m] for m in methods) + " |"
    yield "|---|---:|" + "---:|" * len(methods)
    means = {m: [] for m in methods}
    for t in tasks:
        mine = [r for r in rows if int(r["task_id"]) == t]
        cells = []
        for m in methods:
            k = int(column(mine, m).sum())
            means[m].append(k / len(mine))
            cells.append(rate(k, len(mine)))
        yield f"| t{t}, {TASKS[t]} | {len(mine)} | " + " | ".join(cells) + " |"
    if len(tasks) > 1:
        yield f"| **mean** | {len(rows)} | " + " | ".join(f"**{100 * np.mean(means[m]) + 1e-9:.1f} %**" for m in methods) + " |"


def compared(rows, ours, theirs):
    a, b = column(rows, ours), column(rows, theirs)
    mean, (low, high) = paired_difference(a, b, column(rows, "task_id"))
    return (f"{METHODS[ours]} against {METHODS[theirs]}: {points(mean)} points (95 % interval {points(low)} to {points(high)}); "
            f"{int(((a == 1) & (b == 0)).sum())} of {int((b == 0).sum())} failures turned into successes, "
            f"{int(((a == 0) & (b == 1)).sum())} of {int((b == 1).sum())} successes into failures")


def after_table(rows):
    tasks = sorted({int(r["task_id"]) for r in rows})
    yield "| who takes over | " + " | ".join(f"t{t}" for t in tasks) + " | together | seconds per episode |"
    yield "|---|" + "---:|" * (len(tasks) + 2)
    for to in [h for h in HELPERS if any(r["to"] == h for r in rows)]:
        mine = [r for r in rows if r["to"] == to]
        cells = []
        for t in tasks:
            of = column([r for r in mine if int(r["task_id"]) == t], "success")
            cells.append(f"{of.sum()} / {len(of)}")
        k = int(column(mine, "success").sum())
        yield f"| {HELPERS[to]} | " + " | ".join(cells) + f" | {k} / {len(mine)}, {rate(k, len(mine))} | {np.mean([float(r['seconds']) for r in mine]):.0f} |"


def lines():
    askew, test, swapped, after = (ledger(n) for n in ("askew_val", "askew_test_t0", "swapped_dev", "after_the_stop"))
    yield from ["# Tables", "", "Written by `scripts/report/tables.py` from the ledgers in this folder. Intervals are 95 % Wilson intervals.", ""]
    yield from ["## Askew scenes, validation", "", *success_table(askew, METHODS), ""]
    yield from [f"- {compared(askew, *pair)}" for pair in (("correct", "policy"), ("ladder", "correct"), ("ladder", "policy"))]
    corrections = {m: int(column(askew, f"{m}_corrections").sum()) for m in ("correct", "ladder")}
    stopped = [r for r in askew if r["ladder_stopped"]]
    yield (f"- corrections made: {corrections['correct']:,} without the rule, {corrections['ladder']:,} with it "
           f"({100 * (corrections['ladder'] / corrections['correct'] - 1):.0f} %)")
    yield f"- stopped: {len(stopped)} of {len(askew)} episodes, of which {int(column(stopped, 'ladder').sum())} still succeeded"
    yield from ["", "## Askew scenes, test split (t0 only, corrections without the rule)", "", *success_table(test, ("policy", "correct"))]
    yield from ["", "## Swapped scenes, seeds 0 to 19", "", *success_table(swapped, METHODS), ""]
    for t, mine in ((t, [r for r in swapped if int(r["task_id"]) == t]) for t in (0, 3, 5, 9)):
        at = [int(r["ladder_stopped"]) for r in mine if r["ladder_stopped"]]
        yield f"- t{t}: {len(at)} of {len(mine)} stopped, at step {np.median(at):.0f} in the median"
    for setting, title in (("askew", "10 stopped failures per task"), ("swapped", "all 60 stopped failures of t0, t5, t9")):
        yield from ["", f"## After the stop, {setting}: {title}", "", *after_table([r for r in after if r["setting"] == setting])]
    agent = [r for r in after if r["to"] == "agent"]
    seen, unseen = ([r for r in agent if lo <= int(r["name"][-2:]) < lo + 10] for lo in (0, 10))
    rescued = [r for r in agent if r["success"] == "1"]
    by_task = ", ".join(f"t{t} {column(mine, 'holds').sum()} / {len(mine)}" for t in (0, 5, 9) for mine in [[r for r in rescued if int(r["task_id"]) == t]])
    yield from ["", f"- Fast-RUA on seeds 0 to 9, the range of its training data: {column(seen, 'success').sum()} / {len(seen)}; on seeds 10 to 19: "
                f"{column(unseen, 'success').sum()} / {len(unseen)}",
                f"- its rescues that still count after the hand has opened, risen and waited: {column(rescued, 'holds').sum()} / {len(rescued)} ({by_task})"]


if __name__ == "__main__":
    text = "\n".join(lines()) + "\n"
    (RESULTS / "tables.md").write_text(text)
    print(text)
