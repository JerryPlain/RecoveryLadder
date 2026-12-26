"""Collect one episode, and what came of it from one step on under different help, into one small file for the video and the demo page.

    python scripts/report/moments.py t9_s18 --first <run> --ending policy=<run> restart=<run> agent=<run> correct=<run>
    python scripts/report/moments.py t9_val260 --at 64 --first <run> --ending policy=<run> correct=<run>

They part at the stop, or at the step --at. An ending is a run of hand_over.py, or one of evaluate.py that was the same until then.

Writes results/moments/<episode>.npz: the simulator's states up to that step and after it in each ending, the values and the corrections
(step, value promised, value found, share delivered, size); and <episode>.json: how each ending went, and the code that the agent wrote, turn by
turn, with the steps at which each turn's code began and ended.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from recoveryladder.runs import REPO, rows_of

OUT = REPO / "results" / "moments"
LEFT = re.compile(r"\[(\d+) steps left\]")


def turns_of(folder, budget, steps):
    """The agent's turns: its code, and the first and last step taken while it ran."""
    turns, at = [], 0
    cells = [json.loads(line) for line in open(next(folder.rglob("cells.jsonl")))]
    for i, cell in enumerate(cells):
        left = LEFT.findall(cell["output"])
        end = steps if i == len(cells) - 1 else budget - int(left[-1]) if left else at
        turns.append({"code": cell["code"], "from": at, "to": end, "seconds": round(cell["t"], 1)})
        at = end
    return turns


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("episode")
    parser.add_argument("--first", type=Path, required=True, help="the run of evaluate.py that they share")
    parser.add_argument("--at", type=int, help="the step where they part, if it is not the stop")
    parser.add_argument("--ending", nargs="+", required=True, metavar="NAME=RUN")
    args = parser.parse_args()

    endings = {name: Path(run) for name, run in (e.split("=", 1) for e in args.ending)}
    def load(run):
        return dict(np.load(run / "data" / "episodes" / f"{args.episode}.npz"))

    first, after = load(args.first), {name: load(run) for name, run in endings.items()}
    at = args.at if args.at is not None else next(int(r["stop"]) for r in after.values() if "stop" in r)
    data = {"first": first["states"][:at + 1], "values": first["values"][:at + 1], "corrections": first["corrections"]}
    about = {"episode": args.episode, "stop": at, "endings": {}}
    for name, record in after.items():
        handed = "stop" in record                                    # a run of hand_over.py begins at the stop, one of evaluate.py at step 0
        states = np.concatenate([record["states"], record["last_state"][None]]) if handed else record["states"][at:]
        assert (not handed or int(record["stop"]) == at) and np.array_equal(states[0], first["states"][at])
        data[name] = states
        row = next(r for r in rows_of(endings[name]) if r["name"] == args.episode)
        about["endings"][name] = {"success": row["success"] == "True", "steps": len(states) - handed}
        if "corrections" in record:
            about["endings"][name]["corrections"] = [int(c[0]) for c in record["corrections"]]
        if name == "restart":
            data["home"] = int((record["who"] == "home").sum())
        if name == "agent":
            about["turns"] = turns_of(endings[name] / "data" / "agent" / args.episode, 600 - at, about["endings"][name]["steps"])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{args.episode}.npz", **{k: np.asarray(v, np.float32) for k, v in data.items()})
    (OUT / f"{args.episode}.json").write_text(json.dumps(about, indent=1) + "\n")
    print({k: np.shape(v) for k, v in data.items()}, about["endings"], [(t["from"], t["to"]) for t in about.get("turns", [])])


if __name__ == "__main__":
    main()
