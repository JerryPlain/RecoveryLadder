"""Collect one stopped episode and everything that was tried from its stop into one small file, for the video and the demo page.

    python scripts/report/moments.py t9_s18 --first runs/swapped/evaluate/<run> --policy <run> --restart <run> --agent <run>

writes results/moments/<episode>.npz: the simulator's states up to the stop and after it under each helper, the values and the corrections
(step, value promised, value found, share delivered, size); and <episode>.json: the instruction, and the code that the agent wrote, turn by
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
    parser.add_argument("--first", type=Path, required=True, help="the run of evaluate.py that was stopped")
    for to in ("policy", "restart", "agent"):
        parser.add_argument(f"--{to}", type=Path, required=True, help=f"the run of hand_over.py --to {to}")
    args = parser.parse_args()

    first = np.load(args.first / "data" / "episodes" / f"{args.episode}.npz")
    after = {to: np.load(getattr(args, to) / "data" / "episodes" / f"{args.episode}.npz") for to in ("policy", "restart", "agent")}
    stop = int(after["agent"]["stop"])
    data = {"first": first["states"][:stop + 1], "values": first["values"][:stop + 1], "corrections": first["corrections"]}
    about = {"episode": args.episode, "stop": stop, "endings": {}}
    for to, record in after.items():
        assert int(record["stop"]) == stop and np.array_equal(record["states"][0], first["states"][stop])
        data[to] = np.concatenate([record["states"], record["last_state"][None]])
        row = next(r for r in rows_of(getattr(args, to)) if r["name"] == args.episode)
        about["endings"][to] = {"success": row["success"] == "True", "steps": len(record["states"])}
    data["home"] = int((after["restart"]["who"] == "home").sum())
    about["turns"] = turns_of(args.agent / "data" / "agent" / args.episode, 600 - stop, about["endings"]["agent"]["steps"])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{args.episode}.npz", **{k: np.asarray(v, np.float32) for k, v in data.items()})
    (OUT / f"{args.episode}.json").write_text(json.dumps(about, indent=1) + "\n")
    print({k: np.shape(v) for k, v in data.items()}, about["endings"], [(t["from"], t["to"]) for t in about["turns"]])


if __name__ == "__main__":
    main()
