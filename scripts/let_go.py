"""Does a rescue still count once the hand has let go?

LIBERO ends an episode the moment its rule is met, which can be while the bottle is still in the hand. So every success of a run of
hand_over.py is played again to its last step, bit for bit; then the hand opens, rises and waits, and LIBERO's rule is asked once more.

    python scripts/let_go.py --source runs/swapped/hand_over/<run> --tag t9_agent

Runs with LIBERO's Python; needs neither a policy nor a GPU.
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

from hand_over import drawn, take_over
from recoveryladder import loop
from recoveryladder.runs import Run, rows_of

AFTERWARDS = [loop.HOLD] * 15 + [[0, 0, 0.4, 0, 0, 0, -1.0]] * 25 + [loop.HOLD] * 20        # open, rise by some 5 cm, wait


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, required=True, help="a run of hand_over.py")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load((args.source / "config.yaml").read_text())
    episodes = {e["name"]: (e, record, stop) for s in config["source"] for e, record, stop in drawn(Path(s), config["draw"])}
    run = Run(args.source.parts[-3], "let_go", args.tag, {**vars(args), "source": str(args.source)}, debug=args.debug)
    envs, rows = {}, []
    for name in [r["name"] for r in rows_of(args.source) if r["success"] == "True"]:
        after = np.load(args.source / "data" / "episodes" / f"{name}.npz")
        takeover = take_over(envs, *episodes[name], config["extra_steps"])
        for action, who in zip(after["actions"], after["who"]):
            takeover.step(action, who)
        off = float(np.abs(takeover.env.get_sim_state() - after["last_state"]).max())
        for action in AFTERWARDS:
            takeover.env.step(action)
        exact = off < 1e-5                                     # a replay that ended elsewhere says nothing about the rescue
        rows.append({"name": name, "holds": bool(takeover.env.done) if exact else None, "replay_off_by": off})
        run.save_rows("episodes", rows)
        print(name, {True: "holds", False: "does not hold", None: "was not reproduced"}[rows[-1]["holds"]], f"(replay off by {off:.2g})", flush=True)
    run.save_metrics({"successes": len(rows), "hold": sum(r["holds"] is True for r in rows), "not_reproduced": sum(r["holds"] is None for r in rows)})


if __name__ == "__main__":
    main()
