"""Play the episodes of a run again and keep what the policy saw at every step, to train the first rung on.

Setting each recorded state and rendering it would not give the same pictures: robosuite takes its observation a little after a control step
begins, and the gripper's command is not part of the state. So the whole episode is played again with its recorded actions, and it
must come out bit for bit as recorded, or it is not kept. An episode of T actions gives T + 1 rows.

    python scripts/replay.py --source runs/askew/evaluate/<run> --tag t0_train

Runs with LIBERO's Python and needs a renderer; scripts/encode.py comes next.
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

from recoveryladder import episodes, loop
from recoveryladder.handover.takeover import Playback
from recoveryladder.runs import Run, rows_of


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, required=True, help="a run of evaluate.py")
    parser.add_argument("--limit", type=int, help="only the first episodes")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load((args.source / "config.yaml").read_text())
    known = {e["name"]: e for t in config["tasks"] for e in episodes.SETTINGS[config["setting"]](t, config["split"])}
    run = Run(config["setting"], "inputs", args.tag, {**vars(args), "source": str(args.source)}, debug=args.debug)
    (run.data / "images").mkdir()
    envs, rows = {}, []
    for recorded in rows_of(args.source)[:args.limit]:
        episode, record = known[recorded["name"]], np.load(args.source / "data" / "episodes" / f"{recorded['name']}.npz")
        if episode["scene"] not in envs:
            envs[episode["scene"]] = loop.make_env(episode["scene"])
        ep = loop.run_episode(envs[episode["scene"]], policy=Playback(record["actions"]), prompt=episode["language"],
                              **episodes.begin(episode))
        success = recorded["success"] == "True"
        same = (not ep.error and ep.success == success and np.array_equal(ep.states, record["states"])
                and np.array_equal(ep.actions, record["actions"]))
        if same:
            agent, wrist, proprio = (np.stack(seen + [last]) for seen, last in zip((ep.frames, ep.wrist, ep.proprio), ep.last))
            np.savez_compressed(run.data / "images" / f"{episode['name']}.npz", agent=agent, wrist=wrist,
                                proprio=proprio.astype(np.float32), actions=ep.actions, success=success)
        rows.append({"name": episode["name"], "success": success, "steps": len(record["actions"]), "reproduced": same,
                     "error": ep.error})
        run.save_rows("episodes", rows)
        print(episode["name"], "reproduced" if same else "NOT reproduced", flush=True)
    run.save_metrics({"episodes": len(rows), "reproduced": sum(r["reproduced"] for r in rows)})


if __name__ == "__main__":
    main()
