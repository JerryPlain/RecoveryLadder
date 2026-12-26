"""Play episodes with pi0.5, alone or with the first rung, and record every step.

    python scripts/evaluate.py --setting askew --split val --tasks 0 --tag t0_policy                                  the policy alone
    python scripts/evaluate.py ... --correct checkpoints --tag t0_ladder                              corrections, until they stop helping
    python scripts/evaluate.py ... --correct checkpoints --never-stop --tag t0_correct                             Back on Track as it is

--paired-with names another run of the same episodes: each must be that run's bit for bit until the first correction, or, against a run with
corrections, until the stop. Runs with LIBERO's Python and needs a GPU for the models and the renderer.
"""
import argparse
import contextlib
import time

import imageio
import numpy as np

from recoveryladder import episodes, loop
from recoveryladder.runs import Run, rows_of
from recoveryladder.servers import serving
from recoveryladder.stats import wilson


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--setting", choices=episodes.SETTINGS, required=True)
    parser.add_argument("--split", required=True, help="train, val, test, debug (askew) or dev (swapped)")
    parser.add_argument("--tasks", type=int, nargs="+", required=True)
    parser.add_argument("--limit", type=int, help="only the first episodes of each task")
    parser.add_argument("--correct", metavar="CHECKPOINTS", help="use the first rung, with the models in this folder")
    parser.add_argument("--never-stop", action="store_true", help="with --correct: go on correcting to the end")
    parser.add_argument("--paired-with", help="another run of the same episodes to check against and to compare with")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    run = Run(args.setting, "evaluate", args.tag, vars(args).copy(), debug=args.debug)
    for folder in ("videos", "data/episodes"):
        (run.dir / folder).mkdir(parents=True, exist_ok=True)
    rows = []
    with serving("policy_server.py", log=run.dir / "logs/policy.log") as policy, correction(args, run) as help:
        for task_id in args.tasks:
            env = None
            for episode in list(episodes.SETTINGS[args.setting](task_id, args.split))[:args.limit]:
                env = env or loop.make_env(episode["scene"])
                rows.append(play(env, episode, policy, help, run))
                run.save_rows("episodes", rows)                                               # kept as it goes
                print({k: rows[-1][k] for k in ("name", "success", "steps", "stopped")}, flush=True)
            env.close()

    n, k = len(rows), sum(r["success"] for r in rows)
    metrics = {"episodes": n, "successes": k, "success_rate": k / n, "interval": wilson(k, n),
               "corrections": sum(r["corrections"] for r in rows), "stopped": sum(r["stopped"] is not None for r in rows),
               "errors": sum(bool(r["error"]) for r in rows)}
    if args.paired_with:
        metrics["paired"] = compare(run.dir, args.paired_with, rows)
    run.save_metrics(metrics)


@contextlib.contextmanager
def correction(args, run):
    if not args.correct:
        yield None
        return
    with serving("correction_server.py", "--checkpoints", args.correct, log=run.dir / "logs/correction.log") as server:
        yield loop.Correction(server, stop=not args.never_stop)


def play(env, episode, policy, help, run):
    """One episode: its row of tables/episodes.csv; the rest goes to data/episodes and videos."""
    begin, name = time.time(), episode["name"]
    if help is not None:
        help.reset(episode)
    ep = loop.run_episode(env, policy=policy, prompt=episode["language"], noise_seed=episode["noise_seed"], help=help,
                          **episodes.begin(episode))
    plans, values = (help.plans, help.values) if help is not None else ([], [])
    imageio.mimwrite(run.dir / "videos" / f"{name}_{'success' if ep.success else 'failure'}.mp4", ep.frames, fps=20)
    np.savez_compressed(run.data / "episodes" / f"{name}.npz", states=ep.states, actions=ep.actions, corrected=ep.corrected,
                        values=np.array(values), chunks=np.array([p["chunk"] for p in plans]).reshape(-1, loop.CHUNK, 7),
                        corrections=np.array([[p[k] for k in ("step", "imagined", "real", "delivered", "size")]
                                              for p in plans]).reshape(-1, 5))
    return {"name": name, "task_id": episode["task_id"], "success": ep.success, "steps": ep.steps, "corrections": len(plans),
            "first": plans[0]["step"] if plans else None, "stopped": help.stopped if help is not None else None,
            "seconds": round(time.time() - begin, 1), "error": ep.error}


def compare(ours, theirs, rows):
    """Whether every episode is the other run's until the two part, and how many end differently."""
    other = {r["name"]: r for r in rows_of(theirs)}
    corrected = any(int(r["corrections"]) for r in other.values())
    same, rescued, broken = True, [], []
    for r in rows:
        name, part = r["name"], r["stopped" if corrected else "first"]
        a, b = (np.load(f"{d}/data/episodes/{name}.npz")["states"] for d in (ours, theirs))
        upto = max(len(a), len(b)) if part is None else part + 1
        success = other[name]["success"] == "True"
        same &= np.array_equal(a[:upto], b[:upto]) and (part is not None or r["success"] == success)
        if r["success"] != success:
            (rescued if r["success"] else broken).append(name)
    return {"identical_until_they_part": bool(same), "rescued": len(rescued), "broken": len(broken),
            "rescued_episodes": rescued, "broken_episodes": broken}


if __name__ == "__main__":
    main()
