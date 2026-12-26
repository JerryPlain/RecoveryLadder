"""Hand the episodes that small corrections could not save to someone else, from the moment of the stop.

    --to policy     pi0.5 goes on, as it would without the ladder's second rung
    --to restart    the hand lets go and returns to the home pose, and pi0.5 tries again
    --to agent      Fast-RUA's robot-use agent takes the arm (served by slurm/agent.sbatch, or see docs/reproduce.md)

From every --source, runs of evaluate.py with the stop rule, --draw of the episodes that failed after a stop are drawn at random, always the same
ones. Each is played back to its stop bit for bit, and whoever takes over has the steps that were left plus --extra-steps.

    python scripts/hand_over.py --source runs/swapped/evaluate/<run> --to agent --draw 20 --tag t0_agent

Runs with LIBERO's Python; the agent's side runs in its own environment.
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import imageio
import numpy as np
import yaml

from recoveryladder import episodes, loop
from recoveryladder.handover import takeover as tk
from recoveryladder.runs import Run, rows_of
from recoveryladder.servers import serving

AGENT_SETTINGS = {"api": "openai", "responses": "false", "stream": "false", "reasoning_effort": "", "depth": "true",      # those of Fast-RUA's
                  "skills": "false", "max_turns": "60", "budget_s": "1800", "images_max": "20", "images_low": "14"}   # own LIBERO evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, nargs="+", required=True)
    parser.add_argument("--to", choices=("policy", "restart", "agent"), required=True)
    parser.add_argument("--draw", type=int, required=True, help="episodes per source")
    parser.add_argument("--extra-steps", type=int, default=300)
    parser.add_argument("--api-base", help="with --to agent: where the language model is served")
    parser.add_argument("--model", default="fast-rua-27b-rl", help="with --to agent: its name there")
    parser.add_argument("--sam3-url", help="with --to agent: where the segmentation model is served")
    parser.add_argument("--script", default="", help="with --to agent: run this file of code instead of asking a model")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    chosen = [found for source in args.source for found in drawn(source, args.draw)]
    config = {**vars(args), "source": [str(s) for s in args.source], "episodes": [e["name"] for e, _, _ in chosen]}
    run = Run(yaml.safe_load((args.source[0] / "config.yaml").read_text())["setting"], "hand_over", args.tag, config, debug=args.debug)
    for folder in ("videos", "data/episodes"):
        (run.dir / folder).mkdir(parents=True, exist_ok=True)

    rows = []
    for row in (with_agent if args.to == "agent" else with_policy)(chosen, args, run):
        rows.append(row)
        run.save_rows("episodes", rows)
        print({k: row[k] for k in ("name", "success", "steps", "error")}, flush=True)
    run.save_metrics({"episodes": len(rows), "successes": sum(r["success"] for r in rows), "errors": sum(bool(r["error"]) for r in rows),
                      "seconds_per_episode": float(np.mean([r["seconds"] for r in rows]))})


def drawn(source, n):
    """(episode, its record, the step of its stop) for ``n`` of a run's episodes that failed after a stop."""
    config = yaml.safe_load((source / "config.yaml").read_text())
    known = {e["name"]: e for t in config["tasks"] for e in episodes.SETTINGS[config["setting"]](t, config["split"])}
    failed = [r for r in rows_of(source) if r["stopped"] and r["success"] != "True"]
    for i in sorted(np.random.default_rng(0).choice(len(failed), size=min(n, len(failed)), replace=False)):
        name = failed[i]["name"]
        yield known[name], np.load(source / "data" / "episodes" / f"{name}.npz"), int(failed[i]["stopped"])


def env_of(envs, episode):
    """The episode's simulator; one per scene is enough."""
    if episode["scene"] not in envs:
        envs[episode["scene"]] = loop.make_env(episode["scene"])
    return envs[episode["scene"]]


def take_over(envs, episode, record, stop, extra_steps):
    return tk.Takeover(env_of(envs, episode), record, stop, episode["language"], loop.MAX_STEPS - stop + extra_steps, episodes.begin(episode))


def finish(run, episode, takeover, begin, error="", **more):
    """Keep what happened; the episode's row."""
    name, success = episode["name"], bool(takeover and takeover.success)
    if takeover:
        np.savez_compressed(run.data / "episodes" / f"{name}.npz", **takeover.recording())
        imageio.mimwrite(run.dir / "videos" / f"{name}_{'success' if success else 'failure'}.mp4", takeover.frames, fps=20)
    return {"name": name, "task_id": episode["task_id"], "success": success, "stop": takeover.stop if takeover else None,
            "steps": len(takeover.actions) if takeover else 0, "seconds": round(time.time() - begin, 1), "error": error, **more}


def with_policy(chosen, args, run):
    envs = {}
    with serving("policy_server.py", log=run.dir / "logs/policy.log") as policy:
        for episode, record, stop in chosen:
            begin = time.time()
            home = tk.home_of(env_of(envs, episode), episode["init_state"]) if args.to == "restart" else None
            takeover = take_over(envs, episode, record, stop, args.extra_steps)
            if home:
                tk.go_home(takeover, *home)
            tk.go_on(takeover, policy, episode["noise_seed"])
            yield finish(run, episode, takeover, begin)


def with_agent(chosen, args, run):
    """Fast-RUA's own program plays each episode through handover/agent.py; its whole conversation is kept in data/agent."""
    from rua_harness.benches import daemon

    from recoveryladder.handover import agent
    fast_rua, envs = Path(os.environ["FAST_RUA_DIR"]), {}
    address = Path(tempfile.mkdtemp(prefix="ladder-")) / "agent.sock"                # a socket's path may have about 100 characters
    settings = {**AGENT_SETTINGS, "api_base": args.api_base or "", "model": args.model, "sam3_url": args.sam3_url or "",
                "script": args.script and os.path.abspath(args.script)}
    for episode, record, stop in chosen:
        begin, error, out = time.time(), "", run.data / "agent" / episode["name"]
        out.mkdir(parents=True)
        server = agent.Server(lambda task, seed: take_over(envs, episode, record, stop, args.extra_steps))
        listener = daemon.listen(str(address))
        listener.settimeout(10)
        command = [str(fast_rua / ".venv-agent/bin/python"), "-m", "rua_harness.benches.run", "--bench", "libero", "--profile", "libero",
                   "--task", f"{Path(episode['scene']).parent.name}_t{episode['task_id']}", "--seed", str(episode["index"]), "--python", "served",
                   "--sim-socket", str(address), "--out", str(out)]
        with open(out / "agent.log", "w") as log:
            process = subprocess.Popen(command + [x for k, v in settings.items() for x in ("--set", f"{k}={v}")], cwd=out, stdout=log,
                                       stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": str(fast_rua / "harness/src"),
                                                                      "OPENAI_API_KEY": "local", "NO_PROXY": "*", "no_proxy": "*"})
            try:
                agent.serve_one(listener, server, process)
            except RuntimeError as e:
                error = str(e)
            finally:
                listener.close()
                process.wait(timeout=300)
        result = next(out.rglob("result.json"), None)
        said = json.loads(result.read_text()) if result else {"end": "error", "errors": ["no result.json"]}
        if said.get("end") == "error":                       # something other than the model broke
            error = error or " | ".join(said.get("errors", []))[:500] or "ended in an error"
        yield finish(run, episode, server.sim.takeover if server.sim is not None else None, begin, error, turns=said.get("turns"))


if __name__ == "__main__":
    main()
