"""The episodes, in two settings of LIBERO-Goal, each defined by itself alone: rerun on its own, an episode is the same.

``askew``     Back on Track's perturbation (perturb.py): the arm starts twisted, the objects slightly off. Splits train
              (200 per task, what the value and the world model learn from), val (300), test (300) and debug (20). Which of
              LIBERO's 50 start states an episode begins from, where the fixtures stand, the perturbation and the policy's
              sampling noise each have a seed drawn from (task, split, index).

``swapped``   LIBERO-PRO's position swap (arXiv 2510.03827): same instructions, but what the task needs has changed places with
              something else. Seed s begins from start state s % 50 with the fixtures placed by seed s, as in Fast-RUA's
              released protocol: seeds 0 to 9 to learn from, 10 to 19 for validation, 20 to 29 the test.

An episode is a dict: name, task_id, index, language, scene (its BDDL file), init_state and its seeds; ``perturbation_seed`` only
if it is perturbed.
"""
import os
from pathlib import Path

import numpy as np

SPLITS = {"debug": 0, "val": 1, "train": 2, "test": 3}                          # askew: the split's key in every seed
SIZES = {"debug": 20, "val": 300, "train": 200, "test": 300}                    # episodes per task
STREAMS = {"perturbation": 0, "noise": 1, "start": 2, "fixtures": 3}
SWAP_SEEDS = {"train": range(0, 10), "val": range(10, 20), "test": range(20, 30), "dev": range(0, 20)}
START_STATES = 50
SWAP_KEY = 2510                                                                 # sets its noise apart from askew's

TASKS = {0: "open the middle drawer of the cabinet", 3: "open the top drawer and put the bowl inside",
         5: "push the plate to the front of the stove", 9: "put the wine bottle on the rack"}      # those studied so far


def seed(task_id, split, index, stream):
    """The 32-bit seed of one random stream of one askew episode."""
    return _draw([task_id, SPLITS[split], index, STREAMS[stream]])


def start_state(task_id, split, index):
    """Which of LIBERO's start states an askew episode begins from: one of the 50, uniformly at random."""
    return int(np.random.default_rng(seed(task_id, split, index, "start")).integers(START_STATES))


def _draw(key):
    return int(np.random.SeedSequence(key).generate_state(1, dtype=np.uint32)[0])


def askew(task_id, split):
    """The askew episodes of one task and split."""
    suite = _suite()
    task, states = suite.get_task(task_id), suite.get_task_init_states(task_id)
    for i in range(SIZES[split]):
        yield {"name": f"t{task_id}_{split}{i:03d}", "task_id": task_id, "index": i, "language": task.language,
               "scene": _scene(task), "init_state": states[start_state(task_id, split, i)],
               "noise_seed": seed(task_id, split, i, "noise"), "fixture_seed": seed(task_id, split, i, "fixtures"),
               "perturbation_seed": seed(task_id, split, i, "perturbation")}


def swapped(task_id, split):
    """The swapped episodes of one task and split."""
    import torch
    root, task = Path(os.environ["LIBERO_PRO_DIR"]), _suite().get_task(task_id)
    states = torch.load(root / "init_files" / "libero_goal_swap" / task.init_states_file)
    for s in SWAP_SEEDS[split]:
        yield {"name": f"t{task_id}_s{s:02d}", "task_id": task_id, "index": s, "language": task.language,
               "scene": str(root / "bddl_files" / "libero_goal_swap" / task.bddl_file), "init_state": states[s % START_STATES],
               "noise_seed": _draw([SWAP_KEY, task_id, s]), "fixture_seed": s}


SETTINGS = {"askew": askew, "swapped": swapped}


def begin(episode):
    """The arguments of loop.run_episode that set an episode's start."""
    start = {"init_state": episode["init_state"], "fixture_seed": episode["fixture_seed"]}
    if "perturbation_seed" in episode:
        from recoveryladder.perturb import MAGNITUDES, apply_episode
        start["perturbation"] = lambda env: apply_episode(env, episode["perturbation_seed"], *MAGNITUDES[episode["task_id"]])
    return start


def _suite():
    from libero.libero import benchmark
    return benchmark.get_benchmark_dict()["libero_goal"]()


def _scene(task):
    from libero.libero import get_libero_path
    return str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)
