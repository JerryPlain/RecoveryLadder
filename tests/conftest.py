"""The tests need no GPU, no simulator and no weights: the environment, the policy and the servers are small stand-ins. LIBERO's
environment (Python 3.8) runs those of the simulator's half, any newer one all of them."""
import sys

if sys.version_info < (3, 9):
    collect_ignore = [f"test_{name}.py" for name in ("value", "world_model", "planner", "checkpoint")]
else:
    import torch
    torch.set_num_threads(4)
