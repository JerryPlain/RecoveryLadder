"""The first rung as a server: the alarm and the planner of Back on Track, on openpi's websocket protocol.

    reset     {"seed", "task"}                       a new episode; the planner's random numbers come from (seed, step)
    watch     {"image", "wrist", "state", "step"}    what the policy sees; answers with the value and whether the alarm rings
    correct   {"chunk", "step"}                      the policy's chunk at the step just watched; answers with the corrected one, the value
                                                     imagined after its first five actions, and how far it moved the arm's actions

    python scripts/correction_server.py --checkpoints checkpoints      started by evaluate.py; runs with the models' Python
"""
import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from openpi.serving import websocket_policy_server

from recoveryladder.correct import checkpoint, planner
from recoveryladder.correct.alarm import Alarm
from recoveryladder.correct.features import Encoder
from recoveryladder.loop import CHUNK


class CorrectionServer:
    def __init__(self, checkpoints, encoder, device):
        self.checkpoints, self.encoder, self.device, self.loaded = Path(checkpoints), encoder, device, {}

    @torch.no_grad()
    def infer(self, request):
        return getattr(self, request.pop("request"))(**request)

    def reset(self, seed, task):
        if task not in self.loaded:
            self.loaded[task] = checkpoint.load(self.checkpoints / f"t{task}", self.device)
        (self.value, self.world_model, self.basis), self.seed, self.alarm = self.loaded[task], int(seed), Alarm()
        return {}

    def watch(self, image, wrist, state, step):
        assert step == len(self.alarm.values), f"step {step} after {len(self.alarm.values)} steps"
        x = self.encoder.states(image[None], wrist[None], np.asarray(state, dtype=np.float32)[None])[0]
        self.state = torch.as_tensor(x, device=self.device)
        value = self.value(self.state[None]).item()
        return {"value": value, "alarm": self.alarm.hear(value)}

    def correct(self, chunk, step):
        assert step == len(self.alarm.values) - 1, "a correction belongs to the step just watched"
        chunk = torch.as_tensor(np.array(chunk, dtype=np.float32)[:planner.HORIZON], device=self.device)
        actions = planner.search(chunk, self.state, self.world_model, self.value, self.basis,
                                 planner.generator_for(self.seed, step, self.device))
        after = self.world_model.rollout(self.state[None], actions[None, :CHUNK])[:, -1]
        moved = (actions - chunk)[:CHUNK, :planner.ARM].norm(dim=1).mean()
        return {"actions": actions.cpu().numpy(), "imagined": self.value(after).item(), "size": moved.item()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--checkpoints", type=Path, required=True, help="a folder with t0, t3, ... (correct/checkpoint.py)")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    server = CorrectionServer(args.checkpoints, Encoder(device), device)
    websocket_policy_server.WebsocketPolicyServer(server, host="0.0.0.0", port=args.port, metadata={}).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
