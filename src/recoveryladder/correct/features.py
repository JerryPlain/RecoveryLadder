"""What the value and the world model see of a step: the pooled SigLIP2 embedding of the agent view (768), that of the wrist view
(768) and the policy's raw 8-number state, 1544 numbers in this order. One encoder for training (scripts/encode.py) and for the
server (scripts/correction_server.py), so that both see the same."""
from pathlib import Path

import numpy as np
import torch

ENCODER, REVISION = "google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
CAMERA, PROPRIO, ACTION = 768, 8, 7
STATE = 2 * CAMERA + PROPRIO
BATCH = 256


class Encoder:
    def __init__(self, device):
        from transformers import AutoImageProcessor, AutoModel
        self.device = device
        self.model = AutoModel.from_pretrained(ENCODER, revision=REVISION).to(device).eval()
        self.processor = AutoImageProcessor.from_pretrained(ENCODER, revision=REVISION, use_fast=False)

    @torch.no_grad()
    def embed(self, images):
        """(N, 224, 224, 3) uint8 to (N, 768)."""
        out = []
        for i in range(0, len(images), BATCH):
            pixels = self.processor(images=list(images[i:i + BATCH]), return_tensors="pt")["pixel_values"]
            out.append(self.model.get_image_features(pixel_values=pixels.to(self.device)).float().cpu().numpy())
        return np.concatenate(out)

    def states(self, agent, wrist, proprio):
        """The states of N steps, (N, 1544)."""
        return np.concatenate([self.embed(agent), self.embed(wrist), proprio], axis=1).astype(np.float32)


def episodes_in(run):
    """The encoded episodes of a run of scripts/encode.py, in name order: (states (T + 1, 1544), actions (T, 7), success)."""
    for path in sorted((Path(run) / "data" / "features").glob("*.npz")):
        episode = np.load(path)
        yield episode["states"], episode["actions"], bool(episode["success"])
