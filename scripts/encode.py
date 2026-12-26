"""Turn the pictures kept by scripts/replay.py into the states that the value and the world model take (correct/features.py).

    python scripts/encode.py runs/askew/inputs/<run>            writes data/features there and deletes data/images

Runs with the models' Python, on a GPU.
"""
import argparse
import shutil

import numpy as np
import torch

from recoveryladder.correct.features import Encoder
from recoveryladder.runs import Run


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run")
    parser.add_argument("--keep-images", action="store_true")
    args = parser.parse_args()
    run, encoder = Run.reopen(args.run), Encoder(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    (run.data / "features").mkdir(exist_ok=True)
    for path in sorted((run.data / "images").glob("*.npz")):
        seen = np.load(path)
        np.savez_compressed(run.data / "features" / path.name, states=encoder.states(seen["agent"], seen["wrist"], seen["proprio"]),
                            actions=seen["actions"], success=seen["success"])
        print(path.stem, flush=True)
    if not args.keep_images:
        shutil.rmtree(run.data / "images")


if __name__ == "__main__":
    main()
