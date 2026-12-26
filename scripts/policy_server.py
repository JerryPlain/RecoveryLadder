"""pi0.5 as openpi serves it, with its sampling noise chosen by the client.

The policy's only randomness is the noise its flow-matching sampler starts from. The official server draws it from one chain of keys, so an
episode depends on how many queries came before it. Here a query with "noise_seed": [episode seed, step] gets the noise of that key
alone, and every method meets the same policy on the same episode. A query without it gets the official chain. The model and its
transforms are openpi's (create_default_policy, pi05_libero), untouched.

    python scripts/policy_server.py --port 8000              started by evaluate.py and hand_over.py; runs with the models' Python
"""
import argparse
import logging
import os
import sys

import jax
import numpy as np

sys.path.insert(0, os.path.join(os.environ["OPENPI_DIR"], "scripts"))
import serve_policy as official  # noqa: E402   openpi's own server script
from openpi.serving import websocket_policy_server  # noqa: E402


class SeededPolicy:
    def __init__(self, policy, horizon, action_dim):
        self._policy, self._shape, self._chain = policy, (1, horizon, action_dim), jax.random.key(0)
        self.metadata = policy.metadata

    def key(self, noise_seed):
        if noise_seed is None:
            self._chain, key = jax.random.split(self._chain)
            return key
        episode, step = map(int, noise_seed)
        return jax.random.fold_in(jax.random.fold_in(jax.random.key(0), episode), step)

    def infer(self, obs):
        noise = jax.random.normal(self.key(obs.pop("noise_seed", None)), self._shape)
        return self._policy.infer(obs, noise=np.asarray(noise))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    libero = official.EnvMode.LIBERO
    model = official._config.get_config(official.DEFAULT_CHECKPOINT[libero].config).model
    policy = SeededPolicy(official.create_default_policy(libero), model.action_horizon, model.action_dim)
    websocket_policy_server.WebsocketPolicyServer(policy, host="0.0.0.0", port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
